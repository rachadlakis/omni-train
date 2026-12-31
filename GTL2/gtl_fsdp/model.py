"""Load a Hugging Face causal LM and shard it with FSDP2.

Steps (same idea as omni_train's meta-init path, without PEFT/quantization):
  1. Build the model on the "meta" device: no memory is used yet.
  2. Shard every decoder layer, then the whole model, with fully_shard().
  3. Give each rank real (empty) memory for its own shard only (to_empty).
  4. Rank 0 reads the pretrained weights; set_model_state_dict sends each rank its piece.
  5. Put back buffers that are not in the weights file (RoPE inv_freq etc.).

Weights are always float32. With mixed precision, FSDP casts them to bfloat16 only for the
forward/backward maths and reduces gradients in float32, so small updates are never lost.
Tied embeddings (Llama 3.2) stay tied: embed_tokens and lm_head both live in the root unit.
"""

import torch
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_model_state_dict
from transformers import AutoConfig, AutoModelForCausalLM

from gtl_fsdp.distributed import log


def _from_config(config):
    try:
        return AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    except TypeError:                                   # older transformers
        return AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)


def _from_pretrained(name, token):
    try:
        return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, token=token, low_cpu_mem_usage=True)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, token=token, low_cpu_mem_usage=True)


def decoder_layers(model: nn.Module):
    """The list of transformer blocks (model.model.layers for Llama/Qwen/Mistral/SmolLM...)."""
    inner = getattr(model, "model", None)
    if inner is not None and isinstance(getattr(inner, "layers", None), nn.ModuleList):
        return list(inner.layers)
    best = max((m for m in model.modules() if isinstance(m, nn.ModuleList)), key=len, default=None)
    return list(best) if best is not None else []


def load_sharded_model(model_name: str, device, rank: int, mixed_precision: bool,
                       gradient_checkpointing: bool, token=None):
    from accelerate import init_empty_weights

    config = AutoConfig.from_pretrained(model_name, token=token)
    config.use_cache = False

    # 1. meta-device model; buffers stay real so we can restore them after to_empty()
    with init_empty_weights(include_buffers=False):
        model = _from_config(config)
    if getattr(config, "tie_word_embeddings", False):
        # Built on meta, HF does not tie lm_head to embed_tokens: tie them again, so the model
        # trains exactly like the original (one shared matrix, one guidance tensor).
        model.tie_weights()
        out_emb, in_emb = model.get_output_embeddings(), model.get_input_embeddings()
        if out_emb is not None and out_emb.weight is not in_emb.weight:
            out_emb.weight = in_emb.weight
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()          # HF checkpointing: parameter names stay the same

    # 2. shard
    kwargs = {}
    if mixed_precision and device.type == "cuda" and torch.cuda.is_bf16_supported():
        kwargs["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        log("Mixed precision: float32 weights, bfloat16 maths, float32 gradient reduction")
    elif mixed_precision:
        log("Mixed precision skipped (needs a GPU with bfloat16): training fully in float32")
    layers = decoder_layers(model)
    for layer in layers:
        fully_shard(layer, **kwargs)
    fully_shard(model, **kwargs)
    log(f"FSDP2: sharded {len(layers)} decoder layers + root")

    # 3. real memory for this rank's shard only
    buffers = {n: b.detach().clone() for n, b in model.named_buffers() if b.device.type != "meta"}
    model.to_empty(device=device)

    # 4. pretrained weights: read on rank 0, broadcast as shards
    full_sd = {}
    if rank == 0:
        full_sd = _from_pretrained(model_name, token).state_dict()
    set_model_state_dict(model, full_sd, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
    del full_sd

    # 5. restore buffers
    for name, value in buffers.items():
        *path, attr = name.split(".")
        parent = model
        for p in path:
            parent = getattr(parent, p)
        setattr(parent, attr, value.to(device))

    if getattr(config, "tie_word_embeddings", False):
        out_emb, in_emb = model.get_output_embeddings(), model.get_input_embeddings()
        if out_emb is not None and out_emb.weight is not in_emb.weight:
            raise RuntimeError("lm_head and embed_tokens should be tied but are not")
        log("Tied embeddings: lm_head shares the embed_tokens matrix")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Model {model_name}: {n_params / 1e6:.1f}M parameters, weights in float32")
    return model


def save_full_model(model, tokenizer, out_dir: str, rank: int):
    """Gather full float32 weights to rank 0 and save in Hugging Face format (all ranks must call)."""
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        cpu_model = _from_config(model.config)
        missing, unexpected = cpu_model.load_state_dict(sd, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys when saving: {unexpected[:5]}")
        cpu_model.save_pretrained(out_dir)
        if tokenizer is not None:
            tokenizer.save_pretrained(out_dir)
        del cpu_model
    del sd
