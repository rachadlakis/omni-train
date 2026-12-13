"""Memory and GPU-count arithmetic for Amazon Ergo (1.1T-A55B), derived from its config.json.

    python docs/studies/ergo/ergo_memory.py                 # fetches config.json from the Hub
    python docs/studies/ergo/ergo_memory.py path/config.json

Pure Python. Every number in docs/studies/ergo/README.md comes from this script, so re-run it
if Amazon publishes a revised config. Shapes follow the checkpoint's own tensor names
(attention.wqkv / wo, feed_forward.up_proj / down_proj with no gate: ReLU^2, one shared expert,
one dense first block). It checks itself against the Hub's reported total (1,105,550,933,760).
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request

HUB_TOTAL = 1_105_550_933_760          # huggingface.co/api/models/Amazon-FMR/Ergo-bf16 -> safetensors.total
CONFIG_URL = "https://huggingface.co/Amazon-FMR/Ergo/resolve/main/config.json"
GB = 1e9
GIB = 2 ** 30

# usable bytes per GPU after CUDA context, NCCL buffers, fragmentation (planner uses ~92 %)
GPUS = {"H100 80GB": 80, "H200 141GB": 141, "B200 192GB": 192, "B300 288GB": 288, "MI355X 288GB": 288}
USABLE = 0.90


def load(path: str | None) -> dict:
    if path:
        return json.load(open(path))
    with urllib.request.urlopen(CONFIG_URL, timeout=30) as r:
        return json.load(r)


def params(c: dict) -> dict:
    h, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    hd, H, KV = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    E, k = c["num_experts"], c["num_experts_per_tok"]
    dense = c["num_dense_blocks"]
    moe_layers = L - dense

    attn = h * (H + 2 * KV) * hd + H * hd * h                 # wqkv + wo
    dense_ffn = 2 * h * c["first_dense_intermediate_size"]    # up + down (ReLU^2, no gate)
    expert = 2 * h * c["moe_intermediate_size"]
    shared = 2 * h * c["shared_intermediate_size"]
    router = h * E
    embed = V * h * (1 if c.get("tie_word_embeddings") else 2)

    p = {
        "embeddings + lm_head": embed,
        "attention (all layers)": attn * L,
        "dense FFN (first block)": dense_ffn * dense,
        "routed experts": expert * E * moe_layers,
        "shared experts": shared * moe_layers,
        "routers": router * moe_layers,
    }
    p["total"] = sum(p.values())
    p["active / token"] = (attn * L + dense_ffn * dense + (k * expert + shared + router) * moe_layers + V * h)
    p["one expert"] = expert
    p["one MoE layer"] = expert * E + shared + router + attn
    p["non-expert (dense part)"] = p["total"] - p["routed experts"]
    return p


def kv_cache(c: dict, tokens: int, bytes_per: float = 2) -> float:
    """Bytes for one sequence. Global layers keep every token; sliding-window layers keep `window`."""
    L, every, win = c["num_hidden_layers"], c["global_attention_every_n_layers"], c["local_attention_window"]
    per_tok_layer = 2 * c["num_key_value_heads"] * c["head_dim"] * bytes_per
    glob = L // every
    local = L - glob
    return per_tok_layer * (glob * tokens + local * min(tokens, win))


def gpus_needed(total_bytes: float, mem_gb: float) -> int:
    n = math.ceil(total_bytes / (mem_gb * GB * USABLE))
    return 2 ** math.ceil(math.log2(max(1, n)))             # round up to a power of two (EP/TP friendly)


def main() -> None:
    c = load(sys.argv[1] if len(sys.argv) > 1 else None)
    p = params(c)
    print("## Parameters")
    for k, v in p.items():
        print(f"  {k:28s} {v / 1e9:10.3f} B")
    err = abs(p["total"] - HUB_TOTAL) / HUB_TOTAL
    print(f"  check vs Hub total: {err * 100:.3f} % off" + ("" if err < 0.005 else "  <-- CONFIG CHANGED?"))

    N, dense = p["total"], p["non-expert (dense part)"]
    E = c["num_experts"]
    print("\n## Weights at rest (GB); the MX checkpoints quantize routed experts only, the rest stays BF16")
    experts = p["routed experts"]

    def at_rest(expert_bytes: float) -> float:
        return experts * expert_bytes + dense * 2
    rest = {"MXFP4 (4.25 bit)": at_rest(0.53125), "MXFP8 (8.25 bit)": at_rest(1.03125), "BF16": 2 * N, "FP32": 4 * N}
    for name, b in rest.items():
        print(f"  {name:18s} {b / GB:9.0f}")
    print("  (Hub download sizes: MXFP4 626 GB, MXFP8 1.17 TB, BF16 2.22 TB)")

    print("\n## Training state, whole model (TB)")
    recipes = {
        "full FT, omni-train rule (fp32 w + fp32 g + AdamW m,v) 16 B/p": 16 * N,
        "full FT, bf16 w + fp32 master + bf16 g + fp32 m,v 16 B/p": 16 * N,
        "full FT, bf16 w + bf16 g + bf16 m,v, no master 8 B/p": 8 * N,
        "LoRA on BF16 base (2 B/p frozen)": 2 * N,
        "LoRA on MXFP8 base": rest["MXFP8 (8.25 bit)"],
        "LoRA on MXFP4 base": rest["MXFP4 (4.25 bit)"],
    }
    for name, b in recipes.items():
        print(f"  {name:62s} {b / 1e12:6.2f}")

    print("\n## Minimum GPUs just to hold that state (power of two, 90 % usable, no activations)")
    print("  " + " " * 34 + "".join(f"{g:>14s}" for g in GPUS))
    for name, b in [("full FT 16 B/p", 16 * N), ("full FT 8 B/p", 8 * N), ("LoRA, BF16 base", 2 * N),
                    ("LoRA, MXFP8 base", rest["MXFP8 (8.25 bit)"]), ("LoRA, MXFP4 base", rest["MXFP4 (4.25 bit)"]),
                    ("serve MXFP4 (weights only)", rest["MXFP4 (4.25 bit)"]), ("serve MXFP8 (weights only)", rest["MXFP8 (8.25 bit)"]),
                    ("serve BF16 (weights only)", 2 * N)]:
        print(f"  {name:34s}" + "".join(f"{gpus_needed(b, m):14d}" for m in GPUS.values()))

    print("\n## Why EP is not optional: FSDP all-gathers a whole layer")
    lay = p["one MoE layer"]
    print(f"  one MoE layer = {lay / 1e9:.2f} B params = {lay * 2 / GB:.1f} GB bf16 / {lay * 4 / GB:.1f} GB fp32 gathered per GPU")
    print(f"  with prefetch (2 layers live) under omni-train's fp32 FSDP rule: {2 * lay * 4 / GB:.0f} GB, before any shard or activation")
    for ep in (8, 16, 32, 64):
        print(f"  EP={ep:3d}: experts per GPU {E // ep:3d}, routed-expert bytes per GPU "
              f"bf16 {p['routed experts'] * 2 / ep / GB:7.1f} GB, mxfp4 {p['routed experts'] * 0.53125 / ep / GB:6.1f} GB")
    print(f"  non-expert part (attention, shared experts, embeddings) = {dense / 1e9:.1f} B params "
          f"= {dense * 16 / GB:.0f} GB of full-FT state: shard it (FSDP/ZeRO over DP, or TP)")

    print("\n## KV cache per sequence (bf16; FP8 halves it)")
    for t in (8_192, 32_768, 131_072, 262_144, 1_048_576):
        naive = 2 * c["num_key_value_heads"] * c["head_dim"] * 2 * c["num_hidden_layers"] * t
        print(f"  {t:>9,d} tokens: {kv_cache(c, t) / GIB:7.2f} GiB   (if every layer were global: {naive / GIB:7.2f} GiB)")
    per_tok = 2 * c["num_key_value_heads"] * c["head_dim"] * 2 * (c["num_hidden_layers"] // c["global_attention_every_n_layers"])
    print(f"  marginal cost: {per_tok / 1024:.0f} KiB per token (global layers only)")

    print("\n## Logits (the 262k vocab)")
    V = c["vocab_size"]
    for t in (4_096, 32_768):
        print(f"  {t:>6,d} tokens x {V:,} vocab x fp32 = {t * V * 4 / GB:6.1f} GB (and the same again for its gradient)")

    print("\n## LoRA trainable parameters (r = 16, A and B on each target)")
    h, L, hd = c["hidden_size"], c["num_hidden_layers"], c["head_dim"]
    H, KV, Em, Es = c["num_attention_heads"], c["num_key_value_heads"], c["moe_intermediate_size"], c["shared_intermediate_size"]
    r = 16
    moe_L = L - c["num_dense_blocks"]
    attn = r * (h + (H + 2 * KV) * hd) + r * (H * hd + h)
    shared = 2 * r * (h + Es)
    routed = 2 * r * (h + Em) * E
    print(f"  attention only        {attn * L / 1e6:9.1f} M")
    print(f"  + shared experts      {(attn * L + shared * moe_L) / 1e6:9.1f} M")
    print(f"  + all routed experts  {(attn * L + shared * moe_L + routed * moe_L) / 1e6:9.1f} M")


if __name__ == "__main__":
    main()
