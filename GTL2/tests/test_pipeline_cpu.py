"""End-to-end test with 2 processes and a tiny Llama. No internet.

    python tests/test_pipeline_cpu.py                          # CPU (gloo): needs torch >= 2.7, FSDP2 has no CPU support in 2.6
    GTL_TEST_GPU=1 python tests/test_pipeline_cpu.py           # GPUs (NCCL), 2 processes: needs 2 GPUs
    GTL_TEST_GPU=1 GTL_TEST_NPROC=1 python tests/test_pipeline_cpu.py   # 1 GPU (no sharding of the guidance)

Checks:
  1. scouts train and save, under FSDP2 with 2 processes;
  2. the guidance matrix builds from them, and the random version keeps the same values;
  3. GTL "update" mode: weights with guidance 0 do not move at all (even with weight decay),
     and bigger guidance means bigger moves;
  4. GTL "grad" mode (old way) for comparison: frozen weights do move (weight decay);
  5. the validation loss of the sharded model equals a plain single-process computation
     with padding excluded;
  6. tied embeddings stay tied.
"""

import json
import os
import random
import shutil
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "tests", "_work")
PY = sys.executable
NPROC = int(os.environ.get("GTL_TEST_NPROC", "2"))
USE_GPU = os.environ.get("GTL_TEST_GPU", "0") == "1"


def sh(args, **kw):
    print("$", " ".join(args), flush=True)
    # CPU run: hide the GPUs, or 2 processes on a 1-GPU machine ask for a GPU that does not exist
    env = dict(os.environ) if USE_GPU else {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env, **kw)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-6000:])
        raise SystemExit(f"command failed: {' '.join(args)}")
    return r.stdout


def torchrun(n, *overrides):
    return sh([PY, "-m", "torch.distributed.run", f"--nproc_per_node={n}", "--master_port", str(29600 + random.randint(0, 300)),
               "-m", "gtl_fsdp.train", "--config", os.path.join(WORK, "test.yaml"), *overrides])


def make_tiny_model_and_data():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    words = [f"w{i}" for i in range(60)]
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{w: i + 3 for i, w in enumerate(words)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    model_dir = os.path.join(WORK, "tiny_llama")
    hf_tok.save_pretrained(model_dir)
    cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                      bos_token_id=1, eos_token_id=2, pad_token_id=None)
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(model_dir)

    rng = random.Random(0)
    def doc(bias):   # different "domains": each prefers some words
        return " ".join(rng.choice(words[bias:bias + 15]) if rng.random() < 0.8 else rng.choice(words)
                        for _ in range(rng.randint(5, 60)))
    for name, bias in [("scout_a", 0), ("scout_b", 20), ("target", 40)]:
        with open(os.path.join(WORK, f"{name}.jsonl"), "w") as f:
            for _ in range(120):
                f.write(json.dumps({"text": doc(bias)}) + "\n")
    with open(os.path.join(WORK, "test.yaml"), "w") as f:
        f.write(f"""model_name: {model_dir}
output_dir: {os.path.join(WORK, 'outputs')}
data:
  dataset: {os.path.join(WORK, 'target.jsonl')}
  train_split: "train[:25%]"
  val_split: "train[25%:]"
  max_length: 64
  max_val_samples: 0
train:
  epochs: 2
  batch_size: 4
  lr: 1.0e-3
  weight_decay: 0.1
  grad_clip: 1.0
  patience: 0
  mixed_precision: false
""")
    return model_dir


def load_sd(folder):
    from gtl_fsdp.guidance import Weights
    w = Weights(folder)
    return {k: w.get(k) for k in w.keys()}


def main():
    sys.path.insert(0, ROOT)
    model_dir = make_tiny_model_and_data()
    out = os.path.join(WORK, "outputs")
    base = load_sd(model_dir)

    # 1. two scouts, same number of steps, 2 processes each
    for name in ["scout_a", "scout_b"]:
        torchrun(NPROC, f"run_name={name}", f"data.dataset={os.path.join(WORK, name + '.jsonl')}",
                 "train.save=final", "train.max_steps=20", "train.epochs=50", "train.weight_decay=0.0")
    for name in ["scout_a", "scout_b"]:
        sd = load_sd(os.path.join(out, name, "model"))
        frac = sum((sd[k] != base[k]).sum().item() for k in base) / sum(v.numel() for v in base.values())
        assert frac > 0.9, f"{name}: only {frac:.2%} of weights changed"
    print(f"OK 1: scouts trained with FSDP2 ({NPROC} processes) and saved; >90% of weights changed")

    # 2. guidance
    g_path = os.path.join(WORK, "guidance.pt")
    sh([PY, "-m", "gtl_fsdp.guidance", "build", "--base", model_dir, "--scouts",
        os.path.join(out, "scout_a", "model"), os.path.join(out, "scout_b", "model"), "--out", g_path])
    G = torch.load(g_path)
    r_path = os.path.join(WORK, "guidance_random.pt")
    sh([PY, "-m", "gtl_fsdp.guidance", "shuffle", "--input", g_path, "--out", r_path, "--seed", "0"])
    R = torch.load(r_path)
    for k in G:
        assert torch.equal(G[k].flatten().sort().values, R[k].flatten().sort().values), k
        assert G[k].max().item() == 1.0
    print("OK 2: guidance built (max 1 per tensor); random version has exactly the same values, shuffled")

    # make a test matrix with exact zeros: bottom half of each tensor frozen
    Gz = {}
    for k, g in G.items():
        thr = g.flatten().median()
        Gz[k] = torch.where(g > thr, g, torch.zeros_like(g))
    gz_path = os.path.join(WORK, "guidance_half_zero.pt")
    torch.save(Gz, gz_path)

    def moves(run):
        sd = load_sd(os.path.join(out, run, "model"))
        frozen = max((sd[k] - base[k]).abs()[Gz[k] == 0].max().item() for k in Gz)
        lo_hi = []
        for k in Gz:
            nz = Gz[k][Gz[k] > 0]
            if nz.numel() < 10:
                continue
            q = nz.quantile(torch.tensor([0.25, 0.75]))
            d = (sd[k] - base[k]).abs()
            lo_hi.append((d[(Gz[k] > 0) & (Gz[k] <= q[0])].mean().item(), d[Gz[k] >= q[1]].mean().item(),
                          Gz[k][(Gz[k] > 0) & (Gz[k] <= q[0])].mean().item(), Gz[k][Gz[k] >= q[1]].mean().item()))
        lo = sum(x[0] for x in lo_hi) / len(lo_hi); hi = sum(x[1] for x in lo_hi) / len(lo_hi)
        glo = sum(x[2] for x in lo_hi) / len(lo_hi); ghi = sum(x[3] for x in lo_hi) / len(lo_hi)
        return frozen, hi / lo, ghi / glo

    # 3. GTL update mode (2 processes, weight decay 0.1)
    torchrun(NPROC, "run_name=gtl_update", "gtl.mode=update", f"gtl.guidance_path={gz_path}", "train.save=final")
    frozen, move_ratio, g_ratio = moves("gtl_update")
    assert frozen == 0.0, f"frozen weights moved by {frozen}"
    assert move_ratio > 0.5 * g_ratio, f"moves should follow guidance: move ratio {move_ratio:.2f}, guidance ratio {g_ratio:.2f}"
    print(f"OK 3: update mode - frozen weights moved exactly 0; high-guidance group moved {move_ratio:.1f}x "
          f"more than low group (guidance ratio {g_ratio:.1f}x)")

    # 4. old way for comparison
    torchrun(NPROC, "run_name=gtl_grad", "gtl.mode=grad", f"gtl.guidance_path={gz_path}", "train.save=final")
    frozen_g, move_ratio_g, _ = moves("gtl_grad")
    assert frozen_g > 0, "with weight decay, grad mode should move frozen weights"
    assert move_ratio_g < move_ratio, "grad mode should follow the guidance less than update mode"
    print(f"OK 4: grad mode (old way) - frozen weights moved {frozen_g:.2e} (weight decay); "
          f"high/low move ratio only {move_ratio_g:.1f}x (Adam cancels the guidance size)")

    # 5. validation loss = plain computation with padding excluded (epoch 0 = untrained model)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from gtl_fsdp.data import load_texts
    m = json.load(open(os.path.join(out, "gtl_update", "metrics.json")))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    s = n = 0
    for t in load_texts(os.path.join(WORK, "target.jsonl"), "", "train[25%:]", "text", 0):
        ids = tok(t, truncation=True, max_length=64, return_tensors="pt")["input_ids"]
        if ids.shape[1] < 2:
            continue
        with torch.no_grad():
            loss = model(input_ids=ids, labels=ids).loss.item()
        s += loss * (ids.shape[1] - 1); n += ids.shape[1] - 1
    assert abs(m["val_loss"][0] - s / n) < 1e-4, (m["val_loss"][0], s / n)
    print(f"OK 5: sharded validation loss {m['val_loss'][0]:.5f} == one-by-one loss {s / n:.5f} (padding excluded)")

    # 6. tied embeddings
    trained = AutoModelForCausalLM.from_pretrained(os.path.join(out, "gtl_update", "model"))
    assert trained.lm_head.weight.data_ptr() == trained.model.embed_tokens.weight.data_ptr()
    print("OK 6: tied embeddings stayed tied")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
