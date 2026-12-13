"""Capacity planner (planner.py): parameter counts, memory model, strategy choice.

Pure Python, no GPU, no downloads.
"""
import math

import pytest
import yaml

from omni_train import planner as P

LLAMA_8B = P.PRESETS["meta-llama/llama-3.1-8b"]
H100x8 = P.Cluster(gpu_mem_gb=80, gpus_per_node=8, nodes=1, gpu_name="h100")


@pytest.mark.parametrize("name, published", [
    ("meta-llama/Llama-3.1-8B", 8.03e9),
    ("meta-llama/Llama-3.1-70B-Instruct", 70.6e9),
    ("Qwen/Qwen2.5-0.5B-Instruct", 0.494e9),
    ("Qwen/Qwen2.5-7B-Instruct", 7.62e9),
    ("mistralai/Mistral-7B-v0.3", 7.25e9),
    ("mistralai/Mixtral-8x7B-v0.1", 46.7e9),
    ("facebook/opt-125m", 125e6),
    ("gpt2", 124e6),
])
def test_preset_param_counts_match_published(name, published):
    assert P.PRESETS[name.lower()].params == pytest.approx(published, rel=0.02)


def test_moe_active_params():
    mix = P.PRESETS["mistralai/mixtral-8x7b-v0.1"]
    assert mix.active_params == pytest.approx(12.9e9, rel=0.03)


def test_hf_config_matches_preset():
    cfg = {"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
           "num_key_value_heads": 8, "intermediate_size": 14336, "vocab_size": 128256,
           "tie_word_embeddings": False, "hidden_act": "silu"}
    spec = P.spec_from_hf_config(cfg, "x")
    assert spec.params == LLAMA_8B.params
    assert spec.five_d_ready and spec.gated_mlp


def test_vlm_text_config_is_used():
    cfg = {"model_type": "idefics3", "text_config": {"model_type": "llama", "hidden_size": 576, "num_hidden_layers": 30,
           "num_attention_heads": 9, "num_key_value_heads": 3, "intermediate_size": 1536, "vocab_size": 49280}}
    spec = P.spec_from_hf_config(cfg)
    assert spec.layers == 30 and spec.arch == "idefics3" and not spec.five_d_ready


@pytest.mark.parametrize("name, expected", [
    ("org/Some-7B-Instruct", 7e9), ("opt-350m", 350e6), ("Foo-1.5b", 1.5e9), ("no-size-here", None),
])
def test_params_from_name(name, expected):
    assert P.params_from_name(name) == (int(expected) if expected else None)


def test_custom_transformer_spec():
    spec = P.spec_from_custom({"n_layers": 4, "dim": 128, "n_heads": 4, "vocab_size": 256, "max_seq_len": 64})
    assert spec.arch == "custom" and spec.five_d_ready and spec.layers == 4
    moe = P.spec_from_custom({"n_layers": 8, "dim": 256, "n_heads": 8, "n_kv_heads": 4, "vocab_size": 1024,
                              "num_experts": 8, "top_k": 2})
    assert moe.num_experts == 8 and moe.active_params < moe.params


# ---------------------------------------------------------------------------
# Memory model
# ---------------------------------------------------------------------------

def test_full_finetune_is_16_bytes_per_param():
    mem = P.memory_per_gpu(LLAMA_8B, P.Workload(batch_size=1, seq_len=128), P.Layout("solo", 1))
    states = mem["weights"] + mem["gradients"] + mem["optimizer"]
    assert states == pytest.approx(16 * LLAMA_8B.params / P.GB, rel=1e-3)


def test_fsdp_shards_states():
    w = P.Workload(batch_size=1, seq_len=128)
    solo = P.memory_per_gpu(LLAMA_8B, w, P.Layout("solo", 1))
    fsdp = P.memory_per_gpu(LLAMA_8B, w, P.Layout("fsdp", 8, dp=8))
    assert fsdp["optimizer"] == pytest.approx(solo["optimizer"] / 8, rel=1e-3)
    assert fsdp["total"] < solo["total"] / 4


def test_lora_base_is_bf16_outside_fsdp_and_fp32_under_it():
    w = P.Workload(method="lora", batch_size=1, seq_len=128)
    solo = P.memory_per_gpu(LLAMA_8B, w, P.Layout("solo", 1))
    assert solo["weights"] == pytest.approx(2 * LLAMA_8B.params / P.GB, rel=0.02)
    fsdp2 = P.memory_per_gpu(LLAMA_8B, w, P.Layout("fsdp", 2, dp=2))
    assert fsdp2["weights"] > solo["weights"]          # fp32 / 2 shards > bf16 unsharded


def test_qlora_shrinks_weights():
    w = P.Workload(method="qlora", quant_bits=4, batch_size=1, seq_len=128)
    mem = P.memory_per_gpu(LLAMA_8B, w, P.Layout("solo", 1))
    assert mem["weights"] < 0.4 * 2 * LLAMA_8B.params / P.GB


def test_preference_doubles_rows_and_checkpointing_saves_memory():
    sft = P.Workload(algorithm="sft", batch_size=2, seq_len=1024)
    dpo = P.Workload(algorithm="dpo", batch_size=2, seq_len=1024)
    assert dpo.rows == 4 and sft.rows == 2
    lay = P.Layout("solo", 1)
    on = P.memory_per_gpu(LLAMA_8B, P.Workload(seq_len=4096, grad_ckpt=True), lay)
    off = P.memory_per_gpu(LLAMA_8B, P.Workload(seq_len=4096, grad_ckpt=False), lay)
    assert on["activations"] < off["activations"] / 5


def test_5d_splits_model_and_sequence():
    w = P.Workload(seq_len=8192)
    base = P.memory_per_gpu(LLAMA_8B, w, P.Layout("5d", 8, dp=8))
    tp = P.memory_per_gpu(LLAMA_8B, w, P.Layout("5d", 8, dp=4, tp=2, sp=True))
    cp = P.memory_per_gpu(LLAMA_8B, w, P.Layout("5d", 8, dp=4, cp=2))
    zero = P.memory_per_gpu(LLAMA_8B, w, P.Layout("5d", 8, dp=8, zero1=True))
    assert tp["weights"] < base["weights"] * 0.6
    assert cp["logits"] == pytest.approx(base["logits"] / 2, rel=1e-3)
    assert zero["optimizer"] == pytest.approx(base["optimizer"] / 8, rel=1e-3)


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------

def test_small_model_single_gpu():
    r = P.plan(P.PRESETS["qwen/qwen2.5-0.5b-instruct"], P.Workload(method="lora", batch_size=2),
               P.Cluster(gpu_mem_gb=24, gpus_per_node=1))
    assert r["verdict"] == "single_gpu" and not r["distributed_needed"]
    assert r["recommended"]["strategy"] == "solo"


def test_fits_one_gpu_but_more_available_suggests_ddp():
    r = P.plan(P.PRESETS["qwen/qwen2.5-0.5b-instruct"], P.Workload(method="lora"), H100x8)
    assert r["verdict"] == "distributed_optional" and r["recommended"]["strategy"] == "ddp"
    assert not r["distributed_needed"]


def test_8b_full_finetune_needs_fsdp():
    r = P.plan(LLAMA_8B, P.Workload(seq_len=4096), H100x8)
    assert r["verdict"] == "distributed_required" and r["distributed_needed"]
    assert r["recommended"]["strategy"] == "fsdp" and r["recommended"]["fits"]
    assert r["min_gpus"]["fsdp"] == 2
    assert P.needs_distributed(LLAMA_8B, P.Workload(seq_len=4096), H100x8)


def test_long_context_falls_through_to_5d():
    r = P.plan(LLAMA_8B, P.Workload(seq_len=32768), H100x8)
    rec = r["recommended"]
    assert rec["strategy"] == "5d" and rec["fits"]
    par = rec["parallelism"]
    assert par["dp"] * par["tp"] * par["pp"] * par["cp"] == 8 and par["cp"] > 1


def test_70b_on_one_node_is_infeasible_with_fixes():
    r = P.plan(P.PRESETS["meta-llama/llama-3.1-70b-instruct"], P.Workload(seq_len=8192), H100x8)
    assert r["verdict"] == "infeasible"
    assert r["min_gpus"]["fsdp"] > 8 and r["min_gpus"]["5d"] > 8
    changes = [s["change"] for s in r["suggestions"]]
    assert any("LoRA" in c for c in changes)


def test_single_small_gpu_gets_a_combined_recipe():
    r = P.plan(P.PRESETS["qwen/qwen2.5-7b-instruct"], P.Workload(batch_size=4, seq_len=2048),
               P.Cluster(gpu_mem_gb=24, gpus_per_node=1, gpu_name="4090"))
    assert r["verdict"] == "infeasible" and r["distributed_needed"]
    assert r["headline"].startswith("Needs distributed training: at least")
    assert any("+" in s["change"] for s in r["suggestions"])


def test_qlora_never_recommends_fsdp():
    r = P.plan(LLAMA_8B, P.Workload(method="qlora"), H100x8)
    assert all(o["strategy"] != "fsdp" for o in r["options"])
    assert r["min_gpus"]["fsdp"] is None


@pytest.mark.parametrize("algo", ["sft", "dpo", "simpo", "orpo"])
def test_post_training_is_never_5d(algo):
    r = P.plan(LLAMA_8B, P.Workload(algorithm=algo, seq_len=32768), H100x8)
    assert all(o["strategy"] != "5d" for o in r["options"])
    assert r["min_gpus"]["5d"] is None


def test_non_llama_architecture_excluded_from_5d():
    r = P.plan(P.PRESETS["facebook/opt-1.3b"], P.Workload(seq_len=2048), H100x8)
    assert all(o["strategy"] != "5d" for o in r["options"])


def test_five_d_layouts_satisfy_trainer_constraints():
    w = P.Workload(seq_len=4096)
    layouts = P.five_d_layouts(LLAMA_8B, w, 16, gpus_per_node=8)
    assert layouts
    for lay in layouts:
        assert lay.dp * lay.tp * lay.pp * lay.cp == 16
        assert lay.tp <= 8 and LLAMA_8B.kv_heads % lay.tp == 0
        assert w.seq_len % lay.cp == 0 and (w.seq_len // lay.cp) % lay.tp == 0
        assert not lay.sp or lay.tp > 1
        assert lay.dp % lay.ep == 0
        assert lay.pp == 1 or lay.micro_batches >= lay.pp


def test_moe_layout_uses_expert_parallelism():
    moe = P.spec_from_custom({"n_layers": 8, "dim": 256, "n_heads": 8, "n_kv_heads": 4, "vocab_size": 1024,
                              "max_seq_len": 512, "num_experts": 8, "top_k": 2})
    w = P.Workload(model_type="custom_transformer", seq_len=512)
    assert any(l.ep > 1 for l in P.five_d_layouts(moe, w, 16, 8))


def test_throughput_scales_with_gpus():
    w = P.Workload(seq_len=2048, num_samples=10_000)
    one = P.throughput(LLAMA_8B, w, P.Layout("fsdp", 8, dp=8), H100x8)
    two = P.throughput(LLAMA_8B, w, P.Layout("fsdp", 16, dp=16), P.Cluster(gpu_mem_gb=80, gpus_per_node=8, nodes=2))
    assert two["tokens_per_second"] > 1.5 * one["tokens_per_second"]
    assert one["total_steps"] == math.ceil(10_000 / 8)


@pytest.mark.parametrize("path", ["configs/llm_dpo_lora_single_gpu.yaml", "configs/llm_sft_lora_single_gpu.yaml",
                                  "configs/llm_5d_tp_pp_dp_8gpu.yaml", "configs/custom_5d_moe_16gpu.yaml"])
def test_workload_from_repo_configs(path):
    cfg = yaml.safe_load(open(path))
    w = P.workload_from_config(cfg)
    spec = P.resolve_spec(cfg.get("model_name", ""), w.model_type, cfg.get("custom_transformer_args"))
    r = P.plan(spec, w, P.Cluster(gpu_mem_gb=80, gpus_per_node=8, nodes=2))
    assert r["verdict"] in {"single_gpu", "distributed_optional", "distributed_required", "infeasible"}
    sel = P.evaluate_layout(spec, w, P.Cluster(gpu_mem_gb=80, gpus_per_node=8, nodes=2),
                            cfg["strategy"], cfg["num_gpus"], cfg.get("parallelism"))
    assert sel["per_gpu_gb"] > 0
    if "dpo" in path:
        assert w.algorithm == "dpo" and w.method == "lora" and w.rows == 2 * w.batch_size


def test_match_gpu():
    assert P.match_gpu("NVIDIA H100 80GB HBM3")[1] == 80
    assert P.match_gpu("NVIDIA A100-SXM4-40GB")[1] == 40
    assert P.match_gpu("NVIDIA A100-SXM4-80GB")[1] == 80
    assert P.match_gpu("NVIDIA GeForce RTX 4090")[1] == 24
    assert P.match_gpu("mystery") is None


def test_cli_runs(capsys):
    P.main(["--model", "meta-llama/Llama-3.1-8B", "--gpus", "8", "--gpu", "h100", "--seq", "4096"])
    out = capsys.readouterr().out
    assert "FSDP x8" in out and "Recommended" in out


def test_grpo_rows_and_sampling_phase():
    qwen = P.PRESETS["qwen/qwen2.5-0.5b-instruct"]
    w = P.Workload(algorithm="grpo", method="lora", batch_size=2, num_generations=8, seq_len=512, completion_len=320)
    assert w.rows == 16
    lay = P.Layout("solo", 1)
    small = P.memory_per_gpu(qwen, P.Workload(algorithm="grpo", method="lora", batch_size=2, num_generations=2,
                                              seq_len=512, completion_len=320), lay)
    assert P.memory_per_gpu(qwen, w, lay)["activations"] > small["activations"]
    c = P.Cluster(gpu_mem_gb=24, gpus_per_node=1, gpu_name="4090")
    perf = P.throughput(qwen, w, lay, c)
    assert perf["generation_seconds"] > 0
    assert perf["step_seconds"] > perf["generation_seconds"]


def test_ppo_workload_from_config_and_steps():
    cfg = yaml.safe_load(open("configs/llm_ppo_lora_single_gpu.yaml"))
    w = P.workload_from_config(cfg)
    assert (w.algorithm, w.num_generations, w.sampled_rows, w.rows, w.updates_per_rollout) == ("ppo", 1, 8, 4, 8)
    c, lay, spec = P.Cluster(gpu_mem_gb=6, gpus_per_node=1, gpu_name="4050"), P.Layout("solo", 1), P.resolve_spec(cfg["model_name"])
    w.num_samples = 80
    assert P.throughput(spec, w, lay, c)["total_steps"] == 10 * 8                  # 10 rollouts x 8 updates
    t = P.throughput(spec, w, lay, c)
    assert t["generation_seconds"] < t["step_seconds"]                             # its share of one gradient step
    r = P.plan(spec, w, c)
    assert r["verdict"] == "single_gpu" and any("PPO" in n for n in r["notes"])
    assert all(o["strategy"] != "5d" for o in r["options"])
    cfg["algorithm"]["reward_model"] = {"name": "Skywork/Skywork-Reward-V2-Qwen3-0.6B", "weight": 1.0}
    wr = P.workload_from_config(cfg)
    extra = P.memory_per_gpu(spec, wr, lay)["weights"] - P.memory_per_gpu(spec, w, lay)["weights"]
    assert extra == pytest.approx(2 * 0.6e9 / 2**30, rel=0.05)                     # frozen, bf16


def test_grpo_fsdp_sampling_is_not_faster_than_ddp():
    w = P.Workload(algorithm="grpo", method="lora", batch_size=2, seq_len=1024, completion_len=512)
    c = P.Cluster(gpu_mem_gb=80, gpus_per_node=8, gpu_name="h100")
    ddp = P.throughput(LLAMA_8B, w, P.Layout("ddp", 8, dp=8), c)
    fsdp = P.throughput(LLAMA_8B, w, P.Layout("fsdp", 8, dp=8), c)
    assert fsdp["generation_seconds"] >= ddp["generation_seconds"]


def test_grpo_workload_from_config():
    cfg = yaml.safe_load(open("configs/llm_grpo_lora_single_gpu.yaml"))
    w = P.workload_from_config(cfg)
    assert (w.algorithm, w.method, w.num_generations, w.completion_len) == ("grpo", "lora", 4, 320)
    assert w.seq_len == 192 + 320 and w.rows == 8
    r = P.plan(P.resolve_spec(cfg["model_name"]), w, P.Cluster(gpu_mem_gb=6, gpus_per_node=1, gpu_name="4050"))
    assert r["verdict"] == "single_gpu" and any("GRPO" in n for n in r["notes"])
    assert all(o["strategy"] != "5d" for o in r["options"])


# Peak allocated memory (torch.cuda.max_memory_allocated, GiB) of real train.py runs on an RTX 4050,
# every sequence at full length. The planner must stay close; DDP/FSDP/5d are not measured.
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
MEASURED = [
    ("facebook/opt-125m", dict(method="full", batch_size=4, seq_len=256), 2.46),
    (QWEN, dict(method="lora", algorithm="sft", batch_size=2, seq_len=512), 2.83),
    (QWEN, dict(method="lora", algorithm="sft", batch_size=2, seq_len=512, grad_ckpt=False), 4.49),
    (QWEN, dict(method="lora", algorithm="dpo", batch_size=2, seq_len=512), 3.45),
    (QWEN, dict(method="lora", algorithm="grpo", batch_size=2, seq_len=512, num_generations=4, completion_len=320), 3.82),
    (QWEN, dict(method="lora", algorithm="ppo", batch_size=8, seq_len=512, num_generations=1, completion_len=320,
                num_minibatches=2), 2.59),
]


@pytest.mark.parametrize("model, work, measured_gb", MEASURED)
def test_planner_matches_measured_peaks(model, work, measured_gb):
    mem = P.memory_per_gpu(P.PRESETS[model.lower()], P.Workload(**work), P.Layout("solo", 1))
    assert mem["total"] - mem["overhead"] == pytest.approx(measured_gb, rel=0.15)


# ---------------------------------------------------------------------------
# Simplest option first, time as a reason, plain words
# ---------------------------------------------------------------------------

def test_oversized_batch_is_lowered_before_5d():
    m = P.PRESETS["huggingfacetb/smollm2-135m"]
    r = P.plan(m, P.Workload(seq_len=32768, batch_size=4), H100x8)
    assert r["recommended"]["strategy"] == "ddp" and r["recommended"]["changes"] == {"batch_size": 2}
    assert r["recommended"]["fits"] and "smaller batch" in r["summary"]
    one = P.plan(m, P.Workload(seq_len=32768, batch_size=4), P.Cluster(gpu_mem_gb=24, gpus_per_node=1, gpu_name="4090"))
    assert one["verdict"] == "single_gpu" and one["recommended"]["changes"] == {"batch_size": 1}


def test_lora_is_offered_next_to_fsdp_but_not_chosen():
    r = P.plan(LLAMA_8B, P.Workload(), H100x8)
    assert r["recommended"]["strategy"] == "fsdp" and not r["recommended"]["changes"]
    (lora,) = r["alternatives"]
    assert lora["workload"] == {"method": "lora", "lora_r": 16} and lora["strategy"] == "solo"
    assert r["advice"]["others"][0]["title"].startswith("Train a small add-on")


def test_alternatives_are_always_simpler():
    for name in P.PRESETS:
        for seq in (512, 8192):
            r = P.plan(P.PRESETS[name], P.Workload(seq_len=seq, batch_size=2), H100x8)
            if r["verdict"] == "distributed_required":
                for alt in r["alternatives"]:
                    assert P._TIER[alt["strategy"]] < P._TIER[r["recommended"]["strategy"]]


SLOW = dict(method="lora", algorithm="sft", seq_len=1024, batch_size=8, num_samples=1_000_000)


def test_time_is_a_reason_for_more_gpus():
    m = P.PRESETS["qwen/qwen2.5-1.5b-instruct"]
    r = P.plan(m, P.Workload(**SLOW), H100x8)
    assert r["verdict"] == "distributed_recommended" and r["recommended"]["strategy"] == "ddp"
    assert not r["distributed_needed"] and "would take" in r["advice"]["why"]
    fast = P.plan(m, P.Workload(**{**SLOW, "num_samples": 2000}), H100x8)
    assert fast["verdict"] == "distributed_optional" and fast["recommended"]["strategy"] == "solo"
    unhurried = P.plan(m, P.Workload(**SLOW), H100x8, target_hours=1000)
    assert unhurried["recommended"]["strategy"] == "solo"
    one = P.plan(m, P.Workload(**SLOW), P.Cluster(gpu_mem_gb=80, gpus_per_node=1, gpu_name="h100"))
    assert one["verdict"] == "single_gpu" and one["alternatives"][0]["result"].startswith("DDP x")
    assert one["alternatives"][0]["total_seconds"] < one["recommended"]["perf"]["total_seconds"]


def test_more_data_never_needs_more_memory():
    m = P.PRESETS["qwen/qwen2.5-1.5b-instruct"]
    a, b = (P.plan(m, P.Workload(**{**SLOW, "num_samples": n}), H100x8) for n in (100, 10 ** 9))
    assert [o["per_gpu_gb"] for o in a["options"]] == [o["per_gpu_gb"] for o in b["options"]]


def test_unknown_gpu_speed_gives_no_time():
    m = P.PRESETS["qwen/qwen2.5-1.5b-instruct"]
    r = P.plan(m, P.Workload(**SLOW), P.Cluster(gpu_mem_gb=80, gpus_per_node=8, gpu_name="mystery"))
    assert r["verdict"] == "distributed_optional" and "total_seconds" not in r["recommended"]["perf"]
    assert any("speed of 'mystery'" in n for n in r["notes"])


def test_unknown_gpu_type_needs_its_memory(capsys):
    with pytest.raises(SystemExit):
        P.main(["--model", "gpt2", "--gpu", "rtx3060"])
    assert "--gpu-mem" in capsys.readouterr().err
    P.main(["--model", "gpt2", "--gpu", "rtx3060", "--gpu-mem", "12"])
    assert "12 GB" in capsys.readouterr().out


def test_base_and_instruct_share_a_preset():
    base = P.resolve_spec("meta-llama/Llama-3.1-70B")
    assert base.source == "preset" and base.five_d_ready and base.name == "meta-llama/Llama-3.1-70B"
    assert base.params == P.PRESETS["meta-llama/llama-3.1-70b-instruct"].params
    assert P.resolve_spec("Qwen/Qwen2.5-14B").five_d_ready
    assert P.find_preset("someone/else-7b") is None


def test_advice_names_the_dimensions_it_splits():
    r = P.plan(P.PRESETS["qwen/qwen2.5-7b-instruct"], P.Workload(seq_len=32768), H100x8)
    a = r["advice"]
    assert "3D parallelism" in a["tech"] and "each layer and every long sequence" in a["title"]
    assert "because the sequences are very long" in a["why"]


def test_advice_for_a_run_that_does_not_fit():
    r = P.plan(LLAMA_8B, P.Workload(), P.Cluster(gpu_mem_gb=24, gpus_per_node=1, gpu_name="4090"))
    a = r["advice"]
    assert not a["fits"] and a["title"] == "Does not fit on this GPU" and a["others_title"] == "What would work"
    assert "Recommended" not in P.advice_text(r)


def test_shorter_examples_are_suggested_from_the_data():
    data = {"rows": 1000, "longest": 8192, "suggested_max_length": 1024, "suggested_keeps_pct": 99, "mean": 300,
            "longest_seen": 9000, "batch_len": 400, "sampled": 500, "tips": []}
    r = P.plan(P.PRESETS["qwen/qwen2.5-7b-instruct"], P.Workload(method="lora", algorithm="sft", seq_len=8192),
               P.Cluster(gpu_mem_gb=24, gpus_per_node=1, gpu_name="4090"), data=data)
    assert r["verdict"] == "infeasible"
    assert any(s["workload"] == {"seq_len": 1024} and "99%" in s["change"] for s in r["suggestions"])


@pytest.mark.parametrize("seconds, text", [(20, "under a minute"), (60, "about 1 minute"), (2400, "about 40 minutes"),
                                           (5400, "about 1.5 hours"), (25200, "about 7 hours"), (3 * 86400, "about 3 days")])
def test_duration(seconds, text):
    assert P.duration(seconds) == text


def test_more_gpus_is_offered_with_a_smaller_batch_when_no_gpu_count_fits_as_configured():
    """FSDP shards weights, not activations: at batch 4 no GPU count fits a 235B model, at batch 1 some do."""
    m = P.spec_from_params(235_000_000_000, "big-235b")
    r = P.plan(m, P.Workload(batch_size=4, seq_len=2048), H100x8)
    assert r["verdict"] == "infeasible" and r["min_gpus"]["fsdp"] is None
    changes = {s["change"]: s for s in r["suggestions"]}
    full = next(s for c, s in changes.items() if c.startswith("Use ") and "batch of 1" in c)
    assert full["workload"] == {"batch_size": 1, "grad_ckpt": True} and full["result"].startswith("FSDP x")
    lora = next(s for c, s in changes.items() if c.startswith("Switch to LoRA (r=16) and use"))
    assert int(lora["result"].split("x")[1]) < int(full["result"].split("x")[1])
    assert r["advice"]["others"]


def test_nothing_fits_at_any_size_says_so():
    m = P.spec_from_params(235_000_000_000, "big-235b")
    r = P.plan(m, P.Workload(batch_size=1, seq_len=1_048_576, method="qlora"), H100x8)
    assert r["verdict"] == "infeasible" and not r["suggestions"]
    assert "Nothing up to 1,024 GPUs fits" in r["notes"][0]


# --- MoE configs the planner must read right (shared experts, dense first layers, expert width) ---

ERGO_CONFIG = {  # huggingface.co/Amazon-FMR/Ergo config.json (the fields the planner reads)
    "model_type": "ergo", "hidden_size": 8192, "num_hidden_layers": 64, "num_attention_heads": 64,
    "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 4096, "moe_intermediate_size": 4096,
    "first_dense_intermediate_size": 32768, "num_dense_blocks": 1, "shared_intermediate_size": 8192,
    "num_experts": 256, "num_experts_per_tok": 8, "vocab_size": 262144, "tie_word_embeddings": False,
    "rope_theta": 1e6, "local_attention_window": 512, "global_attention_every_n_layers": 4,
}


def test_ergo_config_matches_the_hub_parameter_count():
    spec = P.spec_from_hf_config(ERGO_CONFIG, "Amazon-FMR/Ergo")
    assert spec.params == pytest.approx(1_105_550_933_760, rel=0.005)     # Hub safetensors total
    assert spec.active_params == pytest.approx(55e9, rel=0.05)            # model card: 55B active
    assert (spec.shared_ffn, spec.dense_layers, spec.dense_ffn, spec.gated_mlp) == (8192, 1, 32768, False)


@pytest.mark.parametrize("name", ["Amazon-FMR/Ergo", "Amazon-FMR/Ergo-bf16", "amazon-fmr/ergo-mxfp8"])
def test_ergo_preset_works_offline(name):
    spec = P.resolve_spec(name)
    assert spec.source == "preset" and spec.params == P.spec_from_hf_config(ERGO_CONFIG).params
    assert not spec.five_d_ready


def test_a_trillion_parameter_moe_never_fits_one_gpu():
    """The bug this guards: an unreadable config fell back to a 350M guess -> "Fits on one GPU"."""
    spec = P.resolve_spec("Amazon-FMR/Ergo-bf16")
    for method in ("full", "lora", "qlora"):
        r = P.plan(spec, P.Workload(method=method, seq_len=4096), P.Cluster(gpu_mem_gb=192, gpus_per_node=8, gpu_name="b200"))
        assert r["verdict"] == "infeasible", method
    r = P.plan(spec, P.Workload(method="lora"), H100x8)
    assert any("Expert parallelism exists only under strategy: 5d" in n for n in r["notes"])


def test_moe_expert_width_is_moe_intermediate_size():
    """Qwen3-30B-A3B: intermediate_size (6144) is not the expert width (768); reading it gave ~230B."""
    cfg = {"model_type": "qwen3_moe", "hidden_size": 2048, "num_hidden_layers": 48, "num_attention_heads": 32,
           "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 6144, "moe_intermediate_size": 768,
           "num_experts": 128, "num_experts_per_tok": 8, "vocab_size": 151936, "tie_word_embeddings": False,
           "hidden_act": "silu"}
    spec = P.spec_from_hf_config(cfg)
    assert spec.params == pytest.approx(30.5e9, rel=0.02)
    assert spec.active_params == pytest.approx(3.3e9, rel=0.05)


def test_deepseek_shared_experts_and_dense_first_layers():
    """DeepSeek-V3: 1 shared expert of moe width, 3 dense layers of intermediate_size (MLA is not modelled)."""
    cfg = {"model_type": "deepseek_v3", "hidden_size": 7168, "num_hidden_layers": 61, "num_attention_heads": 128,
           "num_key_value_heads": 128, "intermediate_size": 18432, "moe_intermediate_size": 2048,
           "n_routed_experts": 256, "n_shared_experts": 1, "first_k_dense_replace": 3, "num_experts_per_tok": 8,
           "vocab_size": 129280, "tie_word_embeddings": False}
    spec = P.spec_from_hf_config(cfg)
    assert (spec.shared_ffn, spec.dense_layers, spec.dense_ffn) == (2048, 3, 18432)
    assert spec.params == pytest.approx(671e9, rel=0.03)
    assert spec.active_params == pytest.approx(37e9, rel=0.06)


def test_unknown_size_is_an_error_not_a_guess():
    with pytest.raises(P.UnknownModelError, match="Cannot tell the size"):
        P.resolve_spec("some-org/mystery-model")
    assert P.resolve_spec("some-org/mystery-7B").params == 7e9               # a size in the name still works
    assert P._reward_model_params("some-org/mystery-model") == 0.0
