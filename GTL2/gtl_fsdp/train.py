"""Train (or fine-tune) a causal LM with FSDP2, with or without GTL.

    torchrun --nproc_per_node=4 -m gtl_fsdp.train --config configs/experiment.yaml run_name=gtl_s0 gtl.mode=update
    python -m gtl_fsdp.train --config configs/experiment.yaml       # 1 GPU also works

Every run writes outputs/<run_name>/metrics.json (losses per epoch, best validation loss and epoch).
Scouts are normal runs with gtl.mode=off and train.save=final.
"""

import json
import math
import os
import time

import torch
import yaml
from dotenv import load_dotenv
from transformers import AutoTokenizer

from gtl_fsdp.config import load_config
from gtl_fsdp.data import build_loaders
from gtl_fsdp.distributed import all_reduce_sum, barrier, cleanup, log, set_seed, setup
from gtl_fsdp.gtl import Guidance
from gtl_fsdp.model import load_sharded_model, save_full_model


def lr_factor(step, warmup, total, kind):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if kind == "constant":
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 1.0 - progress if kind == "linear" else 0.5 * (1.0 + math.cos(math.pi * progress))


def n_target_tokens(labels):
    return int((labels[:, 1:] != -100).sum().item())


@torch.no_grad()
def evaluate(model, loader, device):
    """Token-weighted loss over the whole validation set, padding and filler excluded."""
    model.eval()
    loss_sum, tokens = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        n = n_target_tokens(batch["labels"])
        loss = model(**batch).loss                 # every rank runs every batch (FSDP needs it)
        if n > 0:
            loss_sum += loss.float().item() * n
            tokens += n
    model.train()
    loss_sum, tokens = all_reduce_sum([loss_sum, tokens], device)
    return loss_sum / max(tokens, 1)


def main():
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    cfg = load_config()
    rank, world_size, local_rank, device = setup()
    set_seed(cfg.seed)
    out_dir = os.path.join(cfg.output_dir, cfg.run_name)
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    log(f"Run '{cfg.run_name}' | {world_size} process(es) | device {device} | GTL: {cfg.gtl.mode}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, token=token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = load_sharded_model(cfg.model_name, device, rank, cfg.train.mixed_precision,
                                   cfg.train.gradient_checkpointing, token)
        guidance = Guidance(model, cfg.gtl.guidance_path, cfg.gtl.mode) if cfg.gtl.mode != "off" else None

        train_loader, val_loader, n_train, n_val = build_loaders(cfg, tokenizer, rank, world_size)
        log(f"Data: {n_train} training samples, {n_val} validation samples, "
            f"{len(train_loader)} steps per epoch per process, batch {cfg.train.batch_size} per process")

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        total_steps = cfg.train.epochs * len(train_loader)
        if cfg.train.max_steps:
            total_steps = min(total_steps, cfg.train.max_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: lr_factor(s, cfg.train.warmup_steps, total_steps, cfg.train.lr_scheduler))

        history = {"train": [], "val": []}
        if val_loader is not None:
            history["val"].append(evaluate(model, val_loader, device))
            log(f"Epoch 0 | validation loss {history['val'][0]:.4f}")
        best_val = history["val"][0] if history["val"] else float("inf")
        best_epoch, bad_epochs, step = 0, 0, 0
        t_start = time.time()

        model.train()
        for epoch in range(1, cfg.train.epochs + 1):
            train_loader.sampler.set_epoch(epoch)
            loss_sum, tokens, t0 = 0.0, 0, time.time()
            for batch in train_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                loss = model(**batch).loss
                loss.backward()
                if guidance is not None:
                    guidance.after_backward()               # only does something in "grad" mode
                if cfg.train.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                if guidance is not None:
                    guidance.before_step()                  # "update" mode: remember the weights
                optimizer.step()
                if guidance is not None:
                    guidance.after_step()                   # "update" mode: keep guidance * change
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                n = n_target_tokens(batch["labels"])
                loss_sum += loss.detach().float().item() * n
                tokens += n
                step += 1
                if step % 10 == 0:
                    log(f"  step {step}/{total_steps} | loss {loss.item():.4f} | lr {scheduler.get_last_lr()[0]:.2e}")
                if cfg.train.max_steps and step >= cfg.train.max_steps:
                    break

            loss_sum, tokens = all_reduce_sum([loss_sum, tokens], device)
            history["train"].append(loss_sum / max(tokens, 1))
            msg = f"Epoch {epoch} | train loss {history['train'][-1]:.4f}"

            improved = False
            if val_loader is not None and epoch % cfg.train.eval_every_epochs == 0:
                v = evaluate(model, val_loader, device)
                history["val"].append(v)
                msg += f" | validation loss {v:.4f}"
                if v < best_val:
                    best_val, best_epoch, bad_epochs, improved = v, epoch, 0, True
                else:
                    bad_epochs += 1
            log(msg + f" | {time.time() - t0:.0f}s")

            if improved and cfg.train.save == "best":
                save_full_model(model, tokenizer, os.path.join(out_dir, "model"), rank)
                log(f"  saved best model (epoch {epoch})")
            if cfg.train.patience and bad_epochs >= cfg.train.patience:
                log(f"Early stopping: no improvement for {bad_epochs} evaluations")
                break
            if cfg.train.max_steps and step >= cfg.train.max_steps:
                log(f"Reached max_steps={cfg.train.max_steps}")
                break

        if cfg.train.save == "final":
            save_full_model(model, tokenizer, os.path.join(out_dir, "model"), rank)
            log(f"Saved final model to {os.path.join(out_dir, 'model')}")

        metrics = {
            "run_name": cfg.run_name, "seed": cfg.seed, "world_size": world_size,
            "gtl_mode": cfg.gtl.mode, "guidance_path": cfg.gtl.guidance_path,
            "guidance_stats": guidance.stats if guidance is not None else None,
            "train_loss": history["train"], "val_loss": history["val"],
            "best_val_loss": best_val if history["val"] else None, "best_epoch": best_epoch,
            "steps": step, "minutes": (time.time() - t_start) / 60,
            "n_train": n_train, "n_val": n_val,
        }
        if rank == 0:
            with open(os.path.join(out_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
        if history["val"]:
            log(f"Best validation loss {best_val:.4f} at epoch {best_epoch} | metrics: {out_dir}/metrics.json")
        barrier()
    finally:
        cleanup()


if __name__ == "__main__":
    main()
