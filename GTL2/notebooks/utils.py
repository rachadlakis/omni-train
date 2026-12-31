"""
utils.py  (fixed version)

Same function names and arguments as the old utils.py, so old notebooks keep working.
What changed (search for "FIX"):
  1. Padding is no longer counted in the loss (labels = -100 on padding).
  2. GTL guidance is applied to the final weight change after the optimizer step
     (guidance_mode="update", the default). With AdamW, multiplying the gradient
     ("grad", the old way) is mostly cancelled by Adam, and weight decay still moves
     weights with guidance 0. guidance_mode="grad" keeps the old behaviour for comparison.
  3. evaluate_model() puts the model back in training mode afterwards.
  4. Mixed precision fixed: the old code passed 'cuda' to torch.cuda.amp.autocast / GradScaler,
     where the first argument means something else. Now uses torch.amp with a chosen dtype.
  5. A warning is printed if the model weights are bfloat16: small updates are rounded away.
     Load the model in float32 and use with_autocast=True instead.
  6. train_model() always tracks the best validation loss and its epoch (also returned).
  7. rescale_matrix_layer_by_layer() no longer divides by zero.
  8. New helpers: set_seed, shuffle_guidance_matrix (random-mask baseline),
     guidance_stats, plot_experiments (any number of runs), make_collate_fn.
  9. GTL2: uses only the FIXED GTL library (guided_transfer_learning_library_2, v0.2.0). guidance_mode="grad"
     calls its apply_guidance(); guidance_mode="update" uses the same formula as its apply_guidance_to_update(),
     with a buffer reused every step instead of a new copy of the weights.
Removed: duplicate copies of count_trainable_layers and count_parameters.
"""
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os
import random
try:
    import seaborn as sns   # optional: nicer histograms (plain matplotlib is used without it)
except ImportError:
    sns = None
try:
    import boto3            # only for S3 download / upload
except ImportError:
    boto3 = None
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, get_linear_schedule_with_warmup
import warnings
import logging
import sys
import json

# The professor's GTL library, FIXED version (v0.2.0), from GTL2/guided_transfer_learning_library_2.
# The old library (./src) is never used.
_LIB_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "guided_transfer_learning_library_2", "src"))
if _LIB_SRC not in sys.path:
    sys.path.insert(0, _LIB_SRC)
import guided_transfer_learning as gtl
if not hasattr(gtl, "apply_guidance_to_update"):
    raise ImportError(f"{gtl.__file__} is the OLD GTL library. Use the fixed one in {_LIB_SRC}.")

########################################################################################################################
# S3


def download_from_s3(bucket_name, s3_file_path, local_file_path):
    s3 = boto3.client('s3')
    s3.download_file(bucket_name, s3_file_path, local_file_path)
    print(f'File s3://{bucket_name}/{s3_file_path} downloaded to {local_file_path}')


def upload_to_s3(local_file_path, bucket_name, s3_file_path):
    s3 = boto3.client('s3')
    s3.upload_file(local_file_path, bucket_name, s3_file_path)

########################################################################################################################
# Reproducibility  (NEW)


def set_seed(seed):
    """Same seed = same start and same data order, so two runs can be compared fairly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

########################################################################################################################
# Plots


def plot_multiple_results(results_list, title="Train and Validation Results (Accuracy and Loss)", legend_fontsize=9, nb_epochs_toplot=None):
    fig, axs = plt.subplots(1, 2, figsize=(40, 10))
    styles = [{'linestyle': (0, (1, 1)), 'marker': 'o', 'color': '#2ca02c'}, {'linestyle': 'dashdot', 'marker': 'x', 'color': '#1f77b4'},
              {'linestyle': (0, (5, 1)), 'marker': 's', 'color': '#d62728'}, {'linestyle': (5, (10, 3)), 'marker': 'd', 'color': '#ff7f0e'}]
    for i, results in enumerate(results_list):
        train_loss, train_acc = results['train_results']
        val_loss, val_acc = results['validation_results']
        if nb_epochs_toplot is None:
            max_epochs = max(max(len(train_acc) for results in results_list), max(len(val_acc) for results in results_list), max(len(train_loss) for results in results_list), max(len(val_loss) for results in results_list))
        else:
            max_epochs = nb_epochs_toplot
        train_loss, train_acc, val_loss, val_acc = train_loss[:max_epochs], train_acc[:max_epochs], val_loss[:max_epochs + 1], val_acc[:max_epochs + 1],
        style = styles[i % len(styles)]
        axs[0].plot(range(1, len(train_acc) + 1), train_acc, marker=style['marker'], markersize=3, color=style['color'], label=f'Training Accuracy Selection {i+1}')
        axs[0].plot(val_acc, linestyle=style['linestyle'], marker=style['marker'], markersize=3, color=style['color'], label=f'Validation Accuracy Selection {i+1}')
        axs[1].plot(range(1, len(train_loss) + 1), train_loss, marker=style['marker'], markersize=3, color=style['color'], label=f'Training Loss Selection {i+1}')
        axs[1].plot(val_loss, linestyle=style['linestyle'], marker=style['marker'], markersize=3, color=style['color'], label=f'Validation Loss Selection {i+1}')
    for ax in axs:
        ax.set_xticks(range(0, max_epochs + 1, 2))
    axs[0].set_xlabel('Epoch'); axs[0].set_ylabel('Accuracy'); axs[0].set_title('Training and Validation Accuracy'); axs[0].legend(fontsize=legend_fontsize)
    axs[1].set_xlabel('Epoch'); axs[1].set_ylabel('Loss'); axs[1].set_title('Training and Validation Loss'); axs[1].legend(fontsize=legend_fontsize)
    fig.suptitle(title)
    plt.show()


def plot_results(results, title="Train and Validation Loss"):
    train_loss = results['train_results'][0]
    val_loss = results['validation_results'][0]
    fig, axs = plt.subplots(figsize=(8, 3))
    axs.plot(range(1, len(train_loss) + 1), train_loss, label='Training Loss')
    axs.plot(val_loss, label='Validation Loss')
    axs.set_xlabel('Epoch'); axs.set_ylabel('Loss'); axs.set_title(title); axs.legend()
    plt.show()


def plot_two_experiments_with_grid(results1, results2, title="Train and Validation Loss Comparison"):
    plot_experiments({"With GTL": results1, "Without GTL": results2}, title=title)


def plot_experiments(results_dict, title="Train and Validation Loss Comparison", annotate_every=5):
    """NEW: plot any number of runs. results_dict = {"name": results_from_train_model, ...}"""
    fig, axs = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10.colors
    for i, (name, res) in enumerate(results_dict.items()):
        c = colors[i % 10]
        train_loss = res['train_results'][0]
        axs.plot(range(1, len(train_loss) + 1), train_loss, label=f'Training Loss ({name})', color=c, marker='o', linestyle='-', linewidth=2, alpha=0.6)
        if 'validation_results' in res:
            val_loss = res['validation_results'][0]
            axs.plot(val_loss, label=f'Validation Loss ({name})', color=c, marker='s', linestyle='--', linewidth=2)
            if 'best_epoch' in res:
                axs.scatter([res['best_epoch']], [res['best_val_loss']], s=160, facecolors='none', edgecolors=c, linewidths=2)
            for j, loss in enumerate(val_loss):
                if annotate_every and j % annotate_every == 0:
                    axs.text(j, loss, f'{loss:.4f}', fontsize=8, color=c)
    axs.grid(visible=True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    axs.set_xlabel('Epoch', fontsize=14); axs.set_ylabel('Loss', fontsize=14); axs.set_title(title, fontsize=16)
    axs.legend(fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_loss_results(results, title="Train and Validation Loss"):
    train_loss = results['train_results'][0]
    fig, axs = plt.subplots(figsize=(8, 3))
    axs.plot(range(len(train_loss)), train_loss, label='Training Loss')
    axs.set_xlabel('Epoch'); axs.set_ylabel('Loss'); axs.set_title(title); axs.legend()
    plt.show()


def plot_results_dotted(results, title="Train and Validation Loss"):
    train_loss = results['train_results'][0]
    val_loss = results['validation_results'][0]
    print(train_loss)
    print(val_loss)
    fig, axs = plt.subplots(figsize=(8, 3))
    axs.plot(range(1, len(train_loss) + 1), train_loss, label='Training Loss')
    axs.plot(val_loss, label='Validation Loss', linestyle='--',)
    axs.set_xlabel('Epoch'); axs.set_ylabel('Loss'); axs.set_title(title); axs.legend()
    plt.show()


def plot_results_with_grid(results, title="Train and Validation Loss"):
    plot_experiments({"run": results}, title=title)


def _hist(values, **kw):
    """seaborn histogram if seaborn is installed, otherwise a plain matplotlib one."""
    if sns is not None:
        sns.histplot(values, bins='auto', **kw)
    else:
        plt.hist(values, bins='auto', color=kw.get('color'), edgecolor=kw.get('edgecolor'), alpha=kw.get('alpha', 1.0))


def plot_textDataset_distribution(dataset, title, xlabel_title, ylabel_title, xlim, kde=False):
    plt.figure(figsize=(10, 3))
    plt.xlim(0, xlim)
    _hist(dataset['Context_length'], kde=kde)
    plt.title(title); plt.xlabel(xlabel_title); plt.ylabel(ylabel_title)
    plt.show()


def plot_subset_token_length_distribution(data_loader, xlim_padding=10, color='skyblue'):
    labels = [len(item['input_ids'][0]) for item in data_loader]
    plt.figure(figsize=(10, 5))
    _hist(labels, kde=True, color=color, edgecolor='black', alpha=0.7)
    plt.xlim(0, max(labels) + xlim_padding)
    plt.xlabel('Token Sequence Length'); plt.ylabel('Frequency'); plt.title('Distribution of Token Sequence Lengths')
    plt.show()

########################################################################################################################
# Model helpers


def check_trainable_layers(model):
    for name, param in model.named_parameters():
        print(f"{name} is || {'TRAINABLE' if param.requires_grad else 'NOT TRAINABLE'} || ")


def list_model_layers(model):
    for name, param in model.named_parameters():
        print(f"{name}")


def count_trainable_layers(model):
    return sum(1 for p in model.parameters() if p.requires_grad)


def count_parameters(model):
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))


def unfreeze_BERT_layers(bert, nb_layer_to_unfreeze):
    if 0 < nb_layer_to_unfreeze <= len(bert.encoder.layer):
        for layer in bert.encoder.layer[-nb_layer_to_unfreeze:]:
            for param in layer.parameters():
                param.requires_grad = True
        for layer in bert.encoder.layer[:len(bert.encoder.layer) - nb_layer_to_unfreeze]:
            for param in layer.parameters():
                param.requires_grad = False
    else:
        print(" Number of unfreeze layers is larger than number of layers or less than 1.")


def unfreeze_all_Llama_layers(model):
    for param in model.parameters():
        param.requires_grad = True


def get_cuda_summary():
    print(torch.cuda.memory_summary())


def print_model_layers(module, prefix=''):
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        print(full_name)
        print_model_layers(child, full_name)

########################################################################################################################
# Guidance matrix helpers


def rescale_matrix_layer_by_layer(matrix):
    """FIX 7: same as before (divide each layer by its max - min), but skips flat layers instead of dividing by zero."""
    for layer in matrix:
        rng = torch.amax(matrix[layer]) - torch.amin(matrix[layer])
        if rng > 0:
            matrix[layer] = matrix[layer] / rng


def shuffle_guidance_matrix(guidance_matrix, seed=0):
    """NEW: random-mask baseline. Same values, shuffled inside each layer.
    Same number of free weights per layer, but NOT chosen by the scouts."""
    gen = torch.Generator(device='cpu').manual_seed(seed)
    out = {}
    for name, g in guidance_matrix.items():
        perm = torch.randperm(g.numel(), generator=gen).to(g.device)
        out[name] = g.flatten()[perm].view_as(g).clone()
    return out


def guidance_stats(guidance_matrix, name="guidance"):
    """NEW: quick check of a guidance matrix (fast, no Python lists)."""
    total = sum(g.numel() for g in guidance_matrix.values())
    zeros = sum((g == 0).sum().item() for g in guidance_matrix.values())
    ones = sum((g == 1).sum().item() for g in guidance_matrix.values())
    vmin = min(g.min().item() for g in guidance_matrix.values())
    vmax = max(g.max().item() for g in guidance_matrix.values())
    vmean = sum(g.double().sum().item() for g in guidance_matrix.values()) / total
    print(f"{name}: min {vmin:.4g} | max {vmax:.4g} | mean {vmean:.4g} | exactly 0: {100*zeros/total:.2f}% | exactly 1: {100*ones/total:.2f}%")
    if zeros == total:
        print("  WARNING: every value is 0 -> nothing can learn.")
    if ones == total:
        print("  WARNING: every value is 1 -> the guidance does nothing (same as normal training).")
    return {"min": vmin, "max": vmax, "mean": vmean, "zero_fraction": zeros / total, "one_fraction": ones / total}


def _prepare_guidance(model, guidance_matrix):
    """Match guidance tensors to the model's weights (same device and dtype)."""
    params = dict(model.named_parameters())
    guide, missing = {}, []
    for name, p in params.items():
        if name in guidance_matrix:
            g = guidance_matrix[name]
            if g.shape != p.shape:
                raise ValueError(f"Guidance shape {tuple(g.shape)} != weight shape {tuple(p.shape)} for {name}")
            guide[name] = g.to(device=p.device, dtype=torch.float32)
        else:
            missing.append(name)
    if missing:
        print(f"  Warning: {len(missing)} weights have no guidance and train freely, e.g. {missing[:3]}")
    return params, guide

########################################################################################################################
# Data


def make_collate_fn(pad_token_id):
    """NEW: pads a batch. Padding gets attention_mask 0 (and is skipped in the loss by train_model)."""
    def collate_fn(batch):
        input_ids = pad_sequence([item['input_ids'] for item in batch], batch_first=True, padding_value=pad_token_id)
        attention_mask = pad_sequence([item['attention_mask'] for item in batch], batch_first=True, padding_value=0)
        return {'input_ids': input_ids, 'attention_mask': attention_mask}
    return collate_fn


def _labels_from_batch(input_ids, attention_mask):
    """FIX 1: copy of input_ids with padding set to -100, so padding is not counted in the loss."""
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return labels


class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer, max_length=None):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = self.tokenizer(self.texts[idx], max_length=self.max_length, truncation=True, padding=False, return_tensors="pt")
        return {"input_ids": tokens['input_ids'].squeeze(0), "attention_mask": tokens['attention_mask'].squeeze(0)}


class CustomDataset_tokenize_onLoad(torch.utils.data.Dataset):
    # Pre-tokenization (faster, more RAM usage)
    def __init__(self, texts, tokenizer, max_length=None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.tokenized_texts = [self.tokenizer(text, max_length=self.max_length, truncation=True, padding=False, return_tensors="pt") for text in texts]

    def __len__(self):
        return len(self.tokenized_texts)

    def __getitem__(self, idx):
        t = self.tokenized_texts[idx]
        return {"input_ids": t['input_ids'].squeeze(0), "attention_mask": t['attention_mask'].squeeze(0)}

########################################################################################################################
# Training


def _autocast(device, enabled, dtype):
    device_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    return torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=enabled)


def train_model(model, optimizer, epochs, train_loader, validation_loader, device, with_early_stopping=True, train_verbose=True,
                eval_verbose=True, with_GTL=False, guidance_matrix=None, with_autocast=False, patience=3, with_lr_sceduler=False,
                time_to_sleep=5, empty_cache=False,
                guidance_mode="update", autocast_dtype=torch.bfloat16):
    """
    Same arguments as before, plus two new ones (with safe defaults):
      guidance_mode  = "update" (FIX 2, default): new_weight = old_weight + guidance * (change made by the optimizer)
                       "grad"   (old way): gradient *= guidance before optimizer.step()
      autocast_dtype = torch.bfloat16 (default, no GradScaler needed) or torch.float16 (uses a GradScaler)
    Returns the same dictionary as before, plus 'best_val_loss' and 'best_epoch'.
    """
    if with_GTL and guidance_matrix is None:
        print('Guidance matrix is not provided')
        return None
    if guidance_mode not in ("update", "grad"):
        raise ValueError("guidance_mode must be 'update' or 'grad'")

    # FIX 5: warn about bfloat16 weights
    if any(p.dtype == torch.bfloat16 and p.requires_grad for p in model.parameters()):
        print("WARNING: model weights are bfloat16. Small updates (lr * step ~ 1e-5) are rounded away, so many weights never change.\n"
              "         Load the model with dtype=torch.float32 and use with_autocast=True instead.")

    params, guide = (None, None)
    before = None
    if with_GTL:
        params, guide = _prepare_guidance(model, guidance_matrix)
        if guidance_mode == "update":
            before = {n: torch.empty_like(params[n]) for n in guide}
        print(f"GTL on: guidance applied to the {'weight change (after the optimizer)' if guidance_mode == 'update' else 'gradient (old way)'}")

    best_val_loss, best_epoch = float('inf'), 0
    epochs_without_improvement = 0
    skip = 2000 if epochs > 10000 else 300 if epochs > 1000 else 30 if epochs > 100 else 5 if epochs > 10 else 1
    model.train()
    train_loss_vals = []; val_loss_vals = []

    num_training_steps = len(train_loader) * epochs
    lr_scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=num_training_steps) if with_lr_sceduler else None

    # FIX 4: correct mixed precision. bf16 needs no scaler; fp16 does.
    use_scaler = with_autocast and autocast_dtype == torch.float16
    grad_scaler = torch.amp.GradScaler('cuda') if use_scaler else None

    print("# Epoch: 0  (Before start training) ")
    if validation_loader is not None:
        val_loss = evaluate_model(model, validation_loader, device, verbose=eval_verbose, with_autocast=with_autocast, autocast_dtype=autocast_dtype)
        val_loss_vals.append(val_loss)
        best_val_loss = val_loss
    print("================================================================================================")

    for epoch in range(epochs):
        epoch_loss_sum = 0.0
        if train_verbose and ((epoch + 1) % skip == 0 or epoch == 0 or epoch == epochs - 1):
            print(f"# Epoch: {epoch+1} (Learning rate: {optimizer.param_groups[0]['lr']}) ", end='')

        for batch in tqdm(train_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = _labels_from_batch(input_ids, attention_mask)  # FIX 1

            with _autocast(device, with_autocast, autocast_dtype):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs['loss']

            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                grad_scaler.scale(loss).backward()
            else:
                loss.backward()

            # Old way: multiply the gradient (works with SGD, mostly cancelled by Adam). Fixed library function.
            if with_GTL and guidance_mode == "grad":
                gtl.apply_guidance(model, guide)

            if before is not None:
                with torch.no_grad():
                    for n in guide:
                        before[n].copy_(params[n])

            if use_scaler:
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()

            # FIX 2: keep only guidance * (what the optimizer changed). Guidance 0 = no change at all.
            if before is not None:
                with torch.no_grad():
                    for n, g in guide.items():
                        params[n].sub_(before[n]).mul_(g.to(params[n].dtype)).add_(before[n])

            epoch_loss_sum += loss.item()
            if with_lr_sceduler:
                lr_scheduler.step()
            if empty_cache:
                torch.cuda.empty_cache()

        epoch_loss = epoch_loss_sum / len(train_loader)
        train_loss_vals.append(epoch_loss)
        val_loss = None
        if validation_loader is not None:
            val_loss = evaluate_model(model, validation_loader, device, verbose=False, with_autocast=with_autocast, autocast_dtype=autocast_dtype)
            val_loss_vals.append(val_loss)
        if empty_cache:
            torch.cuda.empty_cache()

        # FIX 6: always track the best epoch, stop early only if asked
        if val_loss is not None:
            if val_loss < best_val_loss:
                best_val_loss, best_epoch = val_loss, epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        if validation_loader is not None:
            if train_verbose and ((epoch + 1) % skip == 0 or epoch == 0 or epoch == epochs - 1):
                print(f' Training loss: {epoch_loss:.4f} || Validation loss: {val_loss:.4f}')
        elif train_verbose and ((epoch + 1) % skip == 0 or epoch == 0 or epoch == epochs - 1):
            print(f' Training loss: {epoch_loss:.4f} ')

        if with_early_stopping and val_loss is not None and epochs_without_improvement >= patience:
            print(f'Early stopping: no improvement for {epochs_without_improvement} epochs.')
            print(f'- Training loss: {epoch_loss:.4f} || Validation loss: {val_loss:.4f}')
            break
        time.sleep(time_to_sleep)

    if validation_loader is not None:
        print(f"Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")
        return {'train_results': [train_loss_vals], 'validation_results': [val_loss_vals],
                'best_val_loss': best_val_loss, 'best_epoch': best_epoch}
    return {'train_results': [train_loss_vals]}


def evaluate_model(model, loader, device, verbose=True, dataset_category="Validation", with_autocast=False, autocast_dtype=torch.bfloat16):
    was_training = model.training
    model.eval()
    total_loss = 0
    if verbose:
        print(f"# Evaluating on {dataset_category} Dataset: ", end='')
    with torch.no_grad():
        for batch in tqdm(loader):
            input_ids = batch['input_ids'].to(device=device)
            attention_mask = batch['attention_mask'].to(device=device)
            labels = _labels_from_batch(input_ids, attention_mask)  # FIX 1
            with _autocast(device, with_autocast, autocast_dtype):
                loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)['loss']
            total_loss += loss.item()
    avg_loss = total_loss / len(loader)
    if verbose:
        print(f'# {dataset_category} loss: {avg_loss:.4f} ')
    model.train(was_training)  # FIX 3
    return avg_loss
