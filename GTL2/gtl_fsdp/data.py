"""Data: load, tokenize, batch. Padding never counts in the loss (label -100).

Every rank must run the same number of batches, or FSDP's collectives hang:
  * training uses DistributedSampler (it repeats a few samples to even out the ranks);
  * validation gives each rank an equal share, and marks any filler sample with keep=0
    so it is not counted. Validation order is fixed, so the same model always gets
    the same validation loss.
"""

import os

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from datasets import load_dataset


def load_texts(dataset: str, dataset_config: str, split: str, text_field: str, max_samples: int):
    """Returns a list of non-empty texts. `dataset` is a HF name or a local .json/.jsonl/.txt/.csv file."""
    ext = os.path.splitext(dataset)[1].lower()
    if os.path.isfile(dataset) and ext in (".json", ".jsonl", ".txt", ".csv"):
        kind = {"jsonl": "json"}.get(ext[1:], ext[1:])
        kind = "text" if kind == "txt" else kind
        ds = load_dataset(kind, data_files=dataset, split=split)
    else:
        ds = load_dataset(dataset, dataset_config or None, split=split)
    texts = [t for t in ds[text_field] if isinstance(t, str) and t.strip()]
    return texts[:max_samples] if max_samples else texts


class TokenizedTexts(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.items = []
        for i in range(0, len(texts), 256):
            enc = tokenizer(texts[i:i + 256], truncation=True, max_length=max_length)
            self.items.extend(torch.tensor(ids, dtype=torch.long) for ids in enc["input_ids"] if len(ids) > 1)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class _EvalShard(Dataset):
    """This rank's equal share of the validation set: (tokens, keep). keep=0 marks filler."""

    def __init__(self, base: Dataset, rank: int, world_size: int):
        idx = list(range(rank, len(base), world_size))
        per_rank = (len(base) + world_size - 1) // world_size
        self.base = base
        self.pairs = [(i, 1) for i in idx] + [(0, 0)] * (per_rank - len(idx))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        i, keep = self.pairs[k]
        return self.base[i], keep


def make_collate(pad_id: int):
    def collate(batch):
        if isinstance(batch[0], tuple):
            seqs, keep = zip(*batch)
            keep = torch.tensor(keep, dtype=torch.long)
        else:
            seqs, keep = batch, None
        lengths = torch.tensor([len(s) for s in seqs])
        input_ids = pad_sequence(list(seqs), batch_first=True, padding_value=pad_id)
        attention_mask = (torch.arange(input_ids.size(1))[None, :] < lengths[:, None]).long()
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100          # padding never counts (mask by attention, not pad id: pad == eos)
        out = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
        if keep is not None:
            out["labels"][keep == 0] = -100          # filler samples never count either
        return out
    return collate


def build_loaders(cfg, tokenizer, rank: int, world_size: int):
    d = cfg.data
    train_texts = load_texts(d.dataset, d.dataset_config, d.train_split, d.text_field, d.max_train_samples)
    val_texts = load_texts(d.dataset, d.dataset_config, d.val_split, d.text_field, d.max_val_samples) if d.val_split else []
    train_ds = TokenizedTexts(train_texts, tokenizer, d.max_length)
    collate = make_collate(tokenizer.pad_token_id)

    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed, drop_last=False)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, sampler=sampler, collate_fn=collate,
                              num_workers=2, pin_memory=torch.cuda.is_available())
    val_loader = None
    if val_texts:
        val_ds = _EvalShard(TokenizedTexts(val_texts, tokenizer, d.max_length), rank, world_size)
        val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate,
                                num_workers=2, pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, len(train_ds), (len(val_texts) if val_texts else 0)
