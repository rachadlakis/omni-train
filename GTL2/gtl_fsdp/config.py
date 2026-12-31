"""Run settings: one YAML file, plus `key=value` overrides on the command line.

    python -m gtl_fsdp.train --config configs/gtl.yaml seed=1 gtl.mode=update run_name=gtl_s1

Dotted keys reach inside a section (train.lr=2e-5). Unknown keys are an error, so a typo
never silently does nothing.
"""

from dataclasses import dataclass, field, asdict, fields, is_dataclass
import argparse
import yaml


@dataclass
class DataConfig:
    dataset: str = "suolyer/pile_dm-mathematics"   # HF name, or a local .json/.jsonl/.txt file
    dataset_config: str = ""                       # HF subset name, "" = none
    train_split: str = "validation[:10%]"
    val_split: str = "validation[10%:]"
    text_field: str = "text"
    max_length: int = 2048                         # longer texts are cut to this many tokens
    max_train_samples: int = 0                     # 0 = all
    max_val_samples: int = 300                     # 0 = all


@dataclass
class TrainConfig:
    epochs: int = 10
    max_steps: int = 0                 # 0 = no limit. Use the same value for every scout.
    batch_size: int = 1                # per GPU
    lr: float = 1e-5
    weight_decay: float = 0.0
    warmup_steps: int = 0
    lr_scheduler: str = "constant"     # constant | linear | cosine
    grad_clip: float = 1.0             # 0 = off
    patience: int = 3                  # early stopping on validation loss, 0 = off
    eval_every_epochs: int = 1
    mixed_precision: bool = True       # float32 weights, bfloat16 maths (GPU only)
    gradient_checkpointing: bool = False
    save: str = "none"                 # none | final | best  (full float32 weights, rank 0)


@dataclass
class GTLConfig:
    mode: str = "off"                  # off | update (the Adam fix) | grad (old way, for comparison)
    guidance_path: str = ""            # .pt file from `python -m gtl_fsdp.guidance build`


@dataclass
class Config:
    model_name: str = "meta-llama/Llama-3.2-1B"
    run_name: str = "run"
    output_dir: str = "outputs"
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    gtl: GTLConfig = field(default_factory=GTLConfig)

    def to_dict(self):
        return asdict(self)


def _cast(value: str, current):
    if isinstance(current, bool):
        if value.lower() in ("1", "true", "yes", "on"):
            return True
        if value.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"expected true/false, got {value!r}")
    if isinstance(current, int):
        return int(float(value)) if "e" in value.lower() else int(value)
    if isinstance(current, float):
        return float(value)
    return value


def _apply(obj, data: dict, prefix=""):
    names = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            raise ValueError(f"Unknown setting: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"{prefix}{key} must be a section")
            _apply(current, value, prefix=f"{prefix}{key}.")
        else:
            if isinstance(value, str) and not isinstance(current, str):
                value = _cast(value, current)      # e.g. YAML reads 1e-5 as text
            elif isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            elif value is None and isinstance(current, str):
                value = ""
            setattr(obj, key, value)


def _override(cfg: Config, item: str):
    if "=" not in item:
        raise ValueError(f"Override must look like key=value, got {item!r}")
    key, value = item.split("=", 1)
    obj, parts = cfg, key.strip().split(".")
    for p in parts[:-1]:
        if not hasattr(obj, p) or not is_dataclass(getattr(obj, p)):
            raise ValueError(f"Unknown section: {p}")
        obj = getattr(obj, p)
    if not hasattr(obj, parts[-1]):
        raise ValueError(f"Unknown setting: {key}")
    setattr(obj, parts[-1], _cast(value.strip(), getattr(obj, parts[-1])))


def validate(cfg: Config):
    if cfg.gtl.mode not in ("off", "update", "grad"):
        raise ValueError("gtl.mode must be off, update or grad")
    if cfg.gtl.mode != "off" and not cfg.gtl.guidance_path:
        raise ValueError("gtl.guidance_path is required when gtl.mode is not off")
    if cfg.train.lr_scheduler not in ("constant", "linear", "cosine"):
        raise ValueError("train.lr_scheduler must be constant, linear or cosine")
    if cfg.train.save not in ("none", "final", "best"):
        raise ValueError("train.save must be none, final or best")
    if cfg.train.batch_size < 1 or cfg.train.epochs < 1:
        raise ValueError("train.batch_size and train.epochs must be at least 1")


def load_config(argv=None) -> Config:
    parser = argparse.ArgumentParser(description="GTL + FSDP2 trainer")
    parser.add_argument("--config", required=True, help="YAML file")
    parser.add_argument("overrides", nargs="*", help="key=value, e.g. seed=1 train.lr=2e-5")
    args = parser.parse_args(argv)
    cfg = Config()
    with open(args.config) as f:
        _apply(cfg, yaml.safe_load(f) or {})
    for item in args.overrides:
        _override(cfg, item)
    validate(cfg)
    return cfg
