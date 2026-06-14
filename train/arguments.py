from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    model_path: str = field(
        metadata={"help": "Path to the pretrained InternVL-U checkpoint."}
    )
    torch_dtype: str = field(
        default="bfloat16",
        metadata={"help": "Model dtype: bfloat16, float16, or float32."},
    )
    freeze_vlm: bool = field(
        default=False,
        metadata={"help": "Freeze the VLM branch."},
    )
    freeze_vision_model: bool = field(
        default=False,
        metadata={"help": "Freeze the vision encoder inside the VLM."},
    )
    freeze_language_model: bool = field(
        default=False,
        metadata={"help": "Freeze the language model inside the VLM."},
    )
    freeze_generation_decoder: bool = field(
        default=False,
        metadata={"help": "Freeze the diffusion generation decoder."},
    )
    freeze_vae: bool = field(
        default=True,
        metadata={"help": "Freeze the VAE. This should usually stay true."},
    )


@dataclass
class DataArguments:
    train_jsonl: str = field(
        metadata={"help": "JSONL file with document understanding/editing samples."}
    )
    image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Optional root used to resolve relative image paths."},
    )
    max_length: int = field(
        default=4096,
        metadata={"help": "Tokenizer max length for understanding samples."},
    )
    edit_height: Optional[int] = field(
        default=None,
        metadata={"help": "Optional generated/edit target height. Defaults to sample target height."},
    )
    edit_width: Optional[int] = field(
        default=None,
        metadata={"help": "Optional generated/edit target width. Defaults to sample target width."},
    )
    num_workers: int = field(default=4)
    pin_memory: bool = field(default=True)


@dataclass
class TrainingArguments:
    output_dir: str = field(default="results/internvlu_doc")
    run_name: str = field(default="internvlu-doc-train")
    seed: int = field(default=42)
    total_steps: int = field(default=1000)
    batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=1)
    learning_rate: float = field(default=1e-5)
    min_learning_rate: float = field(default=1e-7)
    weight_decay: float = field(default=0.0)
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.95)
    adam_epsilon: float = field(default=1e-8)
    max_grad_norm: float = field(default=1.0)
    warmup_steps: int = field(default=100)
    lr_scheduler: str = field(
        default="constant",
        metadata={"help": "constant or cosine."},
    )
    ce_weight: float = field(default=1.0)
    diffusion_weight: float = field(default=1.0)
    log_every: int = field(default=10)
    save_every: int = field(default=500)
    resume_from: Optional[str] = field(default=None)
    save_model_only: bool = field(
        default=False,
        metadata={"help": "Only save model weights, not optimizer/scheduler state."},
    )
    distributed: bool = field(
        default=True,
        metadata={"help": "Use torch.distributed when launched by torchrun."},
    )
    gradient_checkpointing: bool = field(default=True)
    mixed_precision: bool = field(default=True)
    report_to_wandb: bool = field(default=False)
    wandb_project: str = field(default="internvlu-doc")
    diffusion_target: str = field(
        default="velocity",
        metadata={"help": "Diffusion target: velocity or noise."},
    )
    flow_shift: float = field(
        default=3.0,
        metadata={"help": "Timestep shift used for flow-style training."},
    )

