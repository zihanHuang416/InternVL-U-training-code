import json
import logging
import os
import sys
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import HfArgumentParser, set_seed
from transformers.optimization import (
    get_constant_schedule_with_warmup,
    get_cosine_with_min_lr_schedule_with_warmup,
)

# Allow running as: python train/train_internvlu_doc.py ... from repo root.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from internvlu import InternVLUPipeline
from train.arguments import DataArguments, ModelArguments, TrainingArguments
from train.checkpoint import load_train_state, save_checkpoint
from train.collator_doc import DocumentCollator
from train.dataset_doc import DocumentJsonlDataset
from train.losses import InternVLUDocTrainingWrapper, get_torch_dtype, move_to_device


LOGGER = logging.getLogger("internvlu_doc_train")


def setup_logger(output_dir, rank):
    os.makedirs(output_dir, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout)]
    if rank == 0:
        handlers.append(logging.FileHandler(os.path.join(output_dir, "train.log")))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def distributed_info(use_distributed=True):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = use_distributed and world_size > 1
    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank() if is_distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if is_distributed else 0
    return is_distributed, rank, local_rank, world_size


def cleanup_distributed(is_distributed):
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def set_trainable(module, trainable: bool):
    for param in module.parameters():
        param.requires_grad = trainable
    module.train(trainable)


def apply_freezing(pipeline, model_args):
    if model_args.freeze_vlm:
        set_trainable(pipeline.vlm, False)
    if model_args.freeze_vision_model and hasattr(pipeline.vlm, "vision_model"):
        set_trainable(pipeline.vlm.vision_model, False)
    if model_args.freeze_language_model and hasattr(pipeline.vlm, "language_model"):
        set_trainable(pipeline.vlm.language_model, False)
    if model_args.freeze_generation_decoder:
        set_trainable(pipeline.generation_decoder, False)
    if model_args.freeze_vae:
        set_trainable(pipeline.vae, False)


def set_frozen_modules_eval(pipeline, model_args):
    if model_args.freeze_vlm:
        pipeline.vlm.eval()
    if model_args.freeze_vision_model and hasattr(pipeline.vlm, "vision_model"):
        pipeline.vlm.vision_model.eval()
    if model_args.freeze_language_model and hasattr(pipeline.vlm, "language_model"):
        pipeline.vlm.language_model.eval()
    if model_args.freeze_generation_decoder:
        pipeline.generation_decoder.eval()
    if model_args.freeze_vae:
        pipeline.vae.eval()


def enable_gradient_checkpointing(pipeline):
    for module in (pipeline.vlm, pipeline.generation_decoder.decoder):
        if hasattr(module, "gradient_checkpointing_enable"):
            try:
                module.gradient_checkpointing_enable()
                continue
            except Exception:
                pass
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = True


def build_optimizer(model, args):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters. Check freeze_* arguments.")
    return torch.optim.AdamW(
        params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )


def build_scheduler(optimizer, args):
    if args.lr_scheduler == "constant":
        return get_constant_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps)
    if args.lr_scheduler == "cosine":
        return get_cosine_with_min_lr_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=args.warmup_steps,
            num_training_steps=args.total_steps,
            min_lr=args.min_learning_rate,
        )
    raise ValueError(f"Unsupported lr_scheduler={args.lr_scheduler!r}")


def reduce_mean(value, is_distributed):
    if not is_distributed:
        return value
    tensor = value.detach().float().clone()
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return tensor


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for InternVL-U training")

    is_distributed, rank, local_rank, world_size = distributed_info(training_args.distributed)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    setup_logger(training_args.output_dir, rank)

    set_seed(training_args.seed + rank)
    dtype = get_torch_dtype(model_args.torch_dtype)

    load_path = model_args.model_path
    if training_args.resume_from:
        resume_pipeline = os.path.join(training_args.resume_from, "pipeline")
        if os.path.isdir(resume_pipeline):
            load_path = resume_pipeline

    LOGGER.info("Loading InternVL-U pipeline from %s", load_path)
    pipeline = InternVLUPipeline.from_pretrained(load_path, torch_dtype=dtype)
    pipeline.to(device)
    pipeline.vlm.train()
    pipeline.generation_decoder.train()
    pipeline.vae.eval()

    apply_freezing(pipeline, model_args)
    if training_args.gradient_checkpointing:
        enable_gradient_checkpointing(pipeline)

    wrapper = InternVLUDocTrainingWrapper(
        pipeline,
        diffusion_target=training_args.diffusion_target,
        flow_shift=training_args.flow_shift,
    ).to(device)

    trainable = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    total = sum(p.numel() for p in wrapper.parameters())
    LOGGER.info("Trainable parameters: %.3fB / %.3fB", trainable / 1e9, total / 1e9)

    dataset = DocumentJsonlDataset(data_args.train_jsonl, image_root=data_args.image_root)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if is_distributed else None
    collator = DocumentCollator(
        pipeline.processor,
        max_length=data_args.max_length,
        edit_height=data_args.edit_height,
        edit_width=data_args.edit_width,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=training_args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=data_args.num_workers,
        pin_memory=data_args.pin_memory,
        collate_fn=collator,
        drop_last=False,
    )

    optimizer = build_optimizer(wrapper, training_args)
    scheduler = build_scheduler(optimizer, training_args)
    start_step = load_train_state(training_args.resume_from, optimizer=optimizer, scheduler=scheduler)
    LOGGER.info("Starting at step %d", start_step)

    if is_distributed:
        wrapper = DDP(wrapper, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    wandb = None
    if rank == 0 and training_args.report_to_wandb:
        import wandb as wandb_lib

        wandb = wandb_lib
        wandb.init(project=training_args.wandb_project, name=training_args.run_name)
        wandb.config.update(vars(model_args))
        wandb.config.update(vars(data_args))
        wandb.config.update(vars(training_args))

    wrapper.train()
    set_frozen_modules_eval(unwrap_model(wrapper).pipeline, model_args)
    optimizer.zero_grad(set_to_none=True)
    global_step = start_step
    micro_step = 0
    start_time = time.time()

    while global_step < training_args.total_steps:
        if sampler is not None:
            sampler.set_epoch(global_step)
        for batch in dataloader:
            batch = move_to_device(batch, device)
            autocast_ctx = (
                torch.amp.autocast("cuda", dtype=dtype)
                if training_args.mixed_precision and dtype in (torch.bfloat16, torch.float16)
                else nullcontext()
            )
            with autocast_ctx:
                loss_dict = wrapper(**batch)
                loss = torch.zeros((), device=device)
                if "ce" in loss_dict:
                    loss = loss + loss_dict["ce"] * training_args.ce_weight
                if "diffusion_mse" in loss_dict:
                    loss = loss + loss_dict["diffusion_mse"] * training_args.diffusion_weight
                loss = loss / training_args.gradient_accumulation_steps

            loss.backward()
            micro_step += 1

            if micro_step % training_args.gradient_accumulation_steps == 0:
                if training_args.max_grad_norm and training_args.max_grad_norm > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in wrapper.parameters() if p.requires_grad],
                        training_args.max_grad_norm,
                    )
                else:
                    grad_norm = torch.tensor(0.0, device=device)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % training_args.log_every == 0 or global_step == 1:
                    elapsed = max(time.time() - start_time, 1e-6)
                    avg_loss = reduce_mean(loss_dict["loss"].detach(), is_distributed)
                    lr = optimizer.param_groups[0]["lr"]
                    parts = [
                        f"step={global_step:07d}",
                        f"loss={avg_loss.item():.4f}",
                        f"lr={lr:.3e}",
                        f"steps/s={training_args.log_every / elapsed:.3f}",
                        f"grad_norm={float(grad_norm):.3f}",
                    ]
                    for key, value in loss_dict.items():
                        if key == "loss":
                            continue
                        parts.append(f"{key}={reduce_mean(value.detach(), is_distributed).item():.4f}")
                    LOGGER.info(" | ".join(parts))
                    if wandb is not None:
                        wandb.log({
                            "loss": avg_loss.item(),
                            "lr": lr,
                            "grad_norm": float(grad_norm),
                            **{k: reduce_mean(v.detach(), is_distributed).item() for k, v in loss_dict.items()},
                        }, step=global_step)
                    start_time = time.time()

                if global_step % training_args.save_every == 0:
                    if is_distributed:
                        dist.barrier()
                    save_dir = save_checkpoint(
                        training_args.output_dir,
                        global_step,
                        unwrap_model(wrapper).pipeline,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        training_args=training_args,
                        model_args=model_args,
                        data_args=data_args,
                        rank=rank,
                        save_model_only=training_args.save_model_only,
                    )
                    if rank == 0:
                        LOGGER.info("Saved checkpoint to %s", save_dir)
                    if is_distributed:
                        dist.barrier()

                if global_step >= training_args.total_steps:
                    break

    if is_distributed:
        dist.barrier()
    save_dir = save_checkpoint(
        training_args.output_dir,
        global_step,
        unwrap_model(wrapper).pipeline,
        optimizer=optimizer,
        scheduler=scheduler,
        training_args=training_args,
        model_args=model_args,
        data_args=data_args,
        rank=rank,
        save_model_only=training_args.save_model_only,
    )
    if rank == 0:
        LOGGER.info("Final checkpoint saved to %s", save_dir)
        if wandb is not None:
            wandb.finish()
    cleanup_distributed(is_distributed)


if __name__ == "__main__":
    main()
