import os
from typing import Optional

import torch


def save_checkpoint(
    output_dir,
    step,
    pipeline,
    optimizer=None,
    scheduler=None,
    training_args=None,
    model_args=None,
    data_args=None,
    rank=0,
    save_model_only=False,
):
    if rank != 0:
        return None

    save_dir = os.path.join(output_dir, f"step-{step:07d}")
    os.makedirs(save_dir, exist_ok=True)

    try:
        pipeline.save_pretrained(os.path.join(save_dir, "pipeline"))
    except Exception as exc:
        torch.save(
            {
                "vlm": pipeline.vlm.state_dict(),
                "generation_decoder": pipeline.generation_decoder.state_dict(),
            },
            os.path.join(save_dir, "model.pt"),
        )
        with open(os.path.join(save_dir, "save_pretrained_error.txt"), "w", encoding="utf-8") as f:
            f.write(str(exc))

    state = {"step": step}
    if training_args is not None:
        state["training_args"] = vars(training_args)
    if model_args is not None:
        state["model_args"] = vars(model_args)
    if data_args is not None:
        state["data_args"] = vars(data_args)
    if not save_model_only:
        if optimizer is not None:
            state["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            state["scheduler"] = scheduler.state_dict()
    torch.save(state, os.path.join(save_dir, "trainer_state.pt"))
    return save_dir


def load_train_state(resume_from: Optional[str], optimizer=None, scheduler=None, map_location="cpu"):
    if not resume_from:
        return 0
    state_path = os.path.join(resume_from, "trainer_state.pt")
    if not os.path.exists(state_path):
        return 0
    state = torch.load(state_path, map_location=map_location)
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
    return int(state.get("step", 0))
