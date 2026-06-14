from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn


def move_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, list):
        return [move_to_device(v, device) for v in batch]
    if isinstance(batch, tuple):
        return tuple(move_to_device(v, device) for v in batch)
    return batch


def get_torch_dtype(name: str):
    name = name.lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


class InternVLUDocTrainingWrapper(nn.Module):
    """Small training wrapper around the inference InternVL-U pipeline."""

    def __init__(self, pipeline, diffusion_target: str = "velocity", flow_shift: float = 3.0):
        super().__init__()
        # DiffusionPipeline is not an nn.Module, so register the trainable
        # submodules explicitly while still keeping the pipeline object for
        # processor/helper methods.
        object.__setattr__(self, "pipeline", pipeline)
        self.vlm = pipeline.vlm
        self.generation_decoder = pipeline.generation_decoder
        self.vae = pipeline.vae
        self.diffusion_target = diffusion_target
        self.flow_shift = flow_shift

    def forward(
        self,
        understanding: Optional[Dict[str, torch.Tensor]] = None,
        editing: Optional[Dict[str, torch.Tensor]] = None,
    ):
        loss_dict = {}
        total_loss = None

        if understanding is not None:
            ce_loss = self.understanding_loss(understanding)
            loss_dict["ce"] = ce_loss
            total_loss = ce_loss if total_loss is None else total_loss + ce_loss

        if editing is not None:
            diffusion_loss = self.editing_loss(editing)
            loss_dict["diffusion_mse"] = diffusion_loss
            total_loss = diffusion_loss if total_loss is None else total_loss + diffusion_loss

        if total_loss is None:
            raise ValueError("Batch did not contain understanding or editing data")
        loss_dict["loss"] = total_loss
        return loss_dict

    def understanding_loss(self, batch: Dict[str, torch.Tensor]):
        pixel_values = batch.get("pixel_values")
        image_flags = batch.get("image_flags")
        if pixel_values is None:
            raise ValueError("Understanding samples without images are not supported by this trainer yet")

        outputs = self.vlm(
            pixel_values=pixel_values,
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            image_flags=image_flags,
            labels=batch["labels"],
            return_dict=True,
        )
        return outputs.loss

    def _target_pixels_to_latents(self, target_pixels: torch.Tensor) -> torch.Tensor:
        return self.pipeline.image_pipeline.pixels_to_latents(target_pixels.float())

    def _vlm_hidden_states(self, input_ids, attention_mask, pixel_values=None):
        input_embeds = self.vlm.language_model.get_input_embeddings()(input_ids)
        input_embeds = self.vlm.replace_img_special_tokens(input_embeds, input_ids)
        batch_size, seq_len, hidden_size = input_embeds.shape

        if pixel_values is not None:
            vit_embeds = self.vlm.extract_feature(pixel_values)
            flat_embeds = input_embeds.reshape(batch_size * seq_len, hidden_size)
            flat_ids = input_ids.reshape(batch_size * seq_len)
            selected = flat_ids == self.vlm.img_context_token_id
            if selected.sum() == 0:
                raise ValueError("No IMG_CONTEXT tokens found for editing sample")
            flat_embeds[selected] = vit_embeds.reshape(-1, hidden_size).to(flat_embeds.device)
            input_embeds = flat_embeds.reshape(batch_size, seq_len, hidden_size)

        return self.vlm.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=None,
            past_key_values=None,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
            padding_type="pad",
        )

    def _sample_flow_timesteps(self, batch_size: int, device, dtype):
        u = torch.rand(batch_size, device=device, dtype=torch.float32)
        if self.flow_shift and self.flow_shift > 0:
            shift = float(self.flow_shift)
            u = (shift * u) / (1.0 + (shift - 1.0) * u)
        timesteps = (u * 1000.0).to(dtype=dtype)
        sigma = u.view(batch_size, 1, 1, 1).to(dtype=dtype)
        return timesteps, sigma

    def _vlm_hidden_states(self, input_ids, attention_mask, pixel_values=None):
        input_embeds = self.vlm.language_model.get_input_embeddings()(input_ids)
        input_embeds = self.vlm.replace_img_special_tokens(input_embeds, input_ids)
        bsz, seq_len, hidden = input_embeds.shape

        if pixel_values is not None:
            vit_embeds = self.vlm.extract_feature(pixel_values)
            flat_embeds = input_embeds.reshape(bsz * seq_len, hidden)
            flat_ids = input_ids.reshape(bsz * seq_len)
            selected = flat_ids == self.vlm.img_context_token_id
            if selected.sum() == 0:
                raise ValueError("No IMG_CONTEXT tokens found for image-conditioned VLM hidden states")
            flat_embeds[selected] = vit_embeds.reshape(-1, hidden).to(flat_embeds.device)
            input_embeds = flat_embeds.reshape(bsz, seq_len, hidden)

        return self.vlm.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=None,
            past_key_values=None,
            use_cache=False,
            output_attentions=None,
            output_hidden_states=True,
            return_dict=True,
            padding_type="pad",
        )

    def editing_loss(self, batch: Dict[str, torch.Tensor]):
        target_latents = self._target_pixels_to_latents(batch.pop("target_pixel_values_gen"))
        batch.pop("target_image_grid_thw", None)

        noise = torch.randn_like(target_latents)
        bsz = target_latents.shape[0]
        timesteps, sigma = self._sample_flow_timesteps(
            bsz,
            target_latents.device,
            target_latents.dtype,
        )

        noisy_latents = (1.0 - sigma) * target_latents + sigma * noise
        if self.diffusion_target == "velocity":
            target = noise - target_latents
        elif self.diffusion_target == "noise":
            target = noise
        else:
            raise ValueError(f"Unsupported diffusion_target={self.diffusion_target!r}")

        num_generated = int(batch["generation_flags"].sum().item())
        if num_generated != noisy_latents.shape[0]:
            if num_generated % noisy_latents.shape[0] != 0:
                raise ValueError(
                    f"Cannot align {noisy_latents.shape[0]} target latents with "
                    f"{num_generated} generated image conditions"
                )
            repeat_factor = num_generated // noisy_latents.shape[0]
            noisy_latents = noisy_latents.repeat_interleave(repeat_factor, dim=0)
            target = target.repeat_interleave(repeat_factor, dim=0)
            timesteps = timesteps.repeat_interleave(repeat_factor, dim=0)

        vlm_outputs = self._vlm_hidden_states(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch.get("pixel_values"),
        )
        diffusion_inputs = self.pipeline._prepare_diffusion_inputs(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch.get("pixel_values"),
            pixel_values_gen=batch.get("pixel_values_gen"),
            image_grid_thw_gen=batch.get("image_grid_thw_gen"),
            generation_flags=batch["generation_flags"],
            vlm_hidden_states=vlm_outputs.hidden_states,
        )

        conditional_input = None
        conditional_image = diffusion_inputs.pop("conditional_image", None)
        if conditional_image is not None:
            split_sizes = None
            if isinstance(conditional_image, list):
                split_sizes = [len(c) for c in conditional_image]
                if sum(split_sizes) > 0:
                    conditional_image = torch.cat(conditional_image)
                else:
                    conditional_image = None
            if conditional_image is not None and conditional_image.shape[0] > 0:
                cond_latents = self.pipeline.image_pipeline.pixels_to_latents(conditional_image.float())
                if split_sizes is not None:
                    conditional_input = list(torch.split(cond_latents, split_sizes))
                else:
                    conditional_input = cond_latents

        encoder_hidden_states, attention_masks, encoder_image_token_mask = (
            self.generation_decoder.prepare_forward_input(
                diffusion_inputs["encoder_hidden_states"],
                encoder_image_token_mask=diffusion_inputs["encoder_image_token_mask"],
            )
        )

        pred = self.generation_decoder.decoder(
            noisy_latents.to(dtype=self.generation_decoder.dtype),
            encoder_hidden_states=encoder_hidden_states.to(dtype=self.generation_decoder.dtype),
            encoder_attention_mask=attention_masks,
            encoder_image_token_mask=encoder_image_token_mask,
            image_fhw_cond=diffusion_inputs.get("image_fhw_cond"),
            timestep=timesteps.to(dtype=self.generation_decoder.dtype),
            return_dict=False,
            conditional_input=conditional_input,
            image_grid_thw_gen=diffusion_inputs.get("image_grid_thw_gen"),
            image_grid_thw_gen_cond=diffusion_inputs.get("image_grid_thw_gen_cond"),
        )[0]
        if pred.shape[1] == target.shape[1] * 2:
            pred = pred.chunk(2, dim=1)[0]
        return F.mse_loss(pred.float(), target.float(), reduction="mean")

