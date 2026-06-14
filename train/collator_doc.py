from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers.image_utils import concatenate_list

from internvlu.processing_internvlu import (
    InternVLGenProcessorKwargs,
    make_flat_list_of_images,
    pad_images,
)
from .dataset_doc import DocumentSample


class DocumentCollator:
    """Build InternVL-U training batches from document samples."""

    def __init__(
        self,
        processor,
        max_length: int = 4096,
        edit_height: Optional[int] = None,
        edit_width: Optional[int] = None,
    ):
        self.processor = processor
        self.max_length = max_length
        self.edit_height = edit_height
        self.edit_width = edit_width

    def __call__(self, samples: List[DocumentSample]) -> Dict[str, Dict[str, torch.Tensor]]:
        und_samples = [sample for sample in samples if sample.task == "understanding"]
        edit_samples = [sample for sample in samples if sample.task == "editing"]

        batch = {}
        if und_samples:
            batch["understanding"] = self._collate_understanding(und_samples)
        if edit_samples:
            batch["editing"] = self._collate_editing(edit_samples)
        return batch

    def _tokenizer_kwargs(self, padding_side: str = "right"):
        tokenizer_kwargs = {
            "padding": True,
            "truncation": True,
            "max_length": self.max_length,
            "return_tensors": "pt",
        }
        self.processor.tokenizer.padding_side = padding_side
        return tokenizer_kwargs

    def _prepare_text_with_images(
        self,
        texts: List[str],
        images: List[Optional[object]],
        generation_mode: str,
        height: Optional[int] = None,
        width: Optional[int] = None,
        include_generation_image: bool = False,
    ) -> Tuple[List[str], Dict[str, torch.Tensor], List[int], List[torch.Tensor]]:
        output_kwargs = self.processor._merge_kwargs(
            InternVLGenProcessorKwargs,
            tokenizer_init_kwargs=self.processor.tokenizer.init_kwargs,
        )

        image_data_list = []
        processed_texts = []
        generation_flags = []
        gen_grid_items: List[torch.Tensor] = []

        for text, img in zip(texts, images):
            if img is None:
                processed_texts.append(text)
            else:
                flat_images = make_flat_list_of_images([img])
                image_inputs = self.processor.image_processor(
                    images=flat_images,
                    **output_kwargs["images_kwargs"],
                )
                image_num_patches = image_inputs.pop("num_patches")
                image_pixel_values = image_inputs.pop("pixel_values")
                image_num_patches_indices = np.cumsum(image_num_patches)

                text_list, image_video_patches, _ = self.processor._insert_media_placeholders(
                    [text],
                    image_pixel_values,
                    image_num_patches,
                    image_num_patches_indices,
                )
                processed_texts.extend(text_list)
                image_data = {"pixel_values": concatenate_list(image_video_patches)}

                if include_generation_image:
                    image_gen_inputs = self.processor.image_gen_processor(
                        images=flat_images,
                        return_tensors="pt",
                    )
                    image_gen_pixel_values = image_gen_inputs.pop("pixel_values")
                    image_grid_thw = image_gen_inputs.pop("image_grid_thw")
                    if not self.processor.fix_resolution:
                        image_gen_pixel_values = image_gen_pixel_values.reshape(
                            image_grid_thw.prod(),
                            -1,
                            self.processor.image_gen_processor.patch_size,
                            self.processor.image_gen_processor.patch_size,
                        )
                    image_data["pixel_values_gen"] = image_gen_pixel_values
                    image_data["image_grid_thw"] = image_grid_thw
                    gen_grid_items.append(image_grid_thw)

                image_data_list.append(image_data)
                generation_flags.extend([0] * image_data["pixel_values"].shape[0])

            if generation_mode != "text":
                patch = self.processor.image_gen_processor.patch_size
                assert height is not None and width is not None
                gen_grid_items.append(
                    torch.tensor([[1, height // patch, width // patch]], dtype=torch.long)
                )
                generation_flags.extend([1])

        batch_data: Dict[str, torch.Tensor] = {}
        if image_data_list:
            batch_data["pixel_values"] = concatenate_list(
                [item["pixel_values"] for item in image_data_list]
            ).to(torch.bfloat16)

        if include_generation_image and image_data_list:
            image_grid_thw = concatenate_list([item["image_grid_thw"] for item in image_data_list])
            pixel_values_gen = concatenate_list([item["pixel_values_gen"] for item in image_data_list])
            if not self.processor.fix_resolution:
                pixel_values_gen = pad_images(
                    pixel_values_gen,
                    image_grid_thw,
                    merge_size=self.processor.image_gen_processor.merge_size,
                ).to(torch.bfloat16)
            batch_data["pixel_values_gen"] = pixel_values_gen

        if generation_mode != "text":
            batch_data["image_grid_thw_gen"] = concatenate_list(gen_grid_items)
            batch_data["generation_flags"] = torch.tensor(generation_flags, dtype=torch.long)

        return processed_texts, batch_data, generation_flags, gen_grid_items

    def _collate_understanding(self, samples: List[DocumentSample]) -> Dict[str, torch.Tensor]:
        full_texts = []
        prefix_texts = []
        images = []

        for sample in samples:
            n_imgs = len(make_flat_list_of_images([sample.image])) if sample.image is not None else 0
            prompt = sample.prompt
            if n_imgs > 0 and "<image>" not in prompt:
                prompt = "<image>\n" * n_imgs + prompt
            messages = self.processor._build_messages(prompt, no_image=(n_imgs == 0))

            prefix = self.processor.apply_chat_template_with_conv(
                messages,
                conv_template_name=self.processor.template_name,
                add_generation_prompt=True,
            ).replace("<image>", "<IMG_CONTEXT>")
            full = prefix + str(sample.answer) + self.processor.tokenizer.eos_token
            full_texts.append(full)
            prefix_texts.append(prefix)
            images.append(sample.image)

        processed_texts, batch_data, _, _ = self._prepare_text_with_images(
            full_texts,
            images,
            generation_mode="text",
        )
        processed_prefixes, _, _, _ = self._prepare_text_with_images(
            prefix_texts,
            images,
            generation_mode="text",
        )

        tokenized = self.processor.tokenizer(processed_texts, **self._tokenizer_kwargs("right"))
        prefix_tokenized = self.processor.tokenizer(
            processed_prefixes,
            padding=False,
            truncation=True,
            max_length=self.max_length,
            return_attention_mask=False,
        )

        labels = tokenized["input_ids"].clone()
        labels[tokenized["attention_mask"] == 0] = -100
        for row, prefix_ids in enumerate(prefix_tokenized["input_ids"]):
            labels[row, : len(prefix_ids)] = -100
            if not (labels[row] != -100).any():
                raise ValueError(
                    "No answer tokens left after truncation. Increase --max_length "
                    "or shorten the prompt/answer."
                )

        batch_data.update(tokenized)
        batch_data["labels"] = labels
        if "pixel_values" in batch_data:
            batch_data["image_flags"] = torch.ones(
                batch_data["pixel_values"].shape[0], 1, dtype=torch.long
            )
        return batch_data

    def _collate_editing(self, samples: List[DocumentSample]) -> Dict[str, torch.Tensor]:
        prompts = []
        images = []
        targets = []
        heights = []
        widths = []

        for sample in samples:
            if sample.image is None:
                raise ValueError("Editing samples require an input image")
            if sample.target_image is None:
                raise ValueError("Editing samples require a target_image")

            target_w, target_h = sample.target_image.size
            height = self.edit_height or target_h
            width = self.edit_width or target_w
            stride = (
                self.processor.image_gen_processor.merge_size
                * self.processor.image_gen_processor.patch_size
            )
            height = height // stride * stride
            width = width // stride * stride
            if height <= 0 or width <= 0:
                raise ValueError(f"Invalid edit size after stride alignment: {height}x{width}")

            prompts.append(sample.prompt)
            images.append(sample.image)
            targets.append(sample.target_image.resize((width, height)))
            heights.append(height)
            widths.append(width)

        if len(set(heights)) != 1 or len(set(widths)) != 1:
            raise ValueError(
                "Mixed edit target sizes in one batch are not supported yet. "
                "Set --edit_height and --edit_width, or use batch_size=1."
            )

        batch_data = dict(self.processor(
            prompt=prompts,
            image=images,
            generation_mode="image",
            padding=True,
            return_tensors="pt",
            height=heights[0],
            width=widths[0],
        ))

        target_inputs = self.processor.image_gen_processor(images=targets, return_tensors="pt")
        target_pixels = target_inputs.pop("pixel_values")
        target_grid = target_inputs.pop("image_grid_thw")
        if not self.processor.fix_resolution:
            target_pixels = target_pixels.reshape(
                target_grid.prod(),
                -1,
                self.processor.image_gen_processor.patch_size,
                self.processor.image_gen_processor.patch_size,
            )
            target_pixels = pad_images(
                target_pixels,
                target_grid,
                merge_size=self.processor.image_gen_processor.merge_size,
            ).to(torch.bfloat16)
        else:
            target_pixels = target_pixels.to(torch.bfloat16)

        batch_data["target_pixel_values_gen"] = target_pixels
        batch_data["target_image_grid_thw"] = target_grid
        return batch_data
