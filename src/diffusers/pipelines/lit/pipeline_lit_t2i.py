# Copyright 2026 The HuggingFace Team. All rights reserved.

from __future__ import annotations

from typing import Callable, List, Optional, Tuple, Union

import torch
from transformers import T5EncoderModel, T5Tokenizer

from diffusers.utils._hf_diffusers import hf_getattr

VaeImageProcessor = hf_getattr("diffusers.image_processor.VaeImageProcessor")
AutoencoderKL = hf_getattr("diffusers.models.AutoencoderKL")
DiffusionPipeline = hf_getattr("diffusers.pipelines.pipeline_utils.DiffusionPipeline")
ImagePipelineOutput = hf_getattr("diffusers.pipelines.pipeline_utils.ImagePipelineOutput")
retrieve_timesteps = hf_getattr("diffusers.pipelines.pixart_alpha.pipeline_pixart_alpha.retrieve_timesteps")
DPMSolverMultistepScheduler = hf_getattr("diffusers.schedulers.DPMSolverMultistepScheduler")
randn_tensor = hf_getattr("diffusers.utils.torch_utils.randn_tensor")

from ...models.transformers.transformer_lit_t2i import LiTT2ITransformer2DModel


ASPECT_RATIO_512_BIN = {
    "0.25": [256.0, 1024.0],
    "0.28": [256.0, 928.0],
    "0.32": [288.0, 896.0],
    "0.33": [288.0, 864.0],
    "0.35": [288.0, 832.0],
    "0.4": [320.0, 800.0],
    "0.42": [320.0, 768.0],
    "0.48": [352.0, 736.0],
    "0.5": [352.0, 704.0],
    "0.52": [352.0, 672.0],
    "0.57": [384.0, 672.0],
    "0.6": [384.0, 640.0],
    "0.68": [416.0, 608.0],
    "0.72": [416.0, 576.0],
    "0.78": [448.0, 576.0],
    "0.82": [448.0, 544.0],
    "0.88": [480.0, 544.0],
    "0.94": [480.0, 512.0],
    "1.0": [512.0, 512.0],
    "1.07": [512.0, 480.0],
    "1.13": [544.0, 480.0],
    "1.21": [544.0, 448.0],
    "1.29": [576.0, 448.0],
    "1.38": [576.0, 416.0],
    "1.46": [608.0, 416.0],
    "1.67": [640.0, 384.0],
    "1.75": [672.0, 384.0],
    "2.0": [704.0, 352.0],
    "2.09": [736.0, 352.0],
    "2.4": [768.0, 320.0],
    "2.5": [800.0, 320.0],
    "3.0": [864.0, 288.0],
    "4.0": [1024.0, 256.0],
}


class LiTT2IPipeline(DiffusionPipeline):
    r"""
    Pipeline for text-to-image generation with LiT linear diffusion transformers.
    """

    model_cpu_offload_seq = "text_encoder->transformer->vae"
    _optional_components = []

    def __init__(
        self,
        tokenizer: T5Tokenizer,
        text_encoder: T5EncoderModel,
        vae: AutoencoderKL,
        transformer: LiTT2ITransformer2DModel,
        scheduler: DPMSolverMultistepScheduler,
    ):
        super().__init__()
        self.register_modules(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            transformer=transformer,
            scheduler=scheduler,
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        do_classifier_free_guidance: bool,
        negative_prompt: str = "",
        num_images_per_prompt: int = 1,
        device: Optional[torch.device] = None,
        max_sequence_length: int = 120,
    ):
        device = device or self._execution_device
        if isinstance(prompt, str):
            prompt = [prompt]

        caption_tokens = self.tokenizer(
            prompt,
            max_length=max_sequence_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        caption_tokens = caption_tokens.to(device)
        prompt_embeds = self.text_encoder(caption_tokens.input_ids, attention_mask=caption_tokens.attention_mask)[0]
        prompt_attention_mask = caption_tokens.attention_mask

        batch_size = len(prompt)
        prompt_embeds = prompt_embeds.repeat_interleave(num_images_per_prompt, dim=0)
        prompt_attention_mask = prompt_attention_mask.repeat_interleave(num_images_per_prompt, dim=0)

        if do_classifier_free_guidance:
            negative_tokens = self.tokenizer(
                [negative_prompt] * batch_size,
                max_length=max_sequence_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(device)
            negative_embeds = self.text_encoder(
                negative_tokens.input_ids, attention_mask=negative_tokens.attention_mask
            )[0]
            negative_embeds = negative_embeds.repeat_interleave(num_images_per_prompt, dim=0)
            negative_attention_mask = negative_tokens.attention_mask.repeat_interleave(num_images_per_prompt, dim=0)
            return prompt_embeds, prompt_attention_mask, negative_embeds, negative_attention_mask

        return prompt_embeds, prompt_attention_mask, None, None

    @staticmethod
    def classify_height_width_bin(height: int, width: int, ratios: dict) -> Tuple[int, int]:
        aspect_ratio = height / width
        closest = min(ratios.keys(), key=lambda key: abs(float(key) - aspect_ratio))
        default_height, default_width = ratios[closest]
        scale = (height * width / (default_height * default_width)) ** 0.5
        return int(default_height * scale), int(default_width * scale)

    @staticmethod
    def resize_and_crop_tensor(image: torch.Tensor, target_width: int, target_height: int) -> torch.Tensor:
        _, _, height, width = image.shape
        scale = max(target_height / height, target_width / width)
        new_height, new_width = int(height * scale), int(width * scale)
        image = torch.nn.functional.interpolate(image, size=(new_height, new_width), mode="bilinear", align_corners=False)
        top = (new_height - target_height) // 2
        left = (new_width - target_width) // 2
        return image[:, :, top : top + target_height, left : left + target_width]

    @torch.inference_mode()
    def __call__(
        self,
        prompt: Union[str, List[str]] = None,
        negative_prompt: str = "",
        num_inference_steps: int = 20,
        timesteps: List[int] = None,
        guidance_scale: float = 4.5,
        num_images_per_prompt: Optional[int] = 1,
        height: Optional[int] = None,
        width: Optional[int] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        prompt_attention_mask: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_attention_mask: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: int = 1,
        use_resolution_binning: bool = True,
        max_sequence_length: int = 120,
    ) -> Union[ImagePipelineOutput, Tuple]:
        height = height or self.transformer.config.sample_size * self.vae_scale_factor
        width = width or self.transformer.config.sample_size * self.vae_scale_factor
        orig_height, orig_width = height, width
        if use_resolution_binning:
            height, width = self.classify_height_width_bin(height, width, ASPECT_RATIO_512_BIN)

        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        do_classifier_free_guidance = guidance_scale > 1.0

        (
            prompt_embeds,
            prompt_attention_mask,
            negative_prompt_embeds,
            negative_prompt_attention_mask,
        ) = self.encode_prompt(
            prompt,
            do_classifier_free_guidance,
            negative_prompt=negative_prompt,
            num_images_per_prompt=num_images_per_prompt,
            device=device,
            max_sequence_length=max_sequence_length,
        ) if prompt_embeds is None else (
            prompt_embeds,
            prompt_attention_mask,
            negative_prompt_embeds,
            negative_prompt_attention_mask,
        )

        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            prompt_attention_mask = torch.cat([negative_prompt_attention_mask, prompt_attention_mask], dim=0)

        timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)
        latent_channels = self.transformer.config.in_channels
        latent_height = height // self.vae_scale_factor
        latent_width = width // self.vae_scale_factor
        if latents is None:
            latents = randn_tensor(
                (batch_size * num_images_per_prompt, latent_channels, latent_height, latent_width),
                generator=generator,
                device=device,
                dtype=prompt_embeds.dtype,
            )

        added_cond_kwargs = {}
        if self.transformer.config.micro_condition:
            resolution = torch.tensor([height, width], dtype=prompt_embeds.dtype, device=device).repeat(
                batch_size * num_images_per_prompt, 1
            )
            aspect_ratio = torch.tensor([float(height / width)], dtype=prompt_embeds.dtype, device=device).repeat(
                batch_size * num_images_per_prompt, 1
            )
            if do_classifier_free_guidance:
                resolution = torch.cat([resolution, resolution], dim=0)
                aspect_ratio = torch.cat([aspect_ratio, aspect_ratio], dim=0)
            added_cond_kwargs = {"resolution": resolution, "aspect_ratio": aspect_ratio}

        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        for index, timestep in enumerate(self.progress_bar(timesteps)):
            latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, timestep)
            current_timestep = timestep.expand(latent_model_input.shape[0])

            noise_pred = self.transformer(
                latent_model_input,
                current_timestep,
                prompt_embeds,
                encoder_attention_mask=prompt_attention_mask,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]

            if do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            if self.transformer.config.pred_sigma:
                noise_pred = noise_pred.chunk(2, dim=1)[0]

            latents = self.scheduler.step(noise_pred, timestep, latents, return_dict=False)[0]

            if index == len(timesteps) - 1 or (
                (index + 1) > num_warmup_steps and (index + 1) % self.scheduler.order == 0
            ):
                if callback is not None and index % callback_steps == 0:
                    callback(index, timestep, latents)

        if output_type != "latent":
            latents = latents / self.vae.config.scaling_factor
            image = self.vae.decode(latents, return_dict=False)[0]
            if use_resolution_binning:
                image = self.resize_and_crop_tensor(image, orig_width, orig_height)
            image = self.image_processor.postprocess(image, output_type=output_type)
        else:
            image = latents

        self.maybe_free_model_hooks()
        if not return_dict:
            return (image,)
        return ImagePipelineOutput(images=image)
