# Copyright 2026 The HuggingFace Team. All rights reserved.

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch

from diffusers.utils._hf_diffusers import hf_getattr

VaeImageProcessor = hf_getattr("diffusers.image_processor.VaeImageProcessor")
AutoencoderKL = hf_getattr("diffusers.models.AutoencoderKL")
DiffusionPipeline = hf_getattr("diffusers.pipelines.pipeline_utils.DiffusionPipeline")
ImagePipelineOutput = hf_getattr("diffusers.pipelines.pipeline_utils.ImagePipelineOutput")
DPMSolverMultistepScheduler = hf_getattr("diffusers.schedulers.DPMSolverMultistepScheduler")
randn_tensor = hf_getattr("diffusers.utils.torch_utils.randn_tensor")

from ...models.transformers.transformer_lit_c2i import LiTC2ITransformer2DModel


@dataclass
class LiTC2IPipelineOutput(ImagePipelineOutput):
    pass


class LiTC2IPipeline(DiffusionPipeline):
    r"""
    Pipeline for class-conditional image generation with LiT linear diffusion transformers.
    """

    model_cpu_offload_seq = "transformer->vae"
    _optional_components = []

    def __init__(
        self,
        transformer: LiTC2ITransformer2DModel,
        scheduler: DPMSolverMultistepScheduler,
        vae: AutoencoderKL,
    ):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler, vae=vae)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)

    def prepare_latents(
        self,
        batch_size: int,
        num_channels: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    ) -> torch.Tensor:
        latent_height = height // self.vae_scale_factor
        latent_width = width // self.vae_scale_factor
        shape = (batch_size, num_channels, latent_height, latent_width)
        return randn_tensor(shape, generator=generator, device=device, dtype=dtype)

    @torch.inference_mode()
    def __call__(
        self,
        class_labels: Union[int, List[int], torch.LongTensor],
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        output_type: str = "pil",
        return_dict: bool = True,
    ) -> Union[LiTC2IPipelineOutput, Tuple]:
        height = height or self.transformer.config.sample_size * self.vae_scale_factor
        width = width or self.transformer.config.sample_size * self.vae_scale_factor

        if isinstance(class_labels, int):
            class_labels = [class_labels]
        if not torch.is_tensor(class_labels):
            class_labels = torch.tensor(class_labels, dtype=torch.long)
        class_labels = class_labels.to(device=self._execution_device)

        batch_size = class_labels.shape[0]
        device = self._execution_device
        dtype = next(self.transformer.parameters()).dtype
        do_cfg = guidance_scale > 1.0

        latents = self.prepare_latents(
            batch_size,
            self.transformer.config.in_channels,
            height,
            width,
            dtype,
            device,
            generator,
        )
        self.scheduler.set_timesteps(num_inference_steps, device=device)

        null_labels = torch.full_like(class_labels, self.transformer.config.num_classes)

        for timestep in self.progress_bar(self.scheduler.timesteps):
            latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, timestep)
            current_timestep = timestep.expand(latent_model_input.shape[0])

            if do_cfg:
                labels = torch.cat([class_labels, null_labels], dim=0)
            else:
                labels = class_labels

            noise_pred = self.transformer(
                latent_model_input,
                current_timestep,
                labels,
                return_dict=False,
            )[0]

            if self.transformer.config.learn_sigma:
                noise_pred, _ = torch.chunk(noise_pred, 2, dim=1)

            if do_cfg:
                noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

            latents = self.scheduler.step(noise_pred, timestep, latents, return_dict=False)[0]

        if output_type != "latent":
            latents = latents / self.vae.config.scaling_factor
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)
        else:
            image = latents

        self.maybe_free_model_hooks()
        if not return_dict:
            return (image,)
        return LiTC2IPipelineOutput(images=image)
