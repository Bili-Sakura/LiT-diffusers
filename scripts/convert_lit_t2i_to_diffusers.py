#!/usr/bin/env python3
# Copyright 2026 The HuggingFace Team. All rights reserved.

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import torch

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

try:
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file
except Exception:  # pragma: no cover
    safe_load_file = None
    safe_save_file = None

from diffusers.models.transformers import LiTT2ITransformer2DModel


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "lit-xl-2": {
        "sample_size": 64,
        "patch_size": 2,
        "hidden_size": 1152,
        "depth": 28,
        "num_heads": 2,
    },
}


def _load_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    if checkpoint_path.endswith(".safetensors"):
        if safe_load_file is None:
            raise ImportError("Install safetensors to convert .safetensors checkpoints.")
        state_dict = safe_load_file(checkpoint_path, device="cpu")
    else:
        payload = torch.load(checkpoint_path, map_location="cpu")
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    converted: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        for prefix in ("model.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        new_key = key.replace("y_embedder.y_proj.fc1", "y_embedder.y_proj.0")
        new_key = new_key.replace("y_embedder.y_proj.fc2", "y_embedder.y_proj.2")
        converted[new_key] = value
    return converted


def _save_config(output_dir: Path, config: Dict[str, Any]):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _save_weights(output_dir: Path, state_dict: Dict[str, torch.Tensor], safe_serialization: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        if safe_save_file is None:
            raise ImportError("Install safetensors or pass --no-safe-serialization.")
        safe_save_file(state_dict, str(output_dir / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    else:
        torch.save(state_dict, output_dir / "diffusion_pytorch_model.bin")


def _write_model_index(output_dir: Path, text_encoder: str, vae: str):
    model_index = {
        "_class_name": "LiTT2IPipeline",
        "_diffusers_version": "0.30.1",
        "scheduler": ["diffusers", "DPMSolverMultistepScheduler"],
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "T5Tokenizer"],
        "transformer": ["diffusers", "LiTT2ITransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    with open(output_dir / "model_index.json", "w", encoding="utf-8") as handle:
        json.dump(model_index, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if not (output_dir / "text_encoder").exists():
        with open(output_dir / "text_encoder_pretrained_model_name_or_path.txt", "w", encoding="utf-8") as handle:
            handle.write(text_encoder + os.linesep)
    if not (output_dir / "vae").exists():
        with open(output_dir / "vae_pretrained_model_name_or_path.txt", "w", encoding="utf-8") as handle:
            handle.write(vae + os.linesep)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert original LiT T2I checkpoints to a Diffusers pipeline directory.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-size", choices=sorted(MODEL_PRESETS), default="lit-xl-2")
    parser.add_argument("--text-encoder", default="PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers")
    parser.add_argument("--vae", default="PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers")
    parser.add_argument("--copy-text-encoder", default=None)
    parser.add_argument("--copy-vae", default=None)
    parser.add_argument("--caption-channels", type=int, default=4096)
    parser.add_argument("--model-max-length", type=int, default=120)
    parser.add_argument("--micro-condition", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--pred-sigma", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--safe-serialization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-load", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    transformer_dir = output_dir / "transformer"
    scheduler_dir = output_dir / "scheduler"

    state_dict = _load_state_dict(args.checkpoint)
    config = {
        "caption_channels": args.caption_channels,
        "model_max_length": args.model_max_length,
        "micro_condition": args.micro_condition,
        "pred_sigma": args.pred_sigma,
        **MODEL_PRESETS[args.model_size],
    }

    if args.check_load:
        model = LiTT2ITransformer2DModel(**config)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print("Missing keys:", missing)
            print("Unexpected keys:", unexpected)
            raise SystemExit(1)

    _save_config(transformer_dir, {"_class_name": "LiTT2ITransformer2DModel", **config})
    _save_weights(transformer_dir, state_dict, args.safe_serialization)
    _save_config(
        scheduler_dir,
        {
            "_class_name": "DPMSolverMultistepScheduler",
            "algorithm_type": "dpmsolver++",
            "beta_schedule": "linear",
            "beta_start": 0.0001,
            "beta_end": 0.02,
            "num_train_timesteps": 1000,
            "prediction_type": "epsilon",
            "solver_order": 2,
            "use_karras_sigmas": False,
        },
    )

    if args.copy_text_encoder is not None:
        target = output_dir / "text_encoder"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(args.copy_text_encoder, target)
    if args.copy_vae is not None:
        target = output_dir / "vae"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(args.copy_vae, target)

    _write_model_index(output_dir, args.text_encoder, args.vae)
    print(f"Saved Diffusers-style LiT T2I pipeline to {output_dir}")


if __name__ == "__main__":
    main()
