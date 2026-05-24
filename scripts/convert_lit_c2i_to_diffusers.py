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

from diffusers.models.transformers import LiTC2ITransformer2DModel
from diffusers.utils._hf_diffusers import hf_getattr

DPMSolverMultistepScheduler = hf_getattr("diffusers.schedulers.DPMSolverMultistepScheduler")


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "lit-xl-2": {
        "sample_size": 32,
        "patch_size": 2,
        "hidden_size": 1152,
        "depth": 28,
        "num_heads": 4,
    },
    "lit-l-2": {
        "sample_size": 32,
        "patch_size": 2,
        "hidden_size": 1024,
        "depth": 24,
        "num_heads": 4,
    },
    "lit-b-2": {
        "sample_size": 32,
        "patch_size": 2,
        "hidden_size": 768,
        "depth": 12,
        "num_heads": 3,
    },
}


def _load_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    if checkpoint_path.endswith(".safetensors"):
        if safe_load_file is None:
            raise ImportError("Install safetensors to convert .safetensors checkpoints.")
        state_dict = safe_load_file(checkpoint_path, device="cpu")
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict):
            for key in ("state_dict", "model", "module", "ema"):
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict = state_dict[key]
                    break
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("model.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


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


def _write_model_index(output_dir: Path, vae: str | None):
    model_index = {
        "_class_name": "LiTC2IPipeline",
        "_diffusers_version": "0.30.1",
        "scheduler": ["diffusers", "DPMSolverMultistepScheduler"],
        "transformer": ["diffusers", "LiTC2ITransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    with open(output_dir / "model_index.json", "w", encoding="utf-8") as handle:
        json.dump(model_index, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if vae and not (output_dir / "vae").exists():
        with open(output_dir / "vae_pretrained_model_name_or_path.txt", "w", encoding="utf-8") as handle:
            handle.write(vae + os.linesep)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert original LiT C2I checkpoints to a Diffusers pipeline directory.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-size", choices=sorted(MODEL_PRESETS), default="lit-xl-2")
    parser.add_argument("--vae", default="stabilityai/sd-vae-ft-ema")
    parser.add_argument("--copy-vae", default=None)
    parser.add_argument("--in-channels", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--class-dropout-prob", type=float, default=0.1)
    parser.add_argument("--learn-sigma", action=argparse.BooleanOptionalAction, default=True)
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
        "in_channels": args.in_channels,
        "num_classes": args.num_classes,
        "class_dropout_prob": args.class_dropout_prob,
        "learn_sigma": args.learn_sigma,
        **MODEL_PRESETS[args.model_size],
    }

    if args.check_load:
        model = LiTC2ITransformer2DModel(**config)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print("Missing keys:", missing)
            print("Unexpected keys:", unexpected)
            raise SystemExit(1)

    _save_config(transformer_dir, {"_class_name": "LiTC2ITransformer2DModel", **config})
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

    if args.copy_vae is not None:
        target_vae_dir = output_dir / "vae"
        if target_vae_dir.exists():
            shutil.rmtree(target_vae_dir)
        shutil.copytree(args.copy_vae, target_vae_dir)
    _write_model_index(output_dir, args.vae)
    print(f"Saved Diffusers-style LiT C2I pipeline to {output_dir}")


if __name__ == "__main__":
    main()
