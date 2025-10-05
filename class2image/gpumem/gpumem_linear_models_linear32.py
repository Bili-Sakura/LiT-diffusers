# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Sample new images from a pre-trained DiT.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torchvision.utils import save_image
import sys
sys.path.append('/mnt/petrelfs/wangjiahao/DiTLinear')
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from download import find_model
import torch.distributed as dist
import time
import logging
import os
from fvcore.nn import FlopCountAnalysis, flop_count_table

from models_linear.models_linear32 import DiT_models as DiT_models_GPUMEM
# from models_linear.models_linear26 import DiT_models as DiT_models1
# from models_linear.models_linear28 import DiT_models as DiT_models2
# from models_linear.models_linear29 import DiT_models as DiT_models3
# from models_linear.models_linear30 import DiT_models as DiT_models4
# from models_linear.models_linear31 import DiT_models as DiT_models5
# from models_linear.models_linear32 import DiT_models as DiT_models6
# from models_linear.models_linear33 import DiT_models as DiT_models7
# from models_linear.models_linear34 import DiT_models as DiT_models8
# from models_linear.models_linear35 import DiT_models as DiT_models9
# from models_linear.models_linear36 import DiT_models as DiT_models10
# from models_linear.models_linear37 import DiT_models as DiT_models11


import argparse


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/gpumem.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger


def main(args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Logger:
    latency_dir = f"latency_results"  # Stores saved model checkpoints
    os.makedirs(latency_dir, exist_ok=True)
    logger = create_logger(latency_dir)
    logger.info(f"Latency directory created at {latency_dir}")

    # Create model:
    latent_size = args.image_size // 8
    logger.info(f"Create model")

    models_gpumem = DiT_models_GPUMEM[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    models_gpumem.eval()  # important!


    diffusion = create_diffusion(str(args.num_sampling_steps))
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    # Labels to condition the model with (feel free to change):
    class_labels = [207, 360, 387, 974, 88, 979, 417, 279]

    # Create sampling noise:
    n = len(class_labels)
    z = torch.randn(n, 4, latent_size, latent_size, device=device)
    y = torch.tensor(class_labels, device=device)

    # Setup classifier-free guidance:
    z = torch.cat([z, z], 0)
    y_null = torch.tensor([1000] * n, device=device)
    y = torch.cat([y, y_null], 0)
    model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)


#################################################################################
#                            Sample images gpu memory                           #
#################################################################################

    logger.info(f"Start testing gpu memory")
    logger.info(f"model {args.model}, image size {args.image_size}")

    # Model_GPUMemory sample image:
    for i in range(1000):
        samples = diffusion.p_sample_loop(models_gpumem.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(DiT_models_GPUMEM.keys()), default="DiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a DiT checkpoint (default: auto-download a pre-trained DiT-XL/2 model).")
    args = parser.parse_args()
    main(args)
