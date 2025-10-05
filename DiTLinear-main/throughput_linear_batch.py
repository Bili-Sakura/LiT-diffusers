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
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from download import find_model
import torch.distributed as dist
import time
import logging
import os
from fvcore.nn import FlopCountAnalysis, flop_count_table

from model_latency.models import DiT_models as DiT_models0
from models_linear.models_linear26 import DiT_models as DiT_models1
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
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/latency_linear_resolution.txt")]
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
    assert args.image_size in [256, 512, 1024, 1280, 1536, 1792, 2048, 3072, 4096, 6144, 8192, 12288, 16384]
    latent_size = args.image_size // 8
    logger.info(f"Create model")

    model_0 = DiT_models0[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_1 = DiT_models1[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_2 = DiT_models2[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_3 = DiT_models3[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_4 = DiT_models4[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_5 = DiT_models5[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_6 = DiT_models6[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_7 = DiT_models7[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_8 = DiT_models8[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_9 = DiT_models9[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_10 = DiT_models10[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    # model_11 = DiT_models11[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)


    model_0.eval()  # important!
    model_1.eval()  # important!
    # model_2.eval()  # important!
    # model_3.eval()  # important!
    # model_4.eval()  # important!
    # model_5.eval()  # important!
    # model_6.eval()  # important!
    # model_7.eval()  # important!
    # model_8.eval()  # important!
    # model_9.eval()  # important!
    # model_10.eval()  # important!
    # model_11.eval()  # important!

    diffusion = create_diffusion(str(args.num_sampling_steps))
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    # Labels to condition the model with (feel free to change):
    class_labels = [207, 360, 387, 974, 88, 979, 417, 279]

    # Create sampling noise:
    n = args.single_gpu_batch_size
    print(f"Single GPU Batch Size: {n}")
    # Do not use classifier-free guidance:
    z = torch.randn(n, 4, latent_size, latent_size, device=device)
    y = torch.randint(0, args.num_classes, (n,), device=device)
    model_kwargs = dict(y=y)
    

#################################################################################
#                            Sample images latency                              #
#################################################################################

    logger.info(f"Start testing latency")
    for i in range(3):
        samples = diffusion.p_sample_loop(
            model_0.forward, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=False, device=device
        )
    logger.info(f"latency averaged with 3 times (ms)")
    torch.cuda.synchronize()
    tic1 = time.time()
    # Sample images:
    for i in range(3):
        samples = diffusion.p_sample_loop(
            model_0.forward, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=False, device=device
        )
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"DiT, batch size {args.single_gpu_batch_size}, image size {args.image_size}, sample an image latency {1000 * (tic2 - tic1) / 3 / n }")
    logger.info(f"DiT Parameters: {sum(p.numel() for p in model_0.parameters())}")

    for i in range(3):
        samples = diffusion.p_sample_loop(
            model_1.forward, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=False, device=device
        )
    logger.info(f"latency averaged with 3 times (ms)")
    torch.cuda.synchronize()
    tic1 = time.time()
    # Sample images:
    for i in range(3):
        samples = diffusion.p_sample_loop(
            model_1.forward, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=False, device=device
        )
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"Linear DiT, batch size {args.single_gpu_batch_size}, image size {args.image_size}, sample an image latency {1000 * (tic2 - tic1) / 3 / n }")
    logger.info(f"Linear DiT Parameters: {sum(p.numel() for p in model_1.parameters())}")

    logger.info(f"Latency testing done")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(DiT_models1.keys()), default="DiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--single-gpu-batch-size", type=int, default=256)
    parser.add_argument("--image-size", type=int, choices=[256, 512, 1024, 1280, 1536, 1792, 2048, 3072, 4096, 6144, 8192, 12288, 16384], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a DiT checkpoint (default: auto-download a pre-trained DiT-XL/2 model).")
    args = parser.parse_args()
    main(args)
