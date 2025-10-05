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
from models_linear.models_linear28 import DiT_models as DiT_models2
from models_linear.models_linear29 import DiT_models as DiT_models3
from models_linear.models_linear30 import DiT_models as DiT_models4
from models_linear.models_linear31 import DiT_models as DiT_models5
from models_linear.models_linear32 import DiT_models as DiT_models6
from models_linear.models_linear33 import DiT_models as DiT_models7
from models_linear.models_linear34 import DiT_models as DiT_models8
from models_linear.models_linear35 import DiT_models as DiT_models9
from models_linear.models_linear36 import DiT_models as DiT_models10
from models_linear.models_linear37 import DiT_models as DiT_models11


import argparse


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/3_log_linear.txt")]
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

    model_0 = DiT_models0[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_1 = DiT_models1[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_2 = DiT_models2[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_3 = DiT_models3[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_4 = DiT_models4[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_5 = DiT_models5[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_6 = DiT_models6[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_7 = DiT_models7[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_8 = DiT_models8[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_9 = DiT_models9[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_10 = DiT_models10[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_11 = DiT_models11[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)


    model_0.eval()  # important!
    model_1.eval()  # important!
    model_2.eval()  # important!
    model_3.eval()  # important!
    model_4.eval()  # important!
    model_5.eval()  # important!
    model_6.eval()  # important!
    model_7.eval()  # important!
    model_8.eval()  # important!
    model_9.eval()  # important!
    model_10.eval()  # important!
    model_11.eval()  # important!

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
#                            Sample images latency                              #
#################################################################################

    # latent_size_tuple = [latent_size, latent_size]
    # latent_input = torch.rand(1, 4, *latent_size_tuple)
    # t = torch.tensor([1] * n)

    logger.info(f"Start testing latency")

    # Model0 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_0.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_0.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"DiT: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"DiT Parameters: {sum(p.numel() for p in model_0.parameters()):,}")
    # flop = FlopCountAnalysis(model_0, latent_input, t, y)
    # logger.info(f"DiT MACs (G): {flop.total()/1e9}")

    # Model11 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_11.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_11.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 37: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 37 Parameters: {sum(p.numel() for p in model_11.parameters()):,}")
    # flop = FlopCountAnalysis(model_11, latent_input, t, y)
    # logger.info(f"LiT MODEL 37 MACs (G): {flop.total()/1e9}")

    # Model10 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_10.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_10.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 36: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 36 Parameters: {sum(p.numel() for p in model_10.parameters()):,}")
    # flop = FlopCountAnalysis(model_10, latent_input, t, y)
    # logger.info(f"LiT MODEL 36 MACs (G): {flop.total()/1e9}")

    # Model9 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_9.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_9.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 35: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 35 Parameters: {sum(p.numel() for p in model_9.parameters()):,}")
    # flop = FlopCountAnalysis(model_9, latent_input, t, y)
    # logger.info(f"LiT MODEL 35 MACs (G): {flop.total()/1e9}")

    # Model8 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_8.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_8.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 34: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 34 Parameters: {sum(p.numel() for p in model_8.parameters()):,}")
    # flop = FlopCountAnalysis(model_8, latent_input, t, y)
    # logger.info(f"LiT MODEL 34 MACs (G): {flop.total()/1e9}")

    # Model1 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_1.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_1.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 26: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 26 Parameters: {sum(p.numel() for p in model_1.parameters()):,}")
    # flop = FlopCountAnalysis(model_1, latent_input, t, y)
    # logger.info(f"LiT MODEL 26 MACs (G): {flop.total()/1e9}")

    # Model2 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_2.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_2.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 28: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 28 Parameters: {sum(p.numel() for p in model_2.parameters()):,}")
    # flop = FlopCountAnalysis(model_2, latent_input, t, y)
    # logger.info(f"LiT MODEL 28 MACs (G): {flop.total()/1e9}")

    # Model3 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_3.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_3.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 29: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 29 Parameters: {sum(p.numel() for p in model_3.parameters()):,}")
    # flop = FlopCountAnalysis(model_3, latent_input, t, y)
    # logger.info(f"LiT MODEL 29 MACs (G): {flop.total()/1e9}")

    # Model4 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_4.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_4.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 30: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 30 Parameters: {sum(p.numel() for p in model_4.parameters()):,}")
    # flop = FlopCountAnalysis(model_4, latent_input, t, y)
    # logger.info(f"LiT MODEL 30 MACs (G): {flop.total()/1e9}")

    # Model5 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_5.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_5.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 31: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 31 Parameters: {sum(p.numel() for p in model_5.parameters()):,}")
    # flop = FlopCountAnalysis(model_5, latent_input, t, y)
    # logger.info(f"LiT MODEL 31 MACs (G): {flop.total()/1e9}")

    # Model6 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_6.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_6.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 32: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 32 Parameters: {sum(p.numel() for p in model_6.parameters()):,}")
    # flop = FlopCountAnalysis(model_6, latent_input, t, y)
    # logger.info(f"LiT MODEL 32 MACs (G): {flop.total()/1e9}")

    # Model7 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_7.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_7.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    logger.info(f"LiT MODEL 33: sample 8 images latency {1000 * (tic2 - tic1) / 30}")
    logger.info(f"LiT MODEL 33 Parameters: {sum(p.numel() for p in model_7.parameters()):,}")
    # flop = FlopCountAnalysis(model_7, latent_input, t, y)
    # logger.info(f"LiT MODEL 33 MACs (G): {flop.total()/1e9}")


    logger.info(f"Latency testing done")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(DiT_models1.keys()), default="DiT-XL/2")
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
