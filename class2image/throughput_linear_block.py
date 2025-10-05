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

from model_latency.dit_4 import DiT_models as DiT_models_post
from model_latency.dit_3 import DiT_models as DiT_models_pre
from model_latency.models_linear201 import DiT_models as DiT_models201
from model_latency.models_linear101 import DiT_models as DiT_models101
from model_latency.models_linear202 import DiT_models as DiT_models202
from model_latency.models_linear102 import DiT_models as DiT_models102
from model_latency.models_linear203 import DiT_models as DiT_models203
from model_latency.models_linear103 import DiT_models as DiT_models103
from model_latency.models_linear204 import DiT_models as DiT_models204
from model_latency.models_linear104 import DiT_models as DiT_models104
from model_latency.models_linear205 import DiT_models as DiT_models205
from model_latency.models_linear105 import DiT_models as DiT_models105
from model_latency.models_linear206 import DiT_models as DiT_models206
from model_latency.models_linear106 import DiT_models as DiT_models106
from model_latency.models_linear207 import DiT_models as DiT_models207
from model_latency.models_linear107 import DiT_models as DiT_models107
from model_latency.models_linear208 import DiT_models as DiT_models208
from model_latency.models_linear108 import DiT_models as DiT_models108
from model_latency.models_linear209 import DiT_models as DiT_models209
from model_latency.models_linear109 import DiT_models as DiT_models109
from model_latency.models_linear210 import DiT_models as DiT_models210
from model_latency.models_linear110 import DiT_models as DiT_models110
from model_latency.models_linear211 import DiT_models as DiT_models211
from model_latency.models_linear111 import DiT_models as DiT_models111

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

    model_post = DiT_models_post[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_pre = DiT_models_pre[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_201 = DiT_models201[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_101 = DiT_models101[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_202 = DiT_models202[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_102 = DiT_models102[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_203 = DiT_models203[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_103 = DiT_models103[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_204 = DiT_models204[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_104 = DiT_models104[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_205 = DiT_models205[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_105 = DiT_models105[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_206 = DiT_models206[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_106 = DiT_models106[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_207 = DiT_models207[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_107 = DiT_models107[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_208 = DiT_models208[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_108 = DiT_models108[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_209 = DiT_models209[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_109 = DiT_models109[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_210 = DiT_models210[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_110 = DiT_models110[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_211 = DiT_models211[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)
    model_111 = DiT_models111[args.model](input_size=latent_size, num_classes=args.num_classes).to(device)   


    model_post.eval()  # important!
    model_pre.eval()  # important!
    model_201.eval()  # important!
    model_101.eval()  # important!
    model_202.eval()  # important!
    model_102.eval()  # important!
    model_203.eval()  # important!
    model_103.eval()  # important!
    model_204.eval()  # important!
    model_104.eval()  # important!
    model_205.eval()  # important!
    model_105.eval()  # important!
    model_206.eval()  # important!
    model_106.eval()  # important!
    model_207.eval()  # important!
    model_107.eval()  # important!
    model_208.eval()  # important!
    model_108.eval()  # important!
    model_209.eval()  # important!
    model_109.eval()  # important!
    model_210.eval()  # important!
    model_110.eval()  # important! 
    model_211.eval()  # important!
    model_111.eval()  # important! 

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

    # model_post sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_post.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_post.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_post.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_pre.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_pre.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_pre.parameters())

    logger.info(f"DiT all linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"DiT all linear block Parameters: {(pa_post - pa_pre)}")

    # model_201 model_101 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_201.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_201.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_201.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_101.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_101.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_101.parameters())

    logger.info(f"Model 201 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 101 linear block Parameters: {(pa_post - pa_pre)}")

    # model_202 model_102 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_202.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_202.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_202.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_102.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_102.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_102.parameters())

    logger.info(f"Model 202 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 102 linear block Parameters: {(pa_post - pa_pre)}")

    # model_203 model_103 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_203.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_203.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_203.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_103.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_103.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_103.parameters())

    logger.info(f"Model 203 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 103 linear block Parameters: {(pa_post - pa_pre)}")

    # model_204 model_104 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_204.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_204.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_204.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_104.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_104.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_104.parameters())

    logger.info(f"Model 204 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 104 linear block Parameters: {(pa_post - pa_pre)}")

    # model_205 model_105 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_205.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_205.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_205.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_105.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_105.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_105.parameters())

    logger.info(f"Model 205 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 105 linear block Parameters: {(pa_post - pa_pre)}")

    # model_206 model_106 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_206.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_206.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_206.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_106.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_106.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_106.parameters())

    logger.info(f"Model 206 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 106 linear block Parameters: {(pa_post - pa_pre)}")

    # model_207 model_107 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_207.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_207.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_207.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_107.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_107.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_107.parameters())

    logger.info(f"Model 207 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 107 linear block Parameters: {(pa_post - pa_pre)}")

    # model_208 model_108 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_208.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_208.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_208.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_108.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_108.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_108.parameters())

    logger.info(f"Model 208 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 108 linear block Parameters: {(pa_post - pa_pre)}")

    # model_209 model_109 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_209.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_209.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_209.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_109.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_109.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_109.parameters())

    logger.info(f"Model 209 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 109 linear block Parameters: {(pa_post - pa_pre)}")

    # model_210 model_110 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_210.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_210.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_210.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_110.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_110.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_110.parameters())

    logger.info(f"Model 210 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 110 linear block Parameters: {(pa_post - pa_pre)}")

    # model_211 model_111 sample image:
    for i in range(10):
        samples = diffusion.p_sample_loop(model_211.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_211.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_post = 1000 * (tic2 - tic1) / 30
    # pa_post = sum(p.numel() for p in model_211.parameters())
    for i in range(10):
        samples = diffusion.p_sample_loop(model_111.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    logger.info(f"latency averaged with 30 times (ms)")
    tic1 = time.time()
    for i in range(30):
        samples = diffusion.p_sample_loop(model_111.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True, device=device)
    torch.cuda.synchronize()
    tic2 = time.time()
    ti_pre = 1000 * (tic2 - tic1) / 30
    # pa_pre = sum(p.numel() for p in model_111.parameters())

    logger.info(f"Model 211 linear block: sample an image latency {(ti_post - ti_pre)}")
    # logger.info(f"Model 111 linear block Parameters: {(pa_post - pa_pre)}")

    logger.info(f"Latency testing done")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=list(DiT_models201.keys()), default="DiT-XL/2")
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
