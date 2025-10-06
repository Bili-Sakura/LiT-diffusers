import os
import sys
from pathlib import Path
current_file_path = Path(__file__).resolve()
sys.path.insert(0, str(current_file_path.parent.parent))
import warnings
warnings.filterwarnings("ignore")  # ignore warning
import re
import argparse
from datetime import datetime
from typing import List, Union
from tqdm import tqdm
import torch
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL
from transformers import T5EncoderModel, T5Tokenizer

from diffusion.model.utils import prepare_prompt_ar, resize_and_crop_tensor
from diffusion import IDDPM, DPMS, SASolverSampler
from tools.download import find_model
from diffusion.model.nets import PixArtMS_XL_2, PixArt_XL_2, PixArtLinearMS_XL_2, PixArtLinearMS_XL_2_deploy
from diffusion.data.datasets import get_chunks
import diffusion.data.datasets.utils as ds_utils

import argparse
import json
import os

# import torch
import numpy as np
from PIL import Image
from tqdm import tqdm, trange
from einops import rearrange
from torchvision.utils import _log_api_usage_once, make_grid
from torchvision.transforms import ToTensor
from pytorch_lightning import seed_everything
from diffusers import DiffusionPipeline, StableDiffusionPipeline


torch.set_grad_enabled(False)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_size', default=512, type=int)
    parser.add_argument('--version', default='sigma', type=str)
    parser.add_argument(
        "--pipeline_load_from", default='/home/xieenze/chenjunsong/code/diffusion/Pixart/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers',
        type=str, help="Download for loading text_encoder, "
                       "tokenizer and vae from https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers"
    )
    # parser.add_argument('--txt_file', default='asset/samples.txt', type=str)
    parser.add_argument('--model_path', default='saves/epoch_1_step_45400.pth', type=str)
    parser.add_argument('--sdvae', action='store_true', help='sd vae')
    parser.add_argument('--bs', default=2, type=int)
    parser.add_argument('--cfg_scale', default=4.5, type=float)
    parser.add_argument('--sampling_algo', default='dpm-solver', type=str, choices=['iddpm', 'dpm-solver', 'sa-solver'])
    # parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--dataset', default='custom', type=str)
    parser.add_argument('--step', default=-1, type=int)
    parser.add_argument('--save_name', default='test_sample', type=str)
    parser.add_argument('--linear', action="store_true")
    parser.add_argument('--work_dir', default='output/linear', type=str)

    parser.add_argument(
        "metadata_file",
        type=str,
        help="JSONL file containing lines of metadata for each prompt"
    )
    # parser.add_argument(
    #     "--model",
    #     type=str,
    #     default="runwayml/stable-diffusion-v1-5",
    #     help="Huggingface model name"
    # )
    parser.add_argument(
        "--outdir",
        type=str,
        nargs="?",
        help="dir to write results to",
        default="outputs"
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=4,
        help="number of samples",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="number of ddim sampling steps",
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        nargs="?",
        const="ugly, tiling, poorly drawn hands, poorly drawn feet, poorly drawn face, out of frame, extra limbs, disfigured, deformed, body out of frame, bad anatomy, watermark, signature, cut off, low contrast, underexposed, overexposed, bad art, beginner, amateur, distorted face",
        default=None,
        help="negative prompt for guidance"
    )
    parser.add_argument(
        "--H",
        type=int,
        default=None,
        help="image height, in pixel space",
    )
    parser.add_argument(
        "--W",
        type=int,
        default=None,
        help="image width, in pixel space",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=9.0,
        help="unconditional guidance scale: eps = eps(x, empty) + scale * (eps(x, cond) - eps(x, empty))",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="the seed (for reproducible sampling)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="how many samples can be produced simultaneously",
    )
    parser.add_argument(
        "--skip_grid",
        action="store_true",
        help="skip saving grid",
    )

    return parser.parse_args()


@torch.no_grad()
def ndarr_image(tensor: Union[torch.Tensor, List[torch.Tensor]], **kwargs,) -> None:
    if not torch.jit.is_scripting() and not torch.jit.is_tracing():
        _log_api_usage_once(save_image)
    grid = make_grid(tensor, **kwargs)
    # Add 0.5 after unnormalizing to [0, 255] to round to the nearest integer
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    return ndarr


def set_env(seed=0):
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)
    for _ in range(30):
        torch.randn(1, 4, args.image_size, args.image_size)

def normalize_sample(sample, value_range=(-1, 1)):
    min_val, max_val = value_range
    return (sample - min_val) / (max_val - min_val)


@torch.inference_mode()
def generate_image(args, sample_steps):

    # diffusers_generate.py
    # Load prompt
    with open(args.metadata_file) as fp:
        metadatas = [json.loads(line) for line in fp]

    # Load model
    # if args.model == "stabilityai/stable-diffusion-xl-base-1.0":
    #     model = DiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
    #     model.enable_xformers_memory_efficient_attention()
    # else:
    #     model = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.float16)
    # device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # model = model.to(device)
    # model.enable_attention_slicing()

    for index, metadata in enumerate(metadatas):
        seed_everything(args.seed)

        outpath = os.path.join(args.outdir, f"{index:0>5}")
        os.makedirs(outpath, exist_ok=True)

        prompt = metadata['prompt']
        n_rows = batch_size = args.batch_size
        print(f"Prompt ({index: >3}/{len(metadatas)}): '{prompt}'")



        # --------------------   --------------------
        print(prompt)
        prompt_clean, prompt_show, hw, ar, custom_hw = prepare_prompt_ar(prompt, base_ratios, device=device)      # ar for aspect ratio
        prompt_clean = prompt_clean.strip()
        if isinstance(prompt_clean, str):
            prompts = [prompt_clean]

        caption_token = tokenizer(prompts, max_length=max_sequence_length, padding="max_length", truncation=True, return_tensors="pt").to(device)
        caption_embs = text_encoder(caption_token.input_ids, attention_mask=caption_token.attention_mask)[0]
        emb_masks = caption_token.attention_mask

        caption_embs = caption_embs[:, None]
        null_y = null_caption_embs.repeat(len(prompts), 1, 1)[:, None]

        latent_size_h, latent_size_w = latent_size, latent_size
        # --------------------   --------------------


        sample_path = os.path.join(outpath, "samples")
        os.makedirs(sample_path, exist_ok=True)
        with open(os.path.join(outpath, "metadata.jsonl"), "w") as fp:
            json.dump(metadata, fp)

        sample_count = 0

        # hw = torch.tensor([[args.image_size, args.image_size]], dtype=torch.float, device=device)
        # ar = torch.tensor([[1.]], device=device)
        # prompt.append(prepare_prompt_ar(prompt, base_ratios, device=device, show=False)[0].strip())
        # latent_size_h, latent_size_w = latent_size, latent_size

        with torch.no_grad():
            all_samples = list()
            for n in trange((args.n_samples + batch_size - 1) // batch_size, desc="Sampling"):
                # Generate images
                # samples = model(
                #     prompt,
                #     height=args.H,
                #     width=args.W,
                #     num_inference_steps=args.steps,
                #     guidance_scale=args.scale,
                #     num_images_per_prompt=min(batch_size, args.n_samples - sample_count),
                #     negative_prompt=args.negative_prompt or None
                # ).images

                # latent_size_h, latent_size_w = latent_size, latent_size
                # caption_token = tokenizer(prompt, max_length=max_sequence_length, padding="max_length", truncation=True,
                #                         return_tensors="pt").to(device)
                # caption_embs = text_encoder(caption_token.input_ids, attention_mask=caption_token.attention_mask)[0]
                # # caption_embs = torch.randn(1, 300, 4096).to(0).to(torch.float16)
                # emb_masks = caption_token.attention_mask

                # caption_embs = caption_embs[:, None]
                # null_y = null_caption_embs.repeat(len(prompt), 1, 1)[:, None]
                # print(f'finish embedding')


                if args.sampling_algo == 'iddpm':
                    # Create sampling noise:
                    n = len(prompts)
                    z = torch.randn(n, 4, latent_size_h, latent_size_w, device=device).repeat(2, 1, 1, 1)
                    model_kwargs = dict(y=torch.cat([caption_embs, null_y]),
                                        cfg_scale=args.cfg_scale, data_info={'img_hw': hw, 'aspect_ratio': ar}, mask=emb_masks)
                    diffusion = IDDPM(str(sample_steps))
                    # Sample images:
                    samples = diffusion.p_sample_loop(
                        model.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=model_kwargs, progress=True,
                        device=device
                    )
                    samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
                elif args.sampling_algo == 'dpm-solver':
                    # Create sampling noise:
                    n = len(prompts)
                    z = torch.randn(n, 4, latent_size_h, latent_size_w, device=device)
                    model_kwargs = dict(data_info={'img_hw': hw, 'aspect_ratio': ar}, mask=emb_masks)
                    dpm_solver = DPMS(model.forward_with_dpmsolver,
                                    condition=caption_embs,
                                    uncondition=null_y,
                                    cfg_scale=args.cfg_scale,
                                    model_kwargs=model_kwargs)
                    samples = dpm_solver.sample(
                        z,
                        steps=sample_steps,
                        order=2,
                        skip_type="time_uniform",
                        method="multistep",
                    )
                elif args.sampling_algo == 'sa-solver':
                    # Create sampling noise:
                    n = len(prompts)
                    model_kwargs = dict(data_info={'img_hw': hw, 'aspect_ratio': ar}, mask=emb_masks)
                    sa_solver = SASolverSampler(model.forward_with_dpmsolver, device=device)
                    samples = sa_solver.sample(
                        S=25,
                        batch_size=n,
                        shape=(4, latent_size_h, latent_size_w),
                        eta=1,
                        conditioning=caption_embs,
                        unconditional_conditioning=null_y,
                        unconditional_guidance_scale=args.cfg_scale,
                        model_kwargs=model_kwargs,
                    )[0]

                samples = samples.to(weight_dtype)
                samples = vae.decode(samples / vae.config.scaling_factor).sample

                for i, sample in enumerate(samples):
                    save_path = os.path.join(sample_path, f"{sample_count:05}.png")
                    print("Saving path: ", save_path)
                    save_image(sample, save_path, nrow=1, normalize=True, value_range=(-1, 1))
                    sample_count += 1

                # for sample in samples:
                #     sample.save(os.path.join(sample_path, f"{sample_count:05}.png"))
                #     sample_count += 1
                
                # all_samples.append(torch.stack([ToTensor()(sample) for sample in samples], 0))

                if not args.skip_grid: 
                    normalized_samples = [normalize_sample(sample) for sample in samples]  
                    stacked_samples = torch.stack(normalized_samples, dim=0)  
                    all_samples.append(stacked_samples)  

            if not args.skip_grid:
                # additionally, save as grid
                grid = torch.stack(all_samples, 0)
                grid = rearrange(grid, 'n b c h w -> (n b) c h w')
                grid = make_grid(grid, nrow=n_rows)

                # to image
                grid = 255. * rearrange(grid, 'c h w -> h w c').cpu().numpy()
                grid = Image.fromarray(grid.astype(np.uint8))
                grid.save(os.path.join(outpath, f'grid.png'))
                del grid
        del all_samples

    print("Done.")

        


if __name__ == '__main__':
    args = get_args()
    # Setup PyTorch:
    seed = args.seed
    set_env(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert args.sampling_algo in ['iddpm', 'dpm-solver', 'sa-solver']
    torch.set_grad_enabled(False)

    # only support fixed latent size currently
    latent_size = args.image_size // 8
    max_sequence_length = {"alpha": 120, "sigma": 300}[args.version]
    pe_interpolation = args.image_size / 512
    micro_condition = True if args.version == 'alpha' and args.image_size == 1024 else False
    sample_steps_dict = {'iddpm': 100, 'dpm-solver': 20, 'sa-solver': 25}
    sample_steps = args.step if args.step != -1 else sample_steps_dict[args.sampling_algo]
    weight_dtype = torch.float16
    print(f"Inference with {weight_dtype}")

    # model setting
    micro_condition = True if args.version == 'alpha' and args.image_size == 1024 else False
    if args.image_size in [512, 1024, 2048] or args.version == 'sigma':
        if args.linear:
            model = PixArtLinearMS_XL_2_deploy(
                input_size=latent_size,
                pe_interpolation=pe_interpolation,
                micro_condition=micro_condition,
                model_max_length=max_sequence_length,
            ).to(device)
        else:
            model = PixArtMS_XL_2(
                input_size=latent_size,
                pe_interpolation=pe_interpolation,
                micro_condition=micro_condition,
                model_max_length=max_sequence_length,
            ).to(device)
    else:
        model = PixArt_XL_2(
            input_size=latent_size,
            pe_interpolation=pe_interpolation,
            model_max_length=max_sequence_length,
        ).to(device)

    print("Generating sample from ckpt: %s" % args.model_path)
    state_dict = find_model(args.model_path)
    if 'pos_embed' in state_dict['state_dict']:
        del state_dict['state_dict']['pos_embed']
    missing, unexpected = model.load_state_dict(state_dict['state_dict'], strict=False)
    print('Missing keys: ', missing)
    print('Unexpected keys', unexpected)
    model.eval()
    model.to(weight_dtype)
    base_ratios = getattr(ds_utils, f'ASPECT_RATIO_{args.image_size}', ds_utils.ASPECT_RATIO_1024)

    if args.sdvae:
        # pixart-alpha vae link: https://huggingface.co/PixArt-alpha/PixArt-alpha/tree/main/sd-vae-ft-ema
        vae = AutoencoderKL.from_pretrained("output/pretrained_models/sd-vae-ft-ema").to(device).to(weight_dtype)
    else:
        # pixart-Sigma vae link: https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers/tree/main/vae
        vae = AutoencoderKL.from_pretrained(f"{args.pipeline_load_from}/vae").to(device).to(weight_dtype)

    tokenizer = T5Tokenizer.from_pretrained(args.pipeline_load_from, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(args.pipeline_load_from, subfolder="text_encoder").to(device)

    null_caption_token = tokenizer("", max_length=max_sequence_length, padding="max_length", truncation=True, return_tensors="pt").to(device)
    null_caption_embs = text_encoder(null_caption_token.input_ids, attention_mask=null_caption_token.attention_mask)[0]
    work_dir = args.work_dir
    os.makedirs(work_dir, exist_ok=True)

    # data setting
    # with open(args.txt_file, 'r') as f:
    #     items = [item.strip() for item in f.readlines()]

    # img save setting
    try:
        epoch_name = re.search(r'.*epoch_(\d+).*', args.model_path).group(1)
        step_name = re.search(r'.*step_(\d+).*', args.model_path).group(1)
    except:
        epoch_name = 'unknown'
        step_name = 'unknown'
    img_save_dir = os.path.join(work_dir, 'vis')
    os.umask(0o000)  # file permission: 666; dir permission: 777
    os.makedirs(img_save_dir, exist_ok=True)

    save_root = os.path.join(img_save_dir, f"{datetime.now().date()}_{args.dataset}_epoch{epoch_name}_step{step_name}_scale{args.cfg_scale}_step{sample_steps}_size{args.image_size}_bs{args.bs}_samp{args.sampling_algo}_seed{seed}")
    os.makedirs(save_root, exist_ok=True)
    generate_image(args, sample_steps)