# LiT Diffusers Integration

This repository contains a Diffusers-style implementation of **LiT** (Linear Diffusion Transformer). The legacy standalone training, preprocessing, sampling, YAML config, and utility codepaths have been removed so the remaining tree mirrors the package boundaries used by `huggingface/diffusers`.

## Package layout

- `src/diffusers/models/transformers/transformer_lit_c2i.py`:
  `LiTC2ITransformer2DModel`, a class-conditional linear DiT backbone.
- `src/diffusers/models/transformers/transformer_lit_t2i.py`:
  `LiTT2ITransformer2DModel`, a text-to-image linear PixArt-style backbone.
- `src/diffusers/pipelines/lit/pipeline_lit_c2i.py`:
  `LiTC2IPipeline` for class-conditional image generation.
- `src/diffusers/pipelines/lit/pipeline_lit_t2i.py`:
  `LiTT2IPipeline` for text-to-image generation with T5 conditioning.
- `scripts/convert_lit_c2i_to_diffusers.py` and `scripts/convert_lit_t2i_to_diffusers.py`:
  convert original LiT checkpoints into Diffusers pipeline directories.
- `scripts/sample_lit_c2i.py` and `scripts/sample_lit_t2i.py`:
  sample from converted pipelines.

## Install

```bash
pip install -e ".[dev]"
```

## Convert a checkpoint

Class-conditional:

```bash
python scripts/convert_lit_c2i_to_diffusers.py \
  --checkpoint checkpoints/lit_xl_256.pt \
  --output lit-xl-256-diffusers \
  --model-size lit-xl-2
```

Text-to-image:

```bash
python scripts/convert_lit_t2i_to_diffusers.py \
  --checkpoint checkpoints/lit_t2i_xl.pth \
  --output lit-t2i-xl-diffusers \
  --model-size lit-xl-2
```

## Sample

Class-conditional:

```bash
python scripts/sample_lit_c2i.py \
  --model lit-xl-256-diffusers \
  --class-label 207 \
  --height 256 \
  --width 256 \
  --num-inference-steps 50 \
  --guidance-scale 4.0
```

Text-to-image:

```bash
python scripts/sample_lit_t2i.py \
  --model lit-t2i-xl-diffusers \
  --prompt "A small cactus with a happy face in the Sahara desert." \
  --height 512 \
  --width 512 \
  --num-inference-steps 20 \
  --guidance-scale 4.5
```

## Upstreaming to Diffusers

Copy the files under `src/diffusers` into the matching locations in the `huggingface/diffusers` repository and add the classes to Diffusers' lazy import tables. The module names and save/load artifacts are aligned with Diffusers package conventions.

## Citation

```bibtex
@article{wang2025lit,
  title={LiT: Delving into a Simplified Linear Diffusion Transformer for Image Generation},
  author={Wang, Jiahao and Kang, Ning and Yao, Lewei and Chen, Mengzhao and Wu, Chengyue and Zhang, Songyang and Xue, Shuchen and Liu, Yong and Wu, Taiqiang and Liu, Xihui and others},
  journal={arXiv preprint arXiv:2501.12976},
  year={2025}
}
```

## License

This project is licensed under the Apache-2.0 license.
