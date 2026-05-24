LiT Diffusers integration
===========================

This repository mirrors the structure expected for upstream Diffusers integration. The core implementation lives under `src/diffusers`:

- `models/transformers/transformer_lit_c2i.py` provides `LiTC2ITransformer2DModel` as a `ModelMixin`/`ConfigMixin` class-conditional transformer with linear self-attention.
- `models/transformers/transformer_lit_t2i.py` provides `LiTT2ITransformer2DModel` as a text-to-image transformer with linear self-attention and cross-attention.
- `pipelines/lit/pipeline_lit_c2i.py` provides `LiTC2IPipeline` for class-conditional image generation.
- `pipelines/lit/pipeline_lit_t2i.py` provides `LiTT2IPipeline` for text-to-image generation.
- `scripts/convert_lit_c2i_to_diffusers.py` and `scripts/convert_lit_t2i_to_diffusers.py` convert original LiT checkpoints into Diffusers pipeline directories.

Convert a checkpoint
--------------------

```bash
python scripts/convert_lit_c2i_to_diffusers.py \
  --checkpoint checkpoints/lit_xl_256.pt \
  --output lit-xl-256-diffusers \
  --model-size lit-xl-2
```

The output directory contains:

```text
model_index.json
scheduler/scheduler_config.json
transformer/config.json
transformer/diffusion_pytorch_model.safetensors
vae_pretrained_model_name_or_path.txt
```

Use `--copy-vae /path/to/vae` to vendor a local VAE into `output/vae`.

Sample from a converted checkpoint
----------------------------------

```bash
python scripts/sample_lit_c2i.py \
  --model lit-xl-256-diffusers \
  --class-label 207 \
  --height 256 \
  --width 256 \
  --num-inference-steps 50 \
  --guidance-scale 4.0
```

For direct upstreaming to `huggingface/diffusers`, copy the files under `src/diffusers` into the corresponding Diffusers package locations and add the classes to Diffusers' lazy import tables.
