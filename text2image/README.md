# LiT: Delving into a Simple Linear Diffusion Transformer for Image Generation<br><sub>For Text-to-image Generation</sub>

This page provides a simple PyTorch implementation of our LiT for text-to-image generation.




# Setup

You can download our repo:

```bash
git clone https://github.com/techmonsterwang/LiT.git
cd LiT
```



# 🔧 Dependencies and Installation

- We provide an example conda environment setting:

```bash
conda create -n litt2i python==3.9.0
conda activate litt2i
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.7 -c pytorch -c nvidia

pip install -r requirements.txt
```



# 🔥 How to Train

## 1. LiT (T2I Mode) Training

Our LiT basically follow the training pipeline of the famous and splendid work [PixArt](https://github.com/PixArt-alpha/PixArt-sigma?tab=readme-ov-file#-how-to-train). Thanks to the authors for their remarkable contribution and generous open-source spirit!

### 1.1 Downloading the [PixArt](https://github.com/PixArt-alpha/PixArt-sigma?tab=readme-ov-file#-how-to-train) toy dataset

Download the [PixArt toy dataset](https://huggingface.co/datasets/PixArt-alpha/pixart-sigma-toy-dataset) first.

```bash
git lfs install
git clone https://huggingface.co/datasets/PixArt-alpha/pixart-sigma-toy-dataset
```

The dataset structure for training is:

```
cd ./pixart-sigma-toy-dataset

Dataset Structure
├──InternImgs/  (images are saved here)
│  ├──000000000000.png
│  ├──000000000001.png
│  ├──......
├──InternData/
│  ├──data_info.json    (meta data)
Optional(👇)
│  ├──img_sdxl_vae_features_1024resolution_ms_new    (run tools/extract_caption_feature.py to generate caption T5 features, same name as images except .npz extension)
│  │  ├──000000000000.npy
│  │  ├──000000000001.npy
│  │  ├──......
│  ├──caption_features_new
│  │  ├──000000000000.npz
│  │  ├──000000000001.npz
│  │  ├──......
│  ├──sharegpt4v_caption_features_new    (run tools/extract_caption_feature.py to generate caption T5 features, same name as images except .npz extension)
│  │  ├──000000000000.npz
│  │  ├──000000000001.npz
│  │  ├──......
```

### 1.2 Download pretrained checkpoint

Our LiT shares the pretrained VAE and T5 text encoder with PixArt. You can download them using the script below.

```bash
# SDXL-VAE, T5 checkpoints
git lfs install
git clone https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers

# PixArt-Sigma checkpoints
python tools/download.py # environment eg. HF_ENDPOINT=https://hf-mirror.com can use for HuggingFace mirror
```

### 1.3 Train LiT: An Example

**LiT Training scripts:**

```bash
CONFIGS=configs/lit_config/lit_xl2_img512_internalms_distillation.py
PRETRAINED='output/pretrained_models/PixArt-Sigma-XL-2-512-MS.pth'
WORKDIR='output/lit-xl-2-512'

python -m torch.distributed.launch --nproc_per_node=1 --master_port=16625 \
        train_scripts/train_distillation_mean_var.py \
        $CONFIGS \
        --load-from $PRETRAINED \
        --work-dir $WORKDIR \
        --auto_resume \
        --debug
```





---

# 💻 How to Test (GenEval Benchmark)

## 1. Pretrained LiT-XL/2 for Class-conditional Image Generation

First, you can conveniently download our pre-trained LiT models from the link above:

| LiT Model                                                    | Attention | Image Resolution | GenEval |
| ------------------------------------------------------------ | --------- | ---------------- | ------- |
| [LiT_512.pth](https://huggingface.co/techmonsterwang/LiT/resolve/main/lit_512_finetune_step_106000_t2i.pth?download=true) | Linear    | 512x512          | 0.47    |
| [LiT_1024.pth](https://huggingface.co/techmonsterwang/LiT/resolve/main/lit_1024_finetune_step_155000_t2i.pth?download=true) | Linear    | 1024x1024        | 0.48    |



## 2. GenEval Evaluation

We provide simple evaluation scripts for LiT (512×512 and 1024×1024). 

First, you can turn to the evaluation code:

```
cd evaluation
cd geneval
```



**For LiT-512 model:**

### 2.1 Generate images:

```bash
python generation/generate_lit.py \
"/path/to/LiT/Evaluation/geneval/prompts/evaluation_metadata.jsonl" \
--pipeline_load_from "/path/to/LiT/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers" \
--model_path "/path/to/LiT/output/pretrained_models/LiT_512.pth" \
--image_size 512 --linear \
--outdir "/path/to/LiT/Evaluation/geneval/image_folder/lit_512_images"
```

### 2.2 Evaluate images:

```bash
python evaluation/evaluate_images.py \
    "/path/to/LiT/Evaluation/geneval/image_folder/lit_512_images" \
    --outfile "/path/to/LiT/Evaluation/geneval/results_folder/lit_512/results.jsonl" \
    --model-path "/path/to/LiT/Evaluation/geneval/object_detector_folder"
```

### 2.3 Summary Score:

```bash
python evaluation/summary_scores.py "/share/project/wangjiahao/Evaluation/geneval/results_folder/lit_512/results.jsonl"
```



**For LiT-1024 model:**

### 2.4 Generate images:

```bash
python generation/generate_lit.py \
"/path/to/LiT/Evaluation/geneval/prompts/evaluation_metadata.jsonl" \
--pipeline_load_from "/path/to/LiT/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers" \
--model_path "/path/to/LiT/output/pretrained_models/LiT_1024.pth" \
--image_size 1024 --linear \
--outdir "/path/to/LiT/Evaluation/geneval/image_folder/lit_1024_images"
```

### 2.5 Evaluate images:

```bash
python evaluation/evaluate_images.py \
    "/path/to/LiT/Evaluation/geneval/image_folder/lit_1024_images" \
    --outfile "/path/to/LiT/Evaluation/geneval/results_folder/lit_1024/results.jsonl" \
    --model-path "/path/to/LiT/Evaluation/geneval/object_detector_folder"
```

### 2.6 Summary Score:

```bash
python evaluation/summary_scores.py "/path/to/LiT/Evaluation/geneval/results_folder/lit_1024/results.jsonl"
```




# ⏬ LiT Inference

We recommend the following conda environment setting:

```bash
git clone https://github.com/techmonsterwang/LiT.git
cd LiT

conda create -n lit python=3.10 -y
conda activate lit

cd text2image



pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2

pip install --no-cache-dir --only-binary=:all: \
  "mmcv-full==1.7.2" \
  -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0.0/index.html

pip install -r requirements.txt

pip install xformers==0.0.20


pip install diffusers==0.28.0
pip install huggingface_hub==0.25.2



# 下载：预训练权重
# SDXL-VAE, T5 checkpoints
conda install -c conda-forge git-lfs

git lfs install
git clone https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers

# LiT checkpoints
cd output
cd pretrained_models

wget https://huggingface.co/techmonsterwang/LiT/resolve/main/lit_512_finetune_step_106000_t2i.pth?download=true


mv 'lit_512_finetune_step_106000_t2i.pth?download=true' lit_512.pth

cd ..
cd ..
```

We provide an example bash command for LiT-512 inference:

```bash
python scripts/inference_linear.py --pipeline_load_from '/path/to/LiT/text2image/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers' --linear --model_path output/pretrained_models/lit_512.pth --image_size 512

# You can find the generated images here: /path/to/LiT/text2image/output/linear/...
```




# ⏬ LiT Laptop Deployment

We recommend the following conda environment setting:

```bash
pip install gradio==4.43.0

pip install diffusers==0.28.0
pip install huggingface_hub==0.25.2

pip install -U bitsandbytes
pip install --upgrade accelerate

# 下载 triton： https://github.com/PrashantSaikia/Triton-for-Windows
pip install triton-2.0.0-cp310-cp310-win_amd64.whl
```

We provide an example bash command for deploying LiT-1024 offline on a Windows laptop equipped with a 4090 GPU:

```bash
python scripts/interface_linear_8_bits_text_16_bits_diff_win.py --model_path output/pretrained_models/lit_1024.pth --image_size 1024 --port 10097

# please see the website at: http://10.140.1.150:10057/ (the compute node you use + port)
```

We provide an offline deployment demo:


[![Watch the video](https://img.youtube.com/vi/noOcUF76ExI/0.jpg)](https://www.youtube.com/watch?v=noOcUF76ExI&t=1s)



## BibTeX

```bibtex
@article{wang2025lit,
  title={LiT: Delving into a Simplified Linear Diffusion Transformer for Image Generation},
  author={Wang, Jiahao and Kang, Ning and Yao, Lewei and Chen, Mengzhao and Wu, Chengyue and Zhang, Songyang and Xue, Shuchen and Liu, Yong and Wu, Taiqiang and Liu, Xihui and others},
  journal={arXiv preprint arXiv:2501.12976},
  year={2025}
}
```

