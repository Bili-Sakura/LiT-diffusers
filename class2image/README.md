# LiT: Delving into a Simple Linear Diffusion Transformer for Image Generation<br><sub>For Class-conditional Image Generation</sub>

This page provides a simple PyTorch implementation of our LiT for class-conditional image generation on the ImageNet benchmark (512x512 and 256x256).




# Setup

You can download our repo:

```bash
git clone https://github.com/techmonsterwang/LiT.git
cd LiT
```



# 🔧 Dependencies and Installation

- We provide an example conda environment setting:

```bash
conda create -n litc2i python=3.9
conda activate litc2i

pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu117
pip install timm==0.6.13
pip install diffusers
pip install accelerate
pip install tensorflow-gpu==2.7.0
pip install scipy
pip install requests
pip install tqdm
pip install protobuf==3.20.0
pip install numpy==1.23.1
```



# 🔥 How to Train

## 1. LiT (C2I Mode) Training

First, you should download the pretrained [`DiT`](https://github.com/facebookresearch/DiT) weights.

[`DiT (256×256)`](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt)

[`DiT (512×512)`](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-512x512.pt)

And, you can put them into `'/path/to/teacher/DiT-XL-2-256x256.pt'` and `'/path/to/teacher/DiT-XL-2-512x512.pt'`, respectively. 



We provide the [`training scripts`](slurm) for LiT-XL/2 (256x256 and 512x512).

**LiT-XL/2 (256x256) Training scripts:**

```bash
root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
STUDENT=DiT-XL/2
TEACHER=DiT-XL/2
INITIALIZATION='/path/to/teacher/DiT-XL-2-256x256.pt'
TEACHER_PRETRAINED='/path/to/teacher/DiT-XL-2-256x256.pt'
RESULTS='/path/to/results/train_litxl2-256-in1k'

torchrun --nnodes=1 --nproc_per_node=8 train_distillation_mean_var_linear35_initialize.py \
--model $STUDENT --data-path $root_imagenet_train \
--initialize $INITIALIZATION --model_key 'model' \
--teacher-model $TEACHER --teacher-initialize $TEACHER_PRETRAINED --kd-weight-mean 0.5 --kd-weight-var 0.05 \
--results-dir $RESULTS
```



**LiT-XL/2 (512x512) Training scripts:**

```bash
root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
STUDENT=DiT-XL/2
TEACHER=DiT-XL/2
INITIALIZATION='/path/to/teacher/DiT-XL-2-512x512.pt'
TEACHER_PRETRAINED='/path/to/teacher/DiT-XL-2-512x512.pt'
RESULTS='/path/to/results/train_litxl2-512-in1k'

torchrun --nnodes=1 --nproc_per_node=8 train_distillation_mean_var_linear35_initialize.py \
    --model $STUDENT --data-path $root_imagenet_train \
    --initialize $INITIALIZATION --model_key 'model' --image-size 512 --global-batch-size 128 \
    --teacher-model $TEACHER --teacher-initialize $TEACHER_PRETRAINED --kd-weight-mean 1.0 --kd-weight-var 0.05 \
    --results-dir $RESULTS
```







# 💻 How to Test

## 1. Pretrained LiT-XL/2 for Class-conditional Image Generation

First, you can conveniently download our pre-trained LiT models from the link above:

| LiT Model                                                    | Attention | Image Resolution | FID-50K | Inception Score | Precision | Recall |
| ------------------------------------------------------------ | --------- | ---------------- | ------- | --------------- | --------- | ------ |
| [XL/2](https://huggingface.co/techmonsterwang/LiT/resolve/main/lit-xl-256-1400k-c2i.pt?download=true) | Linear    | 256x256          | 2.32    | 265.20          | 0.824     | 0.574  |
| [XL/2](https://huggingface.co/techmonsterwang/LiT/resolve/main/lit-xl-512-700k-c2i.pt?download=true) | Linear    | 512x512          | 3.69    | 207.97          | 0.85      | 0.53   |



## 2. Sampling

Then, you should use our pretrained weights to sample images to finish the evaluation. 

**LiT-XL/2 (256x256) Sampling scripts:**

```bash
PRETRAINED='/path/to/pretrained_litxl2-256-in1k.pt'
MODEL=DiT-XL/2
SAMPLE='/path/to/samples/eval_litxl2-256-in1k-1_4m-cfg150'

torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.50 --ckpt $PRETRAINED --sample-dir $SAMPLE
```



**LiT-XL/2 (512x512) Sampling scripts:**

```bash
PRETRAINED='/path/to/pretrained_litxl2-512-in1k.pt'
MODEL=DiT-XL/2
SAMPLE='/path/to/samples/eval_litxl2-512-in1k-700k-cfg150'

torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.50 --image-size 512 --per-proc-batch-size 16 --ckpt $PRETRAINED --sample-dir $SAMPLE
```





## 3. Evaluation

Then, you can follow the [ADM's TensorFlow evaluation suite](https://github.com/openai/guided-diffusion/tree/main/evaluations) (a common practice taken by [`DiT`](https://github.com/facebookresearch/DiT) ) to compute FID, Inception Score and other metrics.






## BibTeX

```bibtex
@article{wang2025lit,
  title={LiT: Delving into a Simplified Linear Diffusion Transformer for Image Generation},
  author={Wang, Jiahao and Kang, Ning and Yao, Lewei and Chen, Mengzhao and Wu, Chengyue and Zhang, Songyang and Xue, Shuchen and Liu, Yong and Wu, Taiqiang and Liu, Xihui and others},
  journal={arXiv preprint arXiv:2501.12976},
  year={2025}
}
```

