set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/pretrained/DiT-XL-2-256x256.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis.py --model DiT-XL/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR

