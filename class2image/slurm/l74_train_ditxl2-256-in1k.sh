set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
MODEL=DiT-XL/2
RESULTS='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l74_train_ditxl2-256-in1k'

srun -p Gveval-S1 \
    -x SH-IDC1-10-140-1-26 \
    --job-name=l74_train_ditxl2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_linear36.py \
    --model $MODEL --data-path $root_imagenet_train \
    --results-dir $RESULTS