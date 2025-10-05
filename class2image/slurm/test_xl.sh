set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
MODEL=DiT-XL/2
RESULTS='/mnt/petrelfs/wangjiahao/DiTLinear/results/test'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-54 \
    --job-name=test \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_linear15.py \
    --model $MODEL --data-path $root_imagenet_train \
    --results-dir $RESULTS