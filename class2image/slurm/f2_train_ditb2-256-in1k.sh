set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
MODEL=DiT-B/2
RESULTS='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/f2_train_dits2-256-in1k'

srun -p gvembodied \
    --job-name=f2_train_dits2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_fourier1.py \
    --model $MODEL --data-path $root_imagenet_train \
    --results-dir $RESULTS