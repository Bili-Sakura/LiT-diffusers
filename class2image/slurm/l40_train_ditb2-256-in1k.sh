set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
MODEL=DiT-B/2
RESULTS='/mnt/petrelfs/wangjiahao/DiTLinear/results/l40_train_ditb2-256-in1k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-54 \
    --job-name=l40_train_ditb2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_linear21.py \
    --model $MODEL --data-path $root_imagenet_train --bias_init 1.5 \
    --results-dir $RESULTS