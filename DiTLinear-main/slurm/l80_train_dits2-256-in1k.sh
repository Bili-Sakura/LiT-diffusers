set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
MODEL=DiT-S/2
INITIALIZATION='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d5_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0600000.pt'
RESULTS='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l80_train_dits2-256-in1k'

srun -p llmeval \
    -x SH-IDC1-10-140-0-131 \
    --job-name=l80_train_dits2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_linear35_initialize2.py \
    --model $MODEL --data-path $root_imagenet_train \
    --initialize $INITIALIZATION --model_key 'model' --load_mode 1 \
    --results-dir $RESULTS