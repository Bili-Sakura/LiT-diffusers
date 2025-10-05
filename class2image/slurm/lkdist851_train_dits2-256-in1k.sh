set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
STUDENT=DiT-S/2
TEACHER=DiT-S/2
INITIALIZATION='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d5_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0800000.pt'
TEACHER_PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d5_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0800000.pt'
RESULTS='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/lkdist851_train_dits2-256-in1k'

srun -p llmeval \
    -x SH-IDC1-10-140-1-26 \
    --job-name=lkdist851_train_dits2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_distillation_linear35_initialize.py \
    --model $STUDENT --data-path $root_imagenet_train \
    --initialize $INITIALIZATION --model_key 'model' \
    --teacher-model $TEACHER --teacher-initialize $TEACHER_PRETRAINED --kd-weight 0.1 \
    --results-dir $RESULTS