set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
STUDENT=DiT-B/2
TEACHER=DiT-XL/2
INITIALIZATION='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d6_train_ditb2-256-in1k/000-DiT-B-2/checkpoints/0600000.pt'
TEACHER_PRETRAINED='/mnt/petrelfs/wangjiahao/DiTLinear/teacher/DiT-XL-2-256x256.pt'
RESULTS='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist859_train_ditb2-256-in1k'

srun -p llmeval \
    -x SH-IDC1-10-140-1-26 \
    --job-name=lkdist859_train_ditb2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_distillation_mean_var_linear35_initialize.py \
    --model $STUDENT --data-path $root_imagenet_train \
    --initialize $INITIALIZATION --model_key 'model' \
    --teacher-model $TEACHER --teacher-initialize $TEACHER_PRETRAINED --kd-weight-mean 0.5 --kd-weight-var 0.05 \
    --results-dir $RESULTS