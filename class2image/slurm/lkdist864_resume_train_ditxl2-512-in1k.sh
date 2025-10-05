set -x

root_imagenet_train='/mnt/petrelfs/wangjiahao/datasets/classificaton/imagenet/train'
STUDENT=DiT-XL/2
TEACHER=DiT-XL/2
INITIALIZATION='/mnt/petrelfs/wangjiahao/DiTLinear/teacher/DiT-XL-2-512x512.pt'
RESUME='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist864_train_ditxl2-512-in1k/002-DiT-XL-2/checkpoints'
TEACHER_PRETRAINED='/mnt/petrelfs/wangjiahao/DiTLinear/teacher/DiT-XL-2-512x512.pt'
RESULTS='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/lkdist864_resume_train_ditxl2-512-in1k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-26 \
    --job-name=lkdist864_train_ditxl2-512-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 train_distillation_mean_var_linear35_initialize_resume.py \
    --model $STUDENT --data-path $root_imagenet_train \
    --initialize $INITIALIZATION --resume-dir $RESUME --model_key 'model' --image-size 512 --global-batch-size 128 \
    --teacher-model $TEACHER --teacher-initialize $TEACHER_PRETRAINED --kd-weight-mean 1.0 --kd-weight-var 0.05 \
    --results-dir $RESULTS