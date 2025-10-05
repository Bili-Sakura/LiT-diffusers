set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/lkdist858_train_dits2-256-in1k/002-DiT-S-2/checkpoints/0050000.pt'
MODEL=DiT-S/2
SAMPLE='/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist858_shorter_eval_dits2-256-in1k-50k'

srun -p llmeval \
    --job-name=lkdist858_shorter_eval_dits2-256-in1k-50k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/lkdist858_train_dits2-256-in1k/002-DiT-S-2/checkpoints/0100000.pt'
MODEL=DiT-S/2
SAMPLE='/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist858_shorter_eval_dits2-256-in1k-100k'

srun -p llmeval \
    --job-name=lkdist858_shorter_eval_dits2-256-in1k-100k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/lkdist858_train_dits2-256-in1k/002-DiT-S-2/checkpoints/0200000.pt'
MODEL=DiT-S/2
SAMPLE='/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist858_shorter_eval_dits2-256-in1k-200k'

srun -p llmeval \
    --job-name=lkdist858_shorter_eval_dits2-256-in1k-200k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/lkdist858_train_dits2-256-in1k/002-DiT-S-2/checkpoints/0300000.pt'
MODEL=DiT-S/2
SAMPLE='/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist858_shorter_eval_dits2-256-in1k-300k'

srun -p llmeval \
    --job-name=lkdist858_shorter_eval_dits2-256-in1k-300k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE
