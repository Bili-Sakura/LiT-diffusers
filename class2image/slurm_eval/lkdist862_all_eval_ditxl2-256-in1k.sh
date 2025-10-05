set -x


PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0050000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-050k'

srun -p llmeval \
    --job-name=lkdist862_eval_ditxl2-256-in1k-050k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE



PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0100000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-100k'

srun -p llmeval \
    --job-name=lkdist862_eval_ditxl2-256-in1k-100k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE



PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0200000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-200k'

srun -p llmeval \
    --job-name=lkdist862_eval_ditxl2-256-in1k-200k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE



PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0300000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-300k'

srun -p llmeval \
    --job-name=lkdist862_eval_ditxl2-256-in1k-300k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE



PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0400000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-400k'

srun -p llmeval \
    --job-name=lkdist862_eval_ditxl2-256-in1k-400k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE

