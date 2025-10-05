set -x


PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0300000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-300k-cfg125'

srun -p gvembodied \
    --job-name=lkdist862_eval_ditxl2-256-in1k-300k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.25 --ckpt $PRETRAINED --sample-dir $SAMPLE


PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0300000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-300k-cfg140'

srun -p gvembodied \
    --job-name=lkdist862_eval_ditxl2-256-in1k-300k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.40 --ckpt $PRETRAINED --sample-dir $SAMPLE


PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0300000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-300k-cfg150'

srun -p gvembodied \
    --job-name=lkdist862_eval_ditxl2-256-in1k-300k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.50 --ckpt $PRETRAINED --sample-dir $SAMPLE


PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0300000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-300k-cfg160'

srun -p gvembodied \
    --job-name=lkdist862_eval_ditxl2-256-in1k-300k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.60 --ckpt $PRETRAINED --sample-dir $SAMPLE


PRETRAINED='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/results/lkdist862_train_ditxl2-256-in1k/000-DiT-XL-2/checkpoints/0300000.pt'
MODEL=DiT-XL/2
SAMPLE='/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist862_eval_ditxl2-256-in1k-300k-cfg175'

srun -p gvembodied \
    --job-name=lkdist862_eval_ditxl2-256-in1k-300k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear35.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.75 --ckpt $PRETRAINED --sample-dir $SAMPLE