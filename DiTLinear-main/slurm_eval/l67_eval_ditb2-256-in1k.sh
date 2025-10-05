set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l67_train_ditb2-256-in1k/001-DiT-B-2/checkpoints/0400000.pt'
MODEL=DiT-B/2
SAMPLE='/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/l67_eval_ditb2-256-in1k'

srun -p gvembodied \
    --job-name=l67_eval_ditb2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_linear31.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE