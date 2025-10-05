set -x

PRETRAINED='/mnt/petrelfs/wangjiahao/DiTQuant/pretrained_fp/DiT-S-2-FP-400k-in1k.pt'
MODEL=DiT-S/2
SAMPLE='/mnt/petrelfs/wangjiahao/DiTQuant/samples/fp1_eval_dits2-wfpafp-256-in1k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-166 \
    --job-name=fp1_eval_dits2-wfpafp-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=spot \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE