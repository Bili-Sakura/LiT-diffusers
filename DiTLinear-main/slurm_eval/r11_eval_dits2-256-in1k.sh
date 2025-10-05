set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/r11_train_dits2-256-in1k/001-DiT-S-2/checkpoints/0400000.pt'
MODEL=DiT-S/2
SAMPLE='/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/r11_eval_dits2-256-in1k'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-200 \
    --job-name=r11_eval_dits2-256-in1k \
    --gres=gpu:8 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    torchrun --nnodes=1 --nproc_per_node=8 sample_ddp_reg11.py --model $MODEL --num-fid-samples 50000 --cfg-scale 1.0 --ckpt $PRETRAINED --sample-dir $SAMPLE