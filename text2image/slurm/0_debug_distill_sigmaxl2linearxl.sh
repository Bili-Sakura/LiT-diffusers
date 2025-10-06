set -x

CONFIGS=configs/pixart_linear_config/PixArt_linear_xl2_img512_internalms_distillation.py
PRETRAINED='output/pretrained_models/PixArt-Sigma-XL-2-512-MS.pth'
WORKDIR='output/debug-linear-distillation'

srun -p gvembodied \
    --job-name=pixart-debug-linear-distillation \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=spot \
    python -m torch.distributed.launch --nproc_per_node=1 --master_port=16925 \
            train_scripts/train_distillation_mean_var.py \
            $CONFIGS \
            --load-from $PRETRAINED \
            --work-dir $WORKDIR \
            --debug