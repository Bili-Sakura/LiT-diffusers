set -x

CONFIGS=configs/pixart_sigma_config/PixArt_sigma_xl2_img512_internalms_distillation.py
PRETRAINED='output/pretrained_models/PixArt-Sigma-XL-2-512-MS.pth'
WORKDIR='output/debug-distillation'

srun -p llmeval \
    --job-name=pixart-debug-distillation \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python -m torch.distributed.launch --nproc_per_node=1 --master_port=16975 \
            train_scripts/train_distillation_mean_var.py \
            $CONFIGS \
            --load-from $PRETRAINED \
            --work-dir $WORKDIR \
            --debug