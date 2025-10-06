set -x

CONFIGS=configs/pixart_sigma_config/PixArt_sigma_xl2_img512_internalms.py
PRETRAINED='output/pretrained_models/PixArt-Sigma-XL-2-512-MS.pth'
WORKDIR='output/your_first_pixart-exp'

srun -p llmeval \
    --job-name=pixart-debug \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python -m torch.distributed.launch --nproc_per_node=1 --master_port=12345 \
            train_scripts/train.py \
            $CONFIGS \
            --load-from $PRETRAINED \
            --work-dir $WORKDIR \
            --debug