set -x

CONFIGS=configs/pixart_sigma_config/PixArt_sigma_xl2_img512_internalms.py
PRETRAINED='output/pretrained_models/PixArt-Sigma-XL-2-512-MS.pth'
WORKDIR='output/debug-multigpu'

srun -p llmeval \
    --job-name=pixart-debug-multigpu \
    --gres=gpu:2 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    python -m torch.distributed.launch --nproc_per_node=2 --master_port=17745 \
            train_scripts/train.py \
            $CONFIGS \
            --load-from $PRETRAINED \
            --work-dir $WORKDIR \
            --debug