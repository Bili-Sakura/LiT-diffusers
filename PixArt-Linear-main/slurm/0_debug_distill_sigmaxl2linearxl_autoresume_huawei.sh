set -x

CONFIGS=configs/pixart_linear_config/PixArt_linear_xl2_img512_internalms_distillation_huawei.py
PRETRAINED='output/pretrained_models/PixArt-Sigma-XL-2-512-MS.pth'
WORKDIR='output/debug-linear-distillation-huawei'

srun -p Gveval-S1 \
    --job-name=pixart-debug-linear-distillation-autoresume-huawei \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python -m torch.distributed.launch --nproc_per_node=1 --master_port=16625 \
            train_scripts/train_distillation_mean_var_autoresume.py \
            $CONFIGS \
            --load-from $PRETRAINED \
            --work-dir $WORKDIR \
            --auto_resume \
            --debug