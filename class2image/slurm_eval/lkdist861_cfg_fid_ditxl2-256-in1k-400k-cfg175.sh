REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist861_eval_ditxl2-256-in1k-400k-cfg175/DiT-XL-2-0400000-size-256-vae-ema-cfg-1.75-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist861_cfg_fid_ditxl2-256-in1k-400k \
    --gres=gpu:0 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 