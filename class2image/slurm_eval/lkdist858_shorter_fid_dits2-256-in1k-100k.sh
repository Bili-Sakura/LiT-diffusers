REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist858_shorter_eval_dits2-256-in1k-100k/DiT-S-2-0100000-size-256-vae-ema-cfg-1.0-seed-0.npz

srun -p llmeval \
    --job-name=lkdist858_fid_dits2-256-in1k \
    --gres=gpu:0 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 