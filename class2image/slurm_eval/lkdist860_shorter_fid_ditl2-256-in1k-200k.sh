REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/opencompass/wangjiahao/DiTLinear/samples/lkdist860_eval_ditl2-256-in1k-200k/DiT-L-2-0200000-size-256-vae-ema-cfg-1.0-seed-0.npz

srun -p gvembodied \
    --job-name=lkdist860_fid_ditl2-256-in1k \
    --gres=gpu:0 \
    --cpus-per-task=32 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 

