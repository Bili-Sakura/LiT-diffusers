echo "700k, cfg100"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet512.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist864_eval_ditxl2-512-in1k-700k-cfg100-supple/DiT-XL-2-0700000-size-512-vae-ema-cfg-1.0-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist864_cfg_fid_ditxl2-512-in1k-700k \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 


echo "700k, cfg150"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet512.npz
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist864_eval_ditxl2-512-in1k-700k-cfg150-supple/DiT-XL-2-0700000-size-512-vae-ema-cfg-1.5-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist864_cfg_fid_ditxl2-512-in1k-700k \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 
