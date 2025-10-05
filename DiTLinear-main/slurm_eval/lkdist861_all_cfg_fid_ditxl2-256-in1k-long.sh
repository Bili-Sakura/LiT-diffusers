echo "1.0M, cfg100"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist861_eval_ditxl2-256-in1k-1_0m-cfg100/DiT-XL-2-1000000-size-256-vae-ema-cfg-1.0-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist861_cfg_fid_ditxl2-256-in1k-long \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 


echo "1.0M, cfg125"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist861_eval_ditxl2-256-in1k-1_0m-cfg125/DiT-XL-2-1000000-size-256-vae-ema-cfg-1.25-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist861_cfg_fid_ditxl2-256-in1k-long \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 


echo "1.0M, cfg150"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist861_eval_ditxl2-256-in1k-1_0m-cfg150/DiT-XL-2-1000000-size-256-vae-ema-cfg-1.5-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist861_cfg_fid_ditxl2-256-in1k-long \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 


echo "1.4M, cfg100"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist861_eval_ditxl2-256-in1k-1_4m-cfg100/DiT-XL-2-1400000-size-256-vae-ema-cfg-1.0-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist861_cfg_fid_ditxl2-256-in1k-long \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 


echo "1.4M, cfg125"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist861_eval_ditxl2-256-in1k-1_4m-cfg125/DiT-XL-2-1400000-size-256-vae-ema-cfg-1.25-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist861_cfg_fid_ditxl2-256-in1k-long \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 


echo "1.4M, cfg150"
REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/lkdist861_eval_ditxl2-256-in1k-1_4m-cfg150/DiT-XL-2-1400000-size-256-vae-ema-cfg-1.5-seed-0.npz

srun -p Gveval-S1 \
    --job-name=lkdist861_cfg_fid_ditxl2-256-in1k-long \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python evaluator.py $REFERENCE $TARGET 