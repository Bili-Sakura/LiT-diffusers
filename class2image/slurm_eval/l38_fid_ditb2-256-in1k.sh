REFERENCE=/mnt/petrelfs/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/petrelfs/wangjiahao/DiTLinear/samples/l38_eval_dits2-256-in1k/DiT-B-2-0400000-size-256-vae-ema-cfg-1.0-seed-0.npz 

python evaluator.py $REFERENCE $TARGET 