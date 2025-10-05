REFERENCE=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/hwfile/gveval/wangjiahao/DiTLinear/samples/r20_eval_ditb2-256-in1k/DiT-B-2-0400000-size-256-vae-ema-cfg-1.0-seed-0.npz 

python evaluator.py $REFERENCE $TARGET 