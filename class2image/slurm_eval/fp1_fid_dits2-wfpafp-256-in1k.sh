REFERENCE=/mnt/petrelfs/wangjiahao/DiTQuant/samples/VIRTUAL_imagenet256_labeled.npz 
TARGET=/mnt/petrelfs/wangjiahao/DiTQuant/samples/fp1_eval_dits2-wfpafp-256-in1k/DiT-S-2-DiT-S-2-FP-400k-in1k-size-256-vae-ema-cfg-1.0-seed-0.npz 

python evaluator.py $REFERENCE $TARGET 