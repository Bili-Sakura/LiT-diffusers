set -x

PRETRAINED='/mnt/petrelfs/wangjiahao/DiTLinear/results/l10_train_dits2-256-in1k/001-DiT-S-2/checkpoints/0400000.pt'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=qk_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_6vis.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED


PRETRAINED='/mnt/petrelfs/wangjiahao/DiTLinear/results/l21_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0400000.pt'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=qk_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_13vis.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED


srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=qk_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization/qkv_plot.py 


PRETRAINED='/mnt/petrelfs/wangjiahao/DiTLinear/results/l27_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0400000.pt'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=qk_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_15vis.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED
    
srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=qk_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization/feat_div_analysis.py 