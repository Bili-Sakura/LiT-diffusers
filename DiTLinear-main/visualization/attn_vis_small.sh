set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d1_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/images/softmax_s'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_softmaxvis.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l49_train_dits2-256-in1k/004-DiT-S-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/images/baseline_s'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_26vis.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR