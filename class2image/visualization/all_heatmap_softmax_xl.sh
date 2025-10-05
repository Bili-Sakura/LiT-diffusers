set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/pretrained/DiT-XL-2-256x256.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/images/softmax_xl'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_softmaxvis.py --model DiT-XL/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_heatmap_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization/attn_heatmap.py 

