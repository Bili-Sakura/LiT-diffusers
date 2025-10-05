set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d1_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_s_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d2_train_dits2-256-in1k/000-DiT-B-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_b_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis.py --model DiT-B/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d3_train_ditl2-256-in1k/000-DiT-L-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_l_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis.py --model DiT-L/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR
