set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d1_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images_state_more/woreg_s_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis_more.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d2_train_dits2-256-in1k/000-DiT-B-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images_state_more/woreg_b_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis_more.py --model DiT-B/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d3_train_ditl2-256-in1k/000-DiT-L-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images_state_more/woreg_l_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis_more.py --model DiT-L/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/r12_train_dits2-256-in1k/002-DiT-S-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images_state_more/wreg_s_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_wregvis12_more.py --model DiT-S/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/r19_train_ditb2-256-in1k/001-DiT-B-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images_state_more/wreg_b_400k'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_wregvis12_more.py --model DiT-B/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=feat_norm_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/meshgrid_s_b_l_register_abl.py 