set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l5_train_ditb2-256-in1k/001-DiT-B-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/linear1_b'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_linear1vis.py --model DiT-B/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l6_train_ditb2-256-in1k/005-DiT-B-2/checkpoints/0400000.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/linear2_b'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_linear2vis.py --model DiT-B/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR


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


srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_heatmap_pixel_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/attn_heatmap_pixel_bilinear_linear.py 



# srun -p gvembodied \
#     -x SH-IDC1-10-140-0-201 \
#     --job-name=attn_feat_heatmap_latent_visualization \
#     --gres=gpu:1 \
#     --cpus-per-task=16 \
#     --preempt \
#     --quotatype=reserved \
#     python visualization_register/attn_feat_heatmap_latent.py 

# srun -p gvembodied \
#     -x SH-IDC1-10-140-0-201 \
#     --job-name=attn_heatmap_pixel_visualization \
#     --gres=gpu:1 \
#     --cpus-per-task=16 \
#     --preempt \
#     --quotatype=reserved \
#     python visualization_register/attn_heatmap_pixel.py 

# srun -p gvembodied \
#     -x SH-IDC1-10-140-0-201 \
#     --job-name=feat_norm_visualization \
#     --gres=gpu:1 \
#     --cpus-per-task=16 \
#     --preempt \
#     --quotatype=reserved \
#     python visualization_register/token_norm_layers_steps.py 

# srun -p gvembodied \
#     -x SH-IDC1-10-140-0-201 \
#     --job-name=feat_norm_visualization \
#     --gres=gpu:1 \
#     --cpus-per-task=16 \
#     --preempt \
#     --quotatype=reserved \
#     python visualization_register/token_norm_meshgrid.py 