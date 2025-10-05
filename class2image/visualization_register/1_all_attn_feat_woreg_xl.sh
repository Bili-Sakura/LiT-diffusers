set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/pretrained/DiT-XL-2-256x256.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis.py --model DiT-XL/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_feat_heatmap_latent_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/attn_feat_heatmap_latent.py 

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_heatmap_pixel_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/attn_heatmap_pixel.py 

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=feat_norm_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/token_norm_layers_steps.py 

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=feat_norm_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/token_norm_meshgrid.py 