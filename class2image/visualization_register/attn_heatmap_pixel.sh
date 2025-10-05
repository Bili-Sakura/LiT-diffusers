set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_heatmap_pixel_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/attn_heatmap_pixel_nearest.py 

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=attn_heatmap_pixel_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/attn_heatmap_pixel_bilinear.py 