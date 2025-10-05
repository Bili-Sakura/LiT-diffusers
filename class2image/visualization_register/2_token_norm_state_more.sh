set -x

PRETRAINED='/mnt/hwfile/gveval/wangjiahao/DiTLinear/pretrained/DiT-XL-2-256x256.pt'
IMAGEDIR='/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images_state_more/woreg_xl'

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=state_more_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python sample_woregvis_more.py --model DiT-XL/2 --image-size 256 --ckpt $PRETRAINED --image-dir $IMAGEDIR

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=feat_norm_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/token_norm_meshgrid.py 

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=finding_outlier_channels \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/finding_outlier_channels.py 

