set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=feat_norm_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=spot \
    python visualization_register/token_norm_layers_steps.py 

