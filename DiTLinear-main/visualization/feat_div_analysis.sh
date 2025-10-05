set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-0-201 \
    --job-name=qk_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization/feat_div_analysis.py 