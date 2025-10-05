set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=mean_std_bn \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_bn/mean_std_bn.py