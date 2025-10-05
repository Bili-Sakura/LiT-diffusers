set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=finding_outlier_channels \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/finding_outlier_channels.py 

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=finding_outlier_channels \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/finding_outlier_channels2.py 