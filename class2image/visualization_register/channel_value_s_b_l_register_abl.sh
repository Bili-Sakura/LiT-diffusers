set -x

srun -p gvembodied \
    -x SH-IDC1-10-140-1-175 \
    --job-name=channel_value_visualization \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python visualization_register/channel_value_s_b_l_register_abl.py 

