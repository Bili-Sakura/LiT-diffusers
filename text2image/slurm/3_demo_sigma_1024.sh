set -x

srun -p gvembodied \
    --job-name=demo-sigma \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python app/app_pixart_sigma.py --model_path output/PixArt-Sigma-XL-2-2K-MS

# please see the website at: http://10.140.0.202:15432/ (the compute node you use + port)
# please use proxy_off

