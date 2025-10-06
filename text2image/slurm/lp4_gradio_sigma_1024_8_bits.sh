set -x

srun -p gvembodied \
    --job-name=gradio-sigma \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python scripts/interface_sigma_8_bits.py --model_path output/pretrained_models/PixArt-Sigma-XL-2-1024-MS.pth --image_size 1024 --port 10038

# please see the website at: http://10.140.1.150:10057/ (the compute node you use + port)
# please use proxy_off