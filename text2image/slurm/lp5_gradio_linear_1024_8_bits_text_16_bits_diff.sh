set -x

srun -p gvembodied \
    --job-name=gradio-linear \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python scripts/interface_linear_8_bits_text_16_bits_diff.py --model_path output/pretrained_models/PixArt-Linear-XL-2-1024-MS_step_18000.pth --image_size 1024 --port 10033

# please see the website at: http://10.140.1.150:10057/ (the compute node you use + port)
# please use proxy_off