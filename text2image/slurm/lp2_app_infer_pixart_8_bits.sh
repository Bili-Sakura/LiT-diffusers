set -x

srun -p gvembodied \
    --job-name=app-infer-pixart-8-bits \
    --gres=gpu:1 \
    --cpus-per-task=16 \
    --preempt \
    --quotatype=reserved \
    python app/app_infer_pixart_sigma_8_bits_allin.py \
    --pipeline_path output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers \
    --model_path output/PixArt-Sigma-XL-2-1024-MS \
    --logo_path asset/logo-sigma.png

# use proxy_off
# please see the website at: http://10.140.0.202:15332/ (the compute node you use + port, do not care the http error)
