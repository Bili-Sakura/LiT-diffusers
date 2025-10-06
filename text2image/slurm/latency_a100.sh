python /share/project/wangjiahao/PixArt-Linear/scripts/inference_linear_latency.py \
    --pipeline_load_from "/share/project/wangjiahao/PixArt-Linear/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers" \
    --image_size 512 --result_latency_txt "result_latency_512.txt"

python /share/project/wangjiahao/PixArt-Linear/scripts/inference_linear_latency.py \
    --pipeline_load_from "/share/project/wangjiahao/PixArt-Linear/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers" \
    --image_size 1024 --result_latency_txt "result_latency_1024.txt"

python /share/project/wangjiahao/PixArt-Linear/scripts/inference_linear_latency.py \
    --pipeline_load_from "/share/project/wangjiahao/PixArt-Linear/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers" \
    --image_size 2048 --result_latency_txt "result_latency_2048.txt"