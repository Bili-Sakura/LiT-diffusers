python generation/generate_lit.py \
    "/share/project/wangjiahao/Evaluation/geneval/prompts/evaluation_metadata.jsonl" \
    --pipeline_load_from "/share/project/wangjiahao/PixArt-Linear/output/pretrained_models/pixart_sigma_sdxlvae_T5_diffusers" \
    --model_path "/share/project/wangjiahao/PixArt-Linear/output/pretrained_models/1024_finetune_step_155000.pth" \
    --image_size 1024 --linear \
    --outdir "/share/project/wangjiahao/Evaluation/geneval/image_folder/lit_v2_1k_new"