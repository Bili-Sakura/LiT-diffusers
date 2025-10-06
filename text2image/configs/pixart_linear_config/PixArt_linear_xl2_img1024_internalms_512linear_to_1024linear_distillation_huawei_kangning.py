# pixart-linear experiment settings

# 1) json
_base_ = ['../PixArt_xl2_internal.py']
data_root = '/cache/data'
image_list_json = [
    'mj_selected.json',
    # '/home/xieenze/ai-theory-enze-efs2/data/MJData/partition_filter/mj_1-18_nounfilter0.3_30M_cut20_with_sharegpt4v_captions.json'
]

"""
data = dict(
    type='InternalDataMSLinear', root='partition_filter', image_list_json=image_list_json, transform='default_train',
    load_vae_feat=False, load_t5_feat=True,
)
"""
data = dict(
    type='InternalDataMSLinear', root='partition_filter', image_list_json=image_list_json, transform='default_train_vae', load_vae_feat=True, load_t5_feat=True,
)

image_size = 1024

# 2) weights
vae_pretrained = "/cache/pretrained/pixart_sigma_sdxlvae_T5_diffusers/vae"  # sdxl vae
load_from = "/cache/pretrained/epoch_1_step_6000.pth"  # https://huggingface.co/PixArt-alpha/PixArt-Sigma
# load_from = "/cache/pretrained/PixArt-Sigma-XL-2-1024-MS_step_11000.pth"  # https://huggingface.co/PixArt-alpha/PixArt-Sigma
teacher_load_from = "/cache/pretrained/PixArt-Sigma-XL-2-1024-MS_step_11000.pth"

# 3) data or extracted features (vae for image, T5 for caption and sharegpt4v caption):
#InternImgs = "s3://bucket-cneast3/kn/Projects/compression/jpeg_ai/VM3.0/mid_outs2"
InternImgs = "s3://bucket-cneast3/kn/Projects/compression/jpeg_ai/VM3.0/1K"
img_sdxl_vae_features_256resolution_ms_new = "/cache/hwfile/gveval/wangjiahao/PixArt-linear/pixart-sigma-toy-dataset/InternData/img_sdxl_vae_features_256resolution_new"
img_sdxl_vae_features_512resolution_ms_new = "/cache/hwfile/gveval/wangjiahao/PixArt-linear/pixart-sigma-toy-dataset/InternData/img_sdxl_vae_features_512resolution_new"
img_sdxl_vae_features_1024resolution_ms_new = "/cache/hwfile/gveval/wangjiahao/PixArt-linear/pixart-sigma-toy-dataset/InternData/img_sdxl_vae_features_1024resolution_new"
caption_features_new = "s3://bucket-cneast3/kn/Projects/compression/jpeg_ai/VM5.1/mid_outs"
sharegpt4v_caption_features_new = "s3://bucket-cneast3/kn/Projects/compression/jpeg_ai/VM5.1/mid_outs1"


# model setting
model = 'PixArtLinearMS_XL_2'
kernel_size = 5
mixed_precision = 'fp16'  # ['fp16', 'fp32', 'bf16']
fp32_attention = True
resume_from = None
aspect_ratio_type = 'ASPECT_RATIO_1024'
multi_scale = True  # if use multiscale dataset model training
pe_interpolation = 2.0

# training setting
num_workers = 8
train_batch_size = 8  # 48 as default
num_epochs = 3
gradient_accumulation_steps = 1
grad_checkpointing = True
gradient_clip = 0.01
optimizer = dict(type='CAMEWrapper', lr=2e-5, weight_decay=0.0, betas=(0.9, 0.999, 0.9999), eps=(1e-30, 1e-16))
lr_schedule_args = dict(num_warmup_steps=1000)

eval_sampling_steps = 10000
visualize = True
log_interval = 1
save_model_epochs = 5
save_model_steps = 200
work_dir = 'output/debug'

# pixart-sigma
scale_factor = 0.13025
real_prompt_ratio = 0.4
model_max_length = 300
class_dropout_prob = 0  # 0.1

# distillation setting
model_teacher = 'PixArtMS_XL_2'
kd_weight_mean = 0  # 1.0
kd_weight_var = 0  # 0.05