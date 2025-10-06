import torch
import os
import sys
from pathlib import Path
current_file_path = Path(__file__).resolve()
sys.path.insert(0, str(current_file_path.parent.parent))
from diffusion.model.nets import PixArtLinearMS_XL_2_deploy, PixArtMS_XL_2

def count_parameters(model):
    """计算模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())  # 总参数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # 可训练参数量
    return total_params, trainable_params

if __name__ == "__main__":
    # 设置模型参数
    image_size = 512
    latent_size = image_size // 8  # 一般PixArt模型的潜在空间大小
    pe_interpolation = image_size / 512
    max_sequence_length = 300
    micro_condition = False  # 适用于 PixArt Sigma 版本

    # 计算 PixArtLinearMS_XL_2_deploy 的参数量
    model_linear = PixArtLinearMS_XL_2_deploy(
        input_size=latent_size,
        pe_interpolation=pe_interpolation,
        micro_condition=micro_condition,
        model_max_length=max_sequence_length,
    )

    total_params_linear, trainable_params_linear = count_parameters(model_linear)

    # 计算 PixArtMS_XL_2 的参数量
    model_non_linear = PixArtMS_XL_2(
        input_size=latent_size,
        pe_interpolation=pe_interpolation,
        micro_condition=micro_condition,
        model_max_length=max_sequence_length,
    )

    total_params_non_linear, trainable_params_non_linear = count_parameters(model_non_linear)

    # 打印结果
    print(f"PixArtLinearMS_XL_2_deploy 总参数量: {total_params_linear / 1e6:.2f} M")
    print(f"PixArtLinearMS_XL_2_deploy 可训练参数量: {trainable_params_linear / 1e6:.2f} M")

    print(f"PixArtMS_XL_2 总参数量: {total_params_non_linear / 1e6:.2f} M")
    print(f"PixArtMS_XL_2 可训练参数量: {trainable_params_non_linear / 1e6:.2f} M")
