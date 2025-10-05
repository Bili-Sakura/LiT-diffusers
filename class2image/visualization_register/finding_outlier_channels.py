import torch
import numpy as np
import math
import matplotlib.pyplot as plt
import cv2
import os
import re
from scipy.stats import gaussian_kde


def extract_number(filename):
    # 使用正则表达式提取文件名中的数字
    match = re.search(r'\d+', filename)
    return int(match.group(0)) if match else None

def load_images_from_folder(folder_path):
    images = []
    # 获取文件夹中所有文件名，并按照文件名中的数字排序
    filenames = sorted(os.listdir(folder_path), key=extract_number)
    for filename in filenames:
        print(filename)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            file_path = os.path.join(folder_path, filename)
            image = cv2.imread(file_path)
            if image is not None:
                images.append(image)
    return images

def reshape_and_stack_feature(input_file):
    feat_list = torch.load(input_file)

    print('len(feat_list):', len(feat_list))   # LAYERS
    print('feat_list[0].shape:', feat_list[0].shape)   # [B, N, D]
    feat_list = torch.stack(feat_list)
    print('feat_list.shape:', feat_list.shape)   # [LAYERS, B, N, D]
    feat_layers = torch.stack([feat_list[i,:,:,:] for i in range(28)])

    return feat_layers

def finding_outlier_channels_across_steps(feat_layers_step0, feat_layers_step100, feat_layers_step201,
                                          feat_layers_step301, feat_layers_step401, feat_layers_step502,
                                          feat_layers_step602, feat_layers_step702, feat_layers_step802,
                                          feat_layers_step899, output_path):
    steps = {
        "step0": feat_layers_step0,
        "step100": feat_layers_step100,
        "step201": feat_layers_step201,
        "step301": feat_layers_step301,
        "step401": feat_layers_step401,
        "step502": feat_layers_step502,
        "step602": feat_layers_step602,
        "step702": feat_layers_step702,
        "step802": feat_layers_step802,
        "step899": feat_layers_step899
    }

    outlier_channels_info = []

    for step_name, feat_layers in steps.items():
        step_outlier_info = f"{step_name}:\n"

        for layer in range(feat_layers.shape[0]):
            layer_data = feat_layers[layer]  # Shape [N, D]
            N, D = layer_data.shape

            # Flatten the layer data to calculate the median of all values in the layer
            layer_flattened = layer_data.flatten()
            median_abs_layer = torch.abs(torch.median(layer_flattened)).item()

            outlier_channels = []
            outlier_medians = []
            outlier_median_ratios = []

            for channel in range(D):
                channel_data = layer_data[:, channel]
                median_abs_cur_chn = torch.median(torch.abs(channel_data)).item()

                if median_abs_cur_chn > 20 * median_abs_layer:
                    outlier_channels.append(channel)
                    channel_median = torch.median(channel_data).item()
                    outlier_medians.append(channel_median)
                    # Calculate the ratio of outlier_medians to median_abs_layer
                    median_ratio = median_abs_cur_chn / median_abs_layer
                    outlier_median_ratios.append(median_ratio)

            # Sort by outlier_median_ratios in descending order
            sorted_indices = sorted(range(len(outlier_median_ratios)), key=lambda i: outlier_median_ratios[i], reverse=True)
            sorted_outlier_channels = [outlier_channels[i] for i in sorted_indices]
            sorted_outlier_medians = [outlier_medians[i] for i in sorted_indices]
            sorted_outlier_median_ratios = [outlier_median_ratios[i] for i in sorted_indices]

            step_outlier_info += f"  Layer {layer + 1} outlier channels: {sorted_outlier_channels}\n"
            step_outlier_info += f"  Outlier channels' medians: {sorted_outlier_medians}\n"
            step_outlier_info += f"  Outlier channels' median ratios: {sorted_outlier_median_ratios}\n"

        outlier_channels_info.append(step_outlier_info)

    with open(output_path, 'w') as f:
        for info in outlier_channels_info:
            f.write(info)
            f.write("\n")



def visualize_attention_feature(
    input_path_feat_woreg_xl_step0,
    input_path_feat_woreg_xl_step100,
    input_path_feat_woreg_xl_step201,
    input_path_feat_woreg_xl_step301,
    input_path_feat_woreg_xl_step401,
    input_path_feat_woreg_xl_step502,
    input_path_feat_woreg_xl_step602,
    input_path_feat_woreg_xl_step702,
    input_path_feat_woreg_xl_step802,
    input_path_feat_woreg_xl_step899,
    results_channel_index
):
    # Load images
    images_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'
    images = load_images_from_folder(images_folder)
    print('len(images):', len(images))
    print('images[0].shape:', images[0].shape)

    # Load and process feature data
    feat_layers_step0 = reshape_and_stack_feature(input_path_feat_woreg_xl_step0)   # [LAYERS, B, N, D]
    feat_layers_step100 = reshape_and_stack_feature(input_path_feat_woreg_xl_step100)
    feat_layers_step201 = reshape_and_stack_feature(input_path_feat_woreg_xl_step201)
    feat_layers_step301 = reshape_and_stack_feature(input_path_feat_woreg_xl_step301)
    feat_layers_step401 = reshape_and_stack_feature(input_path_feat_woreg_xl_step401)
    feat_layers_step502 = reshape_and_stack_feature(input_path_feat_woreg_xl_step502)
    feat_layers_step602 = reshape_and_stack_feature(input_path_feat_woreg_xl_step602)
    feat_layers_step702 = reshape_and_stack_feature(input_path_feat_woreg_xl_step702)
    feat_layers_step802 = reshape_and_stack_feature(input_path_feat_woreg_xl_step802)
    feat_layers_step899 = reshape_and_stack_feature(input_path_feat_woreg_xl_step899)

    # Create results folder if it doesn't exist
    if not os.path.exists(results_channel_index):
        os.makedirs(results_channel_index)

    print('feat_layers_step0.shape:', feat_layers_step0.shape)
    print('feat_layers_step100.shape:', feat_layers_step100.shape)
    print('feat_layers_step201.shape:', feat_layers_step201.shape)
    print('feat_layers_step301.shape:', feat_layers_step301.shape)
    print('feat_layers_step401.shape:', feat_layers_step401.shape)
    print('feat_layers_step502.shape:', feat_layers_step502.shape)
    print('feat_layers_step602.shape:', feat_layers_step602.shape)
    print('feat_layers_step702.shape:', feat_layers_step702.shape)
    print('feat_layers_step802.shape:', feat_layers_step802.shape)
    print('feat_layers_step899.shape:', feat_layers_step899.shape)

        
    # Plot feature norm along diffusion steps to each image and save
    for i in range(len(images)):
        finding_outlier_channels_across_steps(
            feat_layers_step0[:, i, :, :],
            feat_layers_step100[:, i, :, :],
            feat_layers_step201[:, i, :, :],
            feat_layers_step301[:, i, :, :],
            feat_layers_step401[:, i, :, :],
            feat_layers_step502[:, i, :, :],
            feat_layers_step602[:, i, :, :],
            feat_layers_step702[:, i, :, :],
            feat_layers_step802[:, i, :, :],
            feat_layers_step899[:, i, :, :],
            os.path.join(results_channel_index, f'outlier_channel_index_img_{i}.txt')
        )



# steps_0
input_path_feat_woreg_xl_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_0_steps.pt'
input_path_feat_woreg_xl_step100 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_100_steps.pt'
input_path_feat_woreg_xl_step201 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_201_steps.pt'
input_path_feat_woreg_xl_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_301_steps.pt'
input_path_feat_woreg_xl_step401 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_401_steps.pt'
input_path_feat_woreg_xl_step502 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_502_steps.pt'
input_path_feat_woreg_xl_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_602_steps.pt'
input_path_feat_woreg_xl_step702 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_702_steps.pt'
input_path_feat_woreg_xl_step802 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_802_steps.pt'
input_path_feat_woreg_xl_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_899_steps.pt'
results_channel_index = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/outlier_channels_index/woreg_xl'

visualize_attention_feature(
    input_path_feat_woreg_xl_step0,
    input_path_feat_woreg_xl_step100,
    input_path_feat_woreg_xl_step201,
    input_path_feat_woreg_xl_step301,
    input_path_feat_woreg_xl_step401,
    input_path_feat_woreg_xl_step502,
    input_path_feat_woreg_xl_step602,
    input_path_feat_woreg_xl_step702,
    input_path_feat_woreg_xl_step802,
    input_path_feat_woreg_xl_step899,
    results_channel_index
)


