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

def reshape_and_stack_feature(input_file, num_layers=28):
    feat_list = torch.load(input_file)

    print('len(feat_list):', len(feat_list))   # LAYERS
    print('feat_list[0].shape:', feat_list[0].shape)   # [B, N, D]
    feat_list = torch.stack(feat_list)
    print('feat_list.shape:', feat_list.shape)   # [LAYERS, B, N, D]
    feat_layers = torch.stack([feat_list[i,:,:,:] for i in range(num_layers)])

    return feat_layers


def plot_feature_maps(feat_layers_step0, feat_layers_step301, feat_layers_step602, feat_layers_step899, svg_dir, titles, index=None, index2=None):
    steps = {
        'Step 0': feat_layers_step0,
        'Step 301': feat_layers_step301,
        'Step 602': feat_layers_step602,
        'Step 899': feat_layers_step899
    }

    layers_to_plot = [0, 3, 6, 9, 11]
    line_styles = ['-', '--', '-.', ':']
    colors = ['#ff4444', '#fca84b', '#84b071', '#528ef9']

    for layer in layers_to_plot:
        plt.figure(figsize=(7, 6))

        for (step_name, feat_layers), line_style, color in zip(steps.items(), line_styles, colors):
            # 将PyTorch tensor转换为CPU上的NumPy数组
            feat_layers_np = feat_layers.cpu().numpy()

            if layer < feat_layers_np.shape[0]:
                means = np.mean(feat_layers_np[layer], axis=0)
                plt.plot(means, label=f'{step_name}', linestyle=line_style, color=color)

        if index is not None:
            plt.axvline(x=index, color='#9768ba', linestyle='--', alpha=1.0)
        if index2 is not None:
            plt.axvline(x=index2, color='#9768ba', linestyle='--', alpha=1.0)

        plt.xlabel('Channel Index')
        plt.ylabel('Value')

        title = titles.get(f'layer_{layer + 1}', f'Mean Values for Layer {layer + 1}')
        plt.title(title)

        plt.legend()
        plt.grid(True)

        png_path = f'{svg_dir}_layer_{layer + 1}.png'
        svg_path = f'{svg_dir}_layer_{layer + 1}.svg'

        plt.savefig(png_path)
        plt.savefig(svg_path)
        plt.close()

                
def visualize_attention_feature(
    input_path_feat_woreg_b_step0,
    input_path_feat_woreg_b_step301,
    input_path_feat_woreg_b_step602,
    input_path_feat_woreg_b_step899,
    results_feature_norm,
    titles,
    index=None,
    index2=None,
):
    # Load images
    images_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'
    images = load_images_from_folder(images_folder)
    print('len(images):', len(images))
    print('images[0].shape:', images[0].shape)

    # Load and process feature data
    feat_layers_step0 = reshape_and_stack_feature(input_path_feat_woreg_b_step0, 12)   # [LAYERS, B, N, D]
    feat_layers_step301 = reshape_and_stack_feature(input_path_feat_woreg_b_step301, 12)
    feat_layers_step602 = reshape_and_stack_feature(input_path_feat_woreg_b_step602, 12)
    feat_layers_step899 = reshape_and_stack_feature(input_path_feat_woreg_b_step899, 12)

    # Create results folder if it doesn't exist
    if not os.path.exists(results_feature_norm):
        os.makedirs(results_feature_norm)

    print('feat_layers_step0.shape:', feat_layers_step0.shape)
    print('feat_layers_step301.shape:', feat_layers_step301.shape)
    print('feat_layers_step602.shape:', feat_layers_step602.shape)
    print('feat_layers_step899.shape:', feat_layers_step899.shape)

    # Plot feature 3d meshgrid along layers to each image and save
    if index is not None:
        for i in range(4):
            plot_feature_maps(
                feat_layers_step0[:, i, :, :], feat_layers_step301[:, i, :, :], feat_layers_step602[:, i, :, :], feat_layers_step899[:, i, :, :], 
                os.path.join(results_feature_norm, f'channel_value_img_{i}'), titles, index, index2
                )
    else:
        for i in range(4):
            plot_feature_maps(
                feat_layers_step0[:, i, :, :], feat_layers_step301[:, i, :, :], feat_layers_step602[:, i, :, :], feat_layers_step899[:, i, :, :], 
                os.path.join(results_feature_norm, f'channel_value_img_{i}'), titles
                )        


# wregdd24_b_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_b_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_b_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_b_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_b_400k/feat_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/channel_value/wregdd24_b_400k'
titles = {
    'layer_1': 'DiT-B with 24 Registers, Layer 1',
    'layer_4': 'DiT-B with 24 Registers, Layer 4',
    'layer_7': 'DiT-B with 24 Registers, Layer 7',
    'layer_10': 'DiT-B with 24 Registers, Layer 10',
    'layer_12': 'DiT-B with 24 Registers, Layer 12',
}
index = 767
index2 = 815
visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    results_feature_norm,
    titles,
    index,
    index2,
)


# wregdd24_l_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_l_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_l_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_l_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_l_400k/feat_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/channel_value/wregdd24_l_400k'
titles = {
    'layer_1': 'DiT-L with 64 Registers, Layer 1',
    'layer_4': 'DiT-L with 64 Registers, Layer 4',
    'layer_7': 'DiT-L with 64 Registers, Layer 7',
    'layer_10': 'DiT-L with 64 Registers, Layer 10',
    'layer_12': 'DiT-L with 64 Registers, Layer 12',
}
index = 1023
index2 = 1087
visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    results_feature_norm,
    titles,
    index,
    index2,
)


# wregdd24_s_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_s_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_s_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_s_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wregdd24_s_400k/feat_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/channel_value/wregdd24_s_400k'
titles = {
    'layer_1': 'DiT-S with 48 Registers, Layer 1',
    'layer_4': 'DiT-S with 48 Registers, Layer 4',
    'layer_7': 'DiT-S with 48 Registers, Layer 7',
    'layer_10': 'DiT-S with 48 Registers, Layer 10',
    'layer_12': 'DiT-S with 48 Registers, Layer 12',
}
index = 383
index2 = 407
visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    results_feature_norm,
    titles,
    index,
    index2,
)


# woreg_b_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/channel_value/woreg_b_400k'
titles = {
    'layer_1': 'DiT-B without Registers, Layer 1',
    'layer_4': 'DiT-B without Registers, Layer 4',
    'layer_7': 'DiT-B without Registers, Layer 7',
    'layer_10': 'DiT-B without Registers, Layer 10',
    'layer_12': 'DiT-B without Registers, Layer 12',
}
visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    results_feature_norm,
    titles,
)


# woreg_l_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/channel_value/woreg_l_400k'
titles = {
    'layer_1': 'DiT-L without Registers, Layer 1',
    'layer_4': 'DiT-L without Registers, Layer 4',
    'layer_7': 'DiT-L without Registers, Layer 7',
    'layer_10': 'DiT-L without Registers, Layer 10',
    'layer_12': 'DiT-L without Registers, Layer 12',
}
visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    results_feature_norm,
    titles,
)


# woreg_s_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/channel_value/woreg_s_400k'
titles = {
    'layer_1': 'DiT-S without Registers, Layer 1',
    'layer_4': 'DiT-S without Registers, Layer 4',
    'layer_7': 'DiT-S without Registers, Layer 7',
    'layer_10': 'DiT-S without Registers, Layer 10',
    'layer_12': 'DiT-S without Registers, Layer 12',
}
visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    results_feature_norm,
    titles,
)


