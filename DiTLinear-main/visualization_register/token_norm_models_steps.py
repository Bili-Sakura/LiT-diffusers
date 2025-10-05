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

def reshape_and_normalize_feature(input_file, num_layers=28):
    feat_list = torch.load(input_file)

    print('len(feat_list):', len(feat_list))   # LAYERS
    print('feat_list[0].shape:', feat_list[0].shape)   # [B, N, D]
    feat_list = torch.stack(feat_list)
    print('feat_list.shape:', feat_list.shape)   # [LAYERS, B, N, D]
    feat_layers = torch.stack([feat_list[i,:,:,:] for i in range(num_layers)])

    return feat_layers


def plot_tensor_norms_along_models(feat_layers_s, feat_layers_b, feat_layers_l, save_path, colors):
    """
    Plot norms of three tensors and save as png and svg formats.

    Parameters:
    feat_layers_s: PyTorch tensor, dimension [10, layers, N, D]
    feat_layers_b: PyTorch tensor, dimension [10, layers, N, D]
    feat_layers_l: PyTorch tensor, dimension [10, layers, N, D]
    save_path: str, path to save the plot (without file extension)
    colors: dict, dictionary containing colors for each category, e.g., {'Small': 'blue', 'Base': 'green', 'Large': 'red'}
    """
    print('feat_layers_s.shape:', feat_layers_s.shape)
    print('feat_layers_b.shape:', feat_layers_b.shape)
    print('feat_layers_l.shape:', feat_layers_l.shape)

    # Compute norms
    norm_s = feat_layers_s.reshape(feat_layers_s.size(0), feat_layers_s.size(1) * feat_layers_s.size(2), -1).norm(dim=2).reshape(-1)
    norm_b = feat_layers_b.reshape(feat_layers_b.size(0), feat_layers_b.size(1) * feat_layers_b.size(2), -1).norm(dim=2).reshape(-1)
    norm_l = feat_layers_l.reshape(feat_layers_l.size(0), feat_layers_l.size(1) * feat_layers_l.size(2), -1).norm(dim=2).reshape(-1)

    # Plot scatter plot
    fig, ax = plt.subplots()

    # Plot scatter points with alpha=0.6
    ax.scatter(np.random.uniform(-0.2, 0.2, size=norm_s.shape[0]), norm_s.cpu().numpy(), alpha=0.6, color=colors['Small'], label='Small')
    ax.scatter(np.random.uniform(0.8, 1.2, size=norm_b.shape[0]), norm_b.cpu().numpy(), alpha=0.6, color=colors['Base'], label='Base')
    ax.scatter(np.random.uniform(1.8, 2.2, size=norm_l.shape[0]), norm_l.cpu().numpy(), alpha=0.6, color=colors['Large'], label='Large')

    # Set labels and ticks
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Small', 'Base', 'Large'])
    ax.set_ylabel('Norm')

    # Add legend
    ax.legend()

    # Save the plot
    fig.savefig(f"{save_path}.png")
    fig.savefig(f"{save_path}.svg")
    plt.close(fig)



def visualize_attention_feature(
    input_path_feat_s_step0,
    input_path_feat_s_step100,
    input_path_feat_s_step201,
    input_path_feat_s_step301,
    input_path_feat_s_step401,
    input_path_feat_s_step502,
    input_path_feat_s_step602,
    input_path_feat_s_step702,
    input_path_feat_s_step802,
    input_path_feat_s_step899,
    input_path_feat_b_step0,
    input_path_feat_b_step100,
    input_path_feat_b_step201,
    input_path_feat_b_step301,
    input_path_feat_b_step401,
    input_path_feat_b_step502,
    input_path_feat_b_step602,
    input_path_feat_b_step702,
    input_path_feat_b_step802,
    input_path_feat_b_step899,
    input_path_feat_l_step0,
    input_path_feat_l_step100,
    input_path_feat_l_step201,
    input_path_feat_l_step301,
    input_path_feat_l_step401,
    input_path_feat_l_step502,
    input_path_feat_l_step602,
    input_path_feat_l_step702,
    input_path_feat_l_step802,
    input_path_feat_l_step899,
    results_feature_norm
):
    # Load images
    images_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'
    images = load_images_from_folder(images_folder)
    print('len(images):', len(images))
    print('images[0].shape:', images[0].shape)

    # Load and process feature data
    feat_layers_s_step0 = reshape_and_normalize_feature(input_path_feat_s_step0, 12)   # [LAYERS, B, N, D]
    feat_layers_s_step100 = reshape_and_normalize_feature(input_path_feat_s_step100, 12)
    feat_layers_s_step201 = reshape_and_normalize_feature(input_path_feat_s_step201, 12)
    feat_layers_s_step301 = reshape_and_normalize_feature(input_path_feat_s_step301, 12)
    feat_layers_s_step401 = reshape_and_normalize_feature(input_path_feat_s_step401, 12)
    feat_layers_s_step502 = reshape_and_normalize_feature(input_path_feat_s_step502, 12)
    feat_layers_s_step602 = reshape_and_normalize_feature(input_path_feat_s_step602, 12)
    feat_layers_s_step702 = reshape_and_normalize_feature(input_path_feat_s_step702, 12)
    feat_layers_s_step802 = reshape_and_normalize_feature(input_path_feat_s_step802, 12)
    feat_layers_s_step899 = reshape_and_normalize_feature(input_path_feat_s_step899, 12)
    feat_layers_b_step0 = reshape_and_normalize_feature(input_path_feat_b_step0, 12)   # [LAYERS, B, N, D]
    feat_layers_b_step100 = reshape_and_normalize_feature(input_path_feat_b_step100, 12)
    feat_layers_b_step201 = reshape_and_normalize_feature(input_path_feat_b_step201, 12)
    feat_layers_b_step301 = reshape_and_normalize_feature(input_path_feat_b_step301, 12)
    feat_layers_b_step401 = reshape_and_normalize_feature(input_path_feat_b_step401, 12)
    feat_layers_b_step502 = reshape_and_normalize_feature(input_path_feat_b_step502, 12)
    feat_layers_b_step602 = reshape_and_normalize_feature(input_path_feat_b_step602, 12)
    feat_layers_b_step702 = reshape_and_normalize_feature(input_path_feat_b_step702, 12)
    feat_layers_b_step802 = reshape_and_normalize_feature(input_path_feat_b_step802, 12)
    feat_layers_b_step899 = reshape_and_normalize_feature(input_path_feat_b_step899, 12)
    feat_layers_l_step0 = reshape_and_normalize_feature(input_path_feat_l_step0, 24)   # [LAYERS, B, N, D]
    feat_layers_l_step100 = reshape_and_normalize_feature(input_path_feat_l_step100, 24)
    feat_layers_l_step201 = reshape_and_normalize_feature(input_path_feat_l_step201, 24)
    feat_layers_l_step301 = reshape_and_normalize_feature(input_path_feat_l_step301, 24)
    feat_layers_l_step401 = reshape_and_normalize_feature(input_path_feat_l_step401, 24)
    feat_layers_l_step502 = reshape_and_normalize_feature(input_path_feat_l_step502, 24)
    feat_layers_l_step602 = reshape_and_normalize_feature(input_path_feat_l_step602, 24)
    feat_layers_l_step702 = reshape_and_normalize_feature(input_path_feat_l_step702, 24)
    feat_layers_l_step802 = reshape_and_normalize_feature(input_path_feat_l_step802, 24)
    feat_layers_l_step899 = reshape_and_normalize_feature(input_path_feat_l_step899, 24)

    # Create results folder if it doesn't exist
    if not os.path.exists(results_feature_norm):
        os.makedirs(results_feature_norm)

    feat_layers_s_list = [
        feat_layers_s_step0,
        feat_layers_s_step100,
        feat_layers_s_step201,
        feat_layers_s_step301,
        feat_layers_s_step401,
        feat_layers_s_step502,
        feat_layers_s_step602,
        feat_layers_s_step702,
        feat_layers_s_step802,
        feat_layers_s_step899
    ]
    feat_layers_s_all_steps = torch.stack(feat_layers_s_list, dim=0)

    feat_layers_b_list = [
        feat_layers_b_step0,
        feat_layers_b_step100,
        feat_layers_b_step201,
        feat_layers_b_step301,
        feat_layers_b_step401,
        feat_layers_b_step502,
        feat_layers_b_step602,
        feat_layers_b_step702,
        feat_layers_b_step802,
        feat_layers_b_step899
    ]
    feat_layers_b_all_steps = torch.stack(feat_layers_b_list, dim=0)

    feat_layers_l_list = [
        feat_layers_l_step0,
        feat_layers_l_step100,
        feat_layers_l_step201,
        feat_layers_l_step301,
        feat_layers_l_step401,
        feat_layers_l_step502,
        feat_layers_l_step602,
        feat_layers_l_step702,
        feat_layers_l_step802,
        feat_layers_l_step899
    ]
    feat_layers_l_all_steps = torch.stack(feat_layers_l_list, dim=0)

    print('feat_layers_s_all_steps.shape:', feat_layers_s_all_steps.shape)   # [STEPS, LAYERS, B, N, D]
    print('feat_layers_b_all_steps.shape:', feat_layers_b_all_steps.shape)
    print('feat_layers_l_all_steps.shape:', feat_layers_l_all_steps.shape)


    colors = {'Small': '#00adb8', 'Base': '#feb741', 'Large': '#aa2137'}
    # Plot feature norm along layers to each image and save
    for i in range(len(images)):
        plot_tensor_norms_along_models(
            feat_layers_s_all_steps[:, :, i, :, :], feat_layers_b_all_steps[:, :, i, :, :], feat_layers_l_all_steps[:, :, i, :, :],
            os.path.join(results_feature_norm, f'feature_norm_along_models_img_{i}'), colors
            )



# small_400k
input_path_feat_woreg_s_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_0_steps.pt'
input_path_feat_woreg_s_step100 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_100_steps.pt'
input_path_feat_woreg_s_step201 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_201_steps.pt'
input_path_feat_woreg_s_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_301_steps.pt'
input_path_feat_woreg_s_step401 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_401_steps.pt'
input_path_feat_woreg_s_step502 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_502_steps.pt'
input_path_feat_woreg_s_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_602_steps.pt'
input_path_feat_woreg_s_step702 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_702_steps.pt'
input_path_feat_woreg_s_step802 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_802_steps.pt'
input_path_feat_woreg_s_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_899_steps.pt'

# base_400k
input_path_feat_woreg_b_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_0_steps.pt'
input_path_feat_woreg_b_step100 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_100_steps.pt'
input_path_feat_woreg_b_step201 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_201_steps.pt'
input_path_feat_woreg_b_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_301_steps.pt'
input_path_feat_woreg_b_step401 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_401_steps.pt'
input_path_feat_woreg_b_step502 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_502_steps.pt'
input_path_feat_woreg_b_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_602_steps.pt'
input_path_feat_woreg_b_step702 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_702_steps.pt'
input_path_feat_woreg_b_step802 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_802_steps.pt'
input_path_feat_woreg_b_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_899_steps.pt'

# large_400k
input_path_feat_woreg_l_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_0_steps.pt'
input_path_feat_woreg_l_step100 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_100_steps.pt'
input_path_feat_woreg_l_step201 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_201_steps.pt'
input_path_feat_woreg_l_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_301_steps.pt'
input_path_feat_woreg_l_step401 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_401_steps.pt'
input_path_feat_woreg_l_step502 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_502_steps.pt'
input_path_feat_woreg_l_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_602_steps.pt'
input_path_feat_woreg_l_step702 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_702_steps.pt'
input_path_feat_woreg_l_step802 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_802_steps.pt'
input_path_feat_woreg_l_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_899_steps.pt'

results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_models_steps/woreg_s_b_l_400k'

visualize_attention_feature(
    input_path_feat_woreg_s_step0,
    input_path_feat_woreg_s_step100,
    input_path_feat_woreg_s_step201,
    input_path_feat_woreg_s_step301,
    input_path_feat_woreg_s_step401,
    input_path_feat_woreg_s_step502,
    input_path_feat_woreg_s_step602,
    input_path_feat_woreg_s_step702,
    input_path_feat_woreg_s_step802,
    input_path_feat_woreg_s_step899,
    input_path_feat_woreg_b_step0,
    input_path_feat_woreg_b_step100,
    input_path_feat_woreg_b_step201,
    input_path_feat_woreg_b_step301,
    input_path_feat_woreg_b_step401,
    input_path_feat_woreg_b_step502,
    input_path_feat_woreg_b_step602,
    input_path_feat_woreg_b_step702,
    input_path_feat_woreg_b_step802,
    input_path_feat_woreg_b_step899,
    input_path_feat_woreg_l_step0,
    input_path_feat_woreg_l_step100,
    input_path_feat_woreg_l_step201,
    input_path_feat_woreg_l_step301,
    input_path_feat_woreg_l_step401,
    input_path_feat_woreg_l_step502,
    input_path_feat_woreg_l_step602,
    input_path_feat_woreg_l_step702,
    input_path_feat_woreg_l_step802,
    input_path_feat_woreg_l_step899,
    results_feature_norm
)
