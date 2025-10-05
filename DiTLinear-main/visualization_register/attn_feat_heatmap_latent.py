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

def reshape_and_normalize_attention(input_file):
    attn_list = torch.load(input_file)

    print('len(attn_list):', len(attn_list))   # LAYERS
    print('attn_list[0].shape:', attn_list[0].shape)   # [B, H, N, N]
    B, H, N, N = attn_list[0].shape
    H = W = int(math.sqrt(N))
    attn_list = torch.stack(attn_list)
    print('attn_list.shape:', attn_list.shape)   # [LAYERS, B, H, N, N]
    attention_avg = attn_list.mean(dim=[2, 3])
    print('attention_avg.shape:', attention_avg.shape)   # [LAYERS, B, N]

    # visualize layer 1
    attn_layer_1 = attention_avg[0,:,:].reshape(B, H, W)   # [B, H, W] 
    attn_layer_1 = attn_layer_1 / attn_layer_1.max()   # [B, H, W]
    # visualize layer 7
    attn_layer_7 = attention_avg[6,:,:].reshape(B, H, W)   # [B, H, W] 
    attn_layer_7 = attn_layer_7 / attn_layer_7.max()   # [B, H, W]
    # visualize layer 14
    attn_layer_14 = attention_avg[13,:,:].reshape(B, H, W)   # [B, H, W] 
    attn_layer_14 = attn_layer_14 / attn_layer_14.max()   # [B, H, W]
    # visualize layer 21
    attn_layer_21 = attention_avg[20,:,:].reshape(B, H, W)   # [B, H, W] 
    attn_layer_21 = attn_layer_21 / attn_layer_21.max()   # [B, H, W]
    # visualize layer 28
    attn_layer_28 = attention_avg[27,:,:].reshape(B, H, W)   # [B, H, W] 
    attn_layer_28 = attn_layer_28 / attn_layer_28.max()   # [B, H, W]

    return attn_layer_1, attn_layer_7, attn_layer_14, attn_layer_21, attn_layer_28

def reshape_and_normalize_feature(input_file):
    feat_list = torch.load(input_file)

    print('len(feat_list):', len(feat_list))   # LAYERS
    print('feat_list[0].shape:', feat_list[0].shape)   # [B, N, D]
    feat_list = torch.stack(feat_list)
    print('feat_list.shape:', feat_list.shape)   # [LAYERS, B, N, D]

    # visualize layer 1
    feat_layer_1 = feat_list[0,:,:,:]   # [B, N, D] 
    # feat_layer_1 = feat_layer_1 / feat_layer_1.max()   # [B, N, D]
    # visualize layer 7
    feat_layer_7 = feat_list[6,:,:,:]   # [B, N, D] 
    # feat_layer_7 = feat_layer_7 / feat_layer_7.max()   # [B, N, D]
    # visualize layer 14
    feat_layer_14 = feat_list[13,:,:,:]   # [B, N, D] 
    # feat_layer_14 = feat_layer_14 / feat_layer_14.max()   # [B, N, D]
    # visualize layer 21
    feat_layer_21 = feat_list[20,:,:,:]   # [B, N, D] 
    # feat_layer_21 = feat_layer_21 / feat_layer_21.max()   # [B, N, D]
    # visualize layer 28
    feat_layer_28 = feat_list[27,:,:,:]   # [B, N, D] 
    # feat_layer_28 = feat_layer_28 / feat_layer_28.max()   # [B, N, D]

    return feat_layer_1, feat_layer_7, feat_layer_14, feat_layer_21, feat_layer_28


def visualize_heatmap(tensor, filename='heatmap.png'):
    
    if len(tensor.shape) != 2 or tensor.shape[0] != tensor.shape[1]:
        raise ValueError("tensor must be N*N shape")
    tensor = tensor.cpu().numpy()
    fig, ax = plt.subplots()
    cax = ax.matshow(tensor, cmap='coolwarm')  # 你可以选择不同的颜色映射
    # fig.colorbar(cax)
    plt.savefig(f'{filename}.svg', format='svg')
    plt.savefig(f'{filename}.png', format='png')
    plt.show()

def plot_density(feat_layer1, feat_layer7, feat_layer14, feat_layer21, feat_layer28, save_path, colors=None):
    """
    Generate and save individual density plots for given feature layers with L2 norms of tokens on the x-axis.

    Parameters:
    feat_layer1, feat_layer7, feat_layer14, feat_layer21, feat_layer28: torch.Tensor
        Feature layers to be visualized, each of shape [N, D].
    save_path: str
        Base path to save the plots (without extension).
    colors: dict (optional)
        Dictionary of colors for each layer. Keys should be the layer numbers (1, 7, 14, 21, 28) and values should be color strings.
    """
    # Create a dictionary of feature layers
    data = {
        1: feat_layer1,
        7: feat_layer7,
        14: feat_layer14,
        21: feat_layer21,
        28: feat_layer28
    }

    # Default colors if none provided
    if colors is None:
        colors = {
            1: '#FEBE54',
            7: '#FEBE54',
            14: '#FEBE54',
            21: '#FEBE54',
            28: '#FEBE54'
        }

    # Calculate L2 norms for each token
    data_norms = {key: torch.norm(value, dim=1).cpu().numpy() for key, value in data.items()}

    # Plot and save each layer's density plot individually
    for layer, norms in data_norms.items():
        # Compute density
        density = gaussian_kde(norms)
        xs = np.linspace(min(norms), max(norms), 2000)

        # Create plot
        plt.figure(figsize=(5, 5))
        plt.fill_between(xs, density(xs), color=colors.get(layer, 'blue'), alpha=0.7)
        plt.yscale('log')
        plt.xlabel('L2 Norm of Tokens', fontsize=14)
        plt.ylabel('Density', fontsize=14)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)

        # Save plot
        plt.tight_layout()
        plt.savefig(f'{save_path}_layer{layer}.svg')
        plt.savefig(f'{save_path}_layer{layer}.png')
        plt.close()


def visualize_attention_feature(input_path_attn_woreg_xl, input_path_feat_woreg_xl, results_latent, results_density):
    # Load images
    images_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'
    images = load_images_from_folder(images_folder)
    print('len(images):', len(images))
    print('images[0].shape:', images[0].shape)
    
    # Load and process attention data
    attn_layer_1, attn_layer_7, attn_layer_14, attn_layer_21, attn_layer_28 = reshape_and_normalize_attention(input_path_attn_woreg_xl)

    # Load and process feature data
    feat_layer_1, feat_layer_7, feat_layer_14, feat_layer_21, feat_layer_28 = reshape_and_normalize_feature(input_path_feat_woreg_xl)

    # Create results folder if it doesn't exist
    if not os.path.exists(results_latent):
        os.makedirs(results_latent)
    if not os.path.exists(results_density):
        os.makedirs(results_density)

    # Apply heat map to each image and save
    for i in range(len(images)):
        # layer 1
        attn_layer1 = attn_layer_1[i, :, :]
        feat_layer1 = feat_layer_1[i, :, :]
        visualize_heatmap(attn_layer1, os.path.join(results_latent, f'attnmap_{i}_layer_1'))
        # layer 7
        attn_layer7 = attn_layer_7[i, :, :]
        feat_layer7 = feat_layer_7[i, :, :]
        visualize_heatmap(attn_layer7, os.path.join(results_latent, f'attnmap_{i}_layer_7'))
        # layer 14
        attn_layer14 = attn_layer_14[i, :, :]
        feat_layer14 = feat_layer_14[i, :, :]
        visualize_heatmap(attn_layer14, os.path.join(results_latent, f'attnmap_{i}_layer_14'))
        # layer 21
        attn_layer21 = attn_layer_21[i, :, :]
        feat_layer21 = feat_layer_21[i, :, :]
        visualize_heatmap(attn_layer21, os.path.join(results_latent, f'attnmap_{i}_layer_21'))
        # layer 28
        attn_layer28 = attn_layer_28[i, :, :]
        feat_layer28 = feat_layer_28[i, :, :]
        visualize_heatmap(attn_layer28, os.path.join(results_latent, f'attnmap_{i}_layer_28'))
        # density-norm plot
        plot_density(feat_layer1, feat_layer7, feat_layer14, feat_layer21, feat_layer28, os.path.join(results_density, f'density_norm_{i}'))
        


# steps_0
input_path_attn_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_0_steps.pt'
input_path_feat_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_0_steps.pt'
results_latent = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_latent/woreg_xl/steps_0'
results_density = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/density_norm/woreg_xl/steps_0'
visualize_attention_feature(input_path_attn_woreg_xl, input_path_feat_woreg_xl, results_latent, results_density)

# steps_301
input_path_attn_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_301_steps.pt'
input_path_feat_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_301_steps.pt'
results_latent = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_latent/woreg_xl/steps_301'
results_density = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/density_norm/woreg_xl/steps_301'
visualize_attention_feature(input_path_attn_woreg_xl, input_path_feat_woreg_xl, results_latent, results_density)

# steps_602
input_path_attn_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_602_steps.pt'
input_path_feat_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_602_steps.pt'
results_latent = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_latent/woreg_xl/steps_602'
results_density = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/density_norm/woreg_xl/steps_602'
visualize_attention_feature(input_path_attn_woreg_xl, input_path_feat_woreg_xl, results_latent, results_density)

# steps_899
input_path_attn_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_899_steps.pt'
input_path_feat_woreg_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_xl/feat_list_899_steps.pt'
results_latent = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_latent/woreg_xl/steps_899'
results_density = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/density_norm/woreg_xl/steps_899'
visualize_attention_feature(input_path_attn_woreg_xl, input_path_feat_woreg_xl, results_latent, results_density)