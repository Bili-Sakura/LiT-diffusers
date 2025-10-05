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

def reshape_and_normalize_feature(input_file):
    feat_list = torch.load(input_file)

    print('len(feat_list):', len(feat_list))   # LAYERS
    print('feat_list[0].shape:', feat_list[0].shape)   # [B, N, D]
    feat_list = torch.stack(feat_list)
    print('feat_list.shape:', feat_list.shape)   # [LAYERS, B, N, D]
    feat_layers = torch.stack([feat_list[i,:,:,:] for i in range(28)])

    return feat_layers

def plot_feature_norm_multiple_layers(feat_layers_step0, feat_layers_step301, feat_layers_step602, feat_layers_step899, svg_path):
    """
    Plots the L2 norm of token features across layers for multiple sets of features and saves the plot in PNG and SVG formats.

    Parameters:
    feat_layers_step0, feat_layers_step301, feat_layers_step602, feat_layers_step899 (numpy.ndarray): 
        Tensors of shape [28, N, D] representing the feature layers at different steps.
    svg_path (str): The target directory to save the result plots.
    """

    # List of feature layers and corresponding labels
    feature_layers_list = [
        (feat_layers_step0, 'Step 0', '#ff4444'),
        (feat_layers_step301, 'Step 301', '#fca84b'),
        (feat_layers_step602, 'Step 602', '#84b071'),
        (feat_layers_step899, 'Step 899', '#528ef9')
    ]

    plt.figure()

    for feat_layers, label, color in feature_layers_list:
        # Ensure feat_layers is on the CPU and convert to numpy array if necessary
        if not isinstance(feat_layers, np.ndarray):
            feat_layers = feat_layers.cpu().numpy()

        # Get the dimensions
        num_layers, N, D = feat_layers.shape

        # Compute the L2 norm for each layer
        l2_norms = []
        for i in range(num_layers):
            # Compute the L2 norm for the i-th layer by averaging over N dimension
            layer_tensor = feat_layers[i]  # [N, D]
            avg_tensor = np.mean(layer_tensor, axis=0)  # [D]
            l2_norm = np.linalg.norm(avg_tensor, ord=2)
            l2_norms.append(l2_norm)

        # Plot the line chart for the current feature layers
        plt.plot(range(num_layers), l2_norms, marker='.', color=color, label=label)

    plt.xlabel('Layer Index')
    plt.ylabel('L2 Norm')
    plt.legend()

    # Save the plot as PNG
    plt.savefig(f'{svg_path}.png', format='png')

    # Save the plot as SVG
    plt.savefig(f'{svg_path}.svg', format='svg')

    # Close the plot
    plt.close()

def plot_feature_norm_across_steps(feat_layers_step0, feat_layers_step100, feat_layers_step201, feat_layers_step301, feat_layers_step401, feat_layers_step502, feat_layers_step602, feat_layers_step702, feat_layers_step802, feat_layers_step899, svg_path):
    """
    Plots the L2 norm of token features across different time steps for specific layers and saves the plot in PNG and SVG formats.

    Parameters:
    feat_layers_step0, feat_layers_step100, feat_layers_step201, feat_layers_step301, feat_layers_step401, 
    feat_layers_step502, feat_layers_step602, feat_layers_step702, feat_layers_step802, feat_layers_step899 
    (numpy.ndarray): Tensors of shape [28, N, D] representing the feature layers at different steps.
    svg_path (str): The target directory to save the result plots.
    """

    # List of feature layers and corresponding time steps
    feature_layers_list = [
        (feat_layers_step0, 0),
        (feat_layers_step100, 100),
        (feat_layers_step201, 201),
        (feat_layers_step301, 301),
        (feat_layers_step401, 401),
        (feat_layers_step502, 502),
        (feat_layers_step602, 602),
        (feat_layers_step702, 702),
        (feat_layers_step802, 802),
        (feat_layers_step899, 899)
    ]

    # Specific layers to plot
    layers_to_plot = [0, 6, 20, 27]  # Corresponding to layers 1, 7, 21, 28
    layer_labels = ['Layer 1', 'Layer 7', 'Layer 21', 'Layer 28']
    colors = ['#528ef9', '#84b071', '#fca84b', '#ff4444']

    plt.figure()

    for layer_index, label, color in zip(layers_to_plot, layer_labels, colors):
        l2_norms = []
        time_steps = []

        for feat_layers, time_step in feature_layers_list:
            # Ensure feat_layers is on the CPU and convert to numpy array if necessary
            if not isinstance(feat_layers, np.ndarray):
                feat_layers = feat_layers.cpu().numpy()

            # Get the dimensions
            num_layers, N, D = feat_layers.shape

            # Compute the L2 norm for the specific layer
            layer_tensor = feat_layers[layer_index]  # [N, D]
            avg_tensor = np.mean(layer_tensor, axis=0)  # [D]
            l2_norm = np.linalg.norm(avg_tensor, ord=2)
            l2_norms.append(l2_norm)
            time_steps.append(time_step)

        # Plot the line chart for the current layer
        plt.plot(time_steps, l2_norms, marker='.', color=color, label=label)

    plt.xlabel('Diffusion Steps')
    plt.ylabel('L2 Norm')
    plt.legend()

    # Save the plot as PNG
    plt.savefig(f'{svg_path}.png', format='png')

    # Save the plot as SVG
    plt.savefig(f'{svg_path}.svg', format='svg')

    # Close the plot
    plt.close()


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
    results_feature_norm
):
    # Load images
    images_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'
    images = load_images_from_folder(images_folder)
    print('len(images):', len(images))
    print('images[0].shape:', images[0].shape)

    # Load and process feature data
    feat_layers_step0 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step0)   # [LAYERS, B, N, D]
    feat_layers_step100 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step100)
    feat_layers_step201 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step201)
    feat_layers_step301 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step301)
    feat_layers_step401 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step401)
    feat_layers_step502 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step502)
    feat_layers_step602 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step602)
    feat_layers_step702 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step702)
    feat_layers_step802 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step802)
    feat_layers_step899 = reshape_and_normalize_feature(input_path_feat_woreg_xl_step899)

    # Create results folder if it doesn't exist
    if not os.path.exists(results_feature_norm):
        os.makedirs(results_feature_norm)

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

    # Plot feature norm along layers to each image and save
    for i in range(len(images)):
        plot_feature_norm_multiple_layers(
            feat_layers_step0[:, i, :, :], feat_layers_step301[:, i, :, :], feat_layers_step602[:, i, :, :], feat_layers_step899[:, i, :, :], 
            os.path.join(results_feature_norm, f'feature_norm_multiple_layers_img_{i}')
            )
        
    # Plot feature norm along diffusion steps to each image and save
    for i in range(len(images)):
        plot_feature_norm_across_steps(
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
            os.path.join(results_feature_norm, f'feature_norm_multiple_steps_img_{i}')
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
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_layers_steps/woreg_xl'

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
    results_feature_norm
)


