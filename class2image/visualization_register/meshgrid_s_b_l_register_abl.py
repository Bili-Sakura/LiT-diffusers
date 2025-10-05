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


def plot_selected_feature_3d_meshgrid(feat_layers_step0, feat_layers_step301, feat_layers_step602, feat_layers_step899, svg_dir):
    """
    Plots 3D surface of the absolute values of token features for selected layers and saves each plot in both SVG and PNG formats.

    Parameters:
    feat_layers_step0, feat_layers_step301, feat_layers_step602, feat_layers_step899 (Tensor):
        Tensors of shape [28, N, D] representing the feature layers at different steps.
    svg_dir (str): The target directory to save the result plots, filenames will use underscores instead of slashes.
    """

    # Define the selected layers (1-indexed to 0-indexed)
    selected_layers = [6, 11]

    # List of feature layers and corresponding labels
    feature_layers_list = [
        (feat_layers_step0, 'Step 0'),
        (feat_layers_step301, 'Step 301'),
        (feat_layers_step602, 'Step 602'),
        (feat_layers_step899, 'Step 899')
    ]

    # Loop through each feature set
    for feat_layers, step_label in feature_layers_list:
        if not isinstance(feat_layers, np.ndarray):
            feat_layers = feat_layers.cpu().detach().numpy()  # Convert tensor to numpy array

        num_layers, N, D = feat_layers.shape

        # Loop through selected layers
        for layer_index in selected_layers:
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection='3d')
            layer_data = feat_layers[layer_index]
            # layer_data = np.abs(feat_layers[layer_index])

            # Create grid for X, Y axes
            X, Y = np.meshgrid(range(N), range(D), indexing='ij')

            # Plotting the surface
            ax.plot_surface(X, Y, layer_data, cmap='coolwarm', antialiased=False, shade=True, linewidth=0.1, rstride=2, cstride=2)

            # Set labels for axes
            ax.set_xlabel('Token')
            ax.set_ylabel('Channel')
            ax.set_zlabel('Value')

            # Use subplots_adjust to minimize white space
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Adjust these values to fit your needs

            # Format the save path using underscores instead of slashes
            save_path_svg = f'{svg_dir}_{step_label}_Layer_{layer_index + 1}.svg'
            save_path_png = f'{svg_dir}_{step_label}_Layer_{layer_index + 1}.png'
            save_path_pdf = f'{svg_dir}_{step_label}_Layer_{layer_index + 1}.pdf'

            # Save the plot in SVG and PNG formats
            # plt.savefig(save_path_svg, format='svg')
            plt.savefig(save_path_png, format='png')
            plt.savefig(save_path_pdf, format='pdf')
            plt.close(fig)  # Close the plot to free up memory


def visualize_attention_feature(
    input_path_feat_woreg_b_step0,
    input_path_feat_woreg_b_step301,
    input_path_feat_woreg_b_step602,
    input_path_feat_woreg_b_step899,
    input_path_modu_woreg_b_step0,
    input_path_modu_woreg_b_step301,
    input_path_modu_woreg_b_step602,
    input_path_modu_woreg_b_step899,
    input_path_ln_woreg_b_step0,
    input_path_ln_woreg_b_step301,
    input_path_ln_woreg_b_step602,
    input_path_ln_woreg_b_step899,
    results_feature_norm,
    results_state_more_norm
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

    modu_layers_step0 = reshape_and_stack_feature(input_path_modu_woreg_b_step0, 12)   # [LAYERS, B, N, D]
    modu_layers_step301 = reshape_and_stack_feature(input_path_modu_woreg_b_step301, 12)
    modu_layers_step602 = reshape_and_stack_feature(input_path_modu_woreg_b_step602, 12)
    modu_layers_step899 = reshape_and_stack_feature(input_path_modu_woreg_b_step899, 12)

    ln_layers_step0 = reshape_and_stack_feature(input_path_ln_woreg_b_step0, 12)   # [LAYERS, B, N, D]
    ln_layers_step301 = reshape_and_stack_feature(input_path_ln_woreg_b_step301, 12)
    ln_layers_step602 = reshape_and_stack_feature(input_path_ln_woreg_b_step602, 12)
    ln_layers_step899 = reshape_and_stack_feature(input_path_ln_woreg_b_step899, 12)

    # Create results folder if it doesn't exist
    if not os.path.exists(results_feature_norm):
        os.makedirs(results_feature_norm)

    if not os.path.exists(results_state_more_norm):
        os.makedirs(results_state_more_norm)

    print('feat_layers_step0.shape:', feat_layers_step0.shape)
    print('feat_layers_step301.shape:', feat_layers_step301.shape)
    print('feat_layers_step602.shape:', feat_layers_step602.shape)
    print('feat_layers_step899.shape:', feat_layers_step899.shape)

    print('modu_layers_step0.shape:', modu_layers_step0.shape)
    print('modu_layers_step301.shape:', modu_layers_step301.shape)
    print('modu_layers_step602.shape:', modu_layers_step602.shape)
    print('modu_layers_step899.shape:', modu_layers_step899.shape)

    print('ln_layers_step0.shape:', ln_layers_step0.shape)
    print('ln_layers_step301.shape:', ln_layers_step301.shape)
    print('ln_layers_step602.shape:', ln_layers_step602.shape)
    print('ln_layers_step899.shape:', ln_layers_step899.shape)

    # Plot feature 3d meshgrid along layers to each image and save
    for i in range(4):
        plot_selected_feature_3d_meshgrid(
            feat_layers_step0[:, i, :, :], feat_layers_step301[:, i, :, :], feat_layers_step602[:, i, :, :], feat_layers_step899[:, i, :, :], 
            os.path.join(results_feature_norm, f'feature_3d_meshgrid_img_{i}')
            )

    for i in range(4):
        plot_selected_feature_3d_meshgrid(
            modu_layers_step0[:, i, :, :], modu_layers_step301[:, i, :, :], modu_layers_step602[:, i, :, :], modu_layers_step899[:, i, :, :], 
            os.path.join(results_state_more_norm, f'modulation_3d_meshgrid_img_{i}')
            )

    for i in range(4):
        plot_selected_feature_3d_meshgrid(
            ln_layers_step0[:, i, :, :], ln_layers_step301[:, i, :, :], ln_layers_step602[:, i, :, :], ln_layers_step899[:, i, :, :], 
            os.path.join(results_state_more_norm, f'layernorm_3d_meshgrid_img_{i}')
            )


# wreg12_b_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_b_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_b_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_b_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_b_400k/feat_list_899_steps.pt'
input_path_modu_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_b_400k/modu_list_0_steps.pt'
input_path_modu_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_b_400k/modu_list_301_steps.pt'
input_path_modu_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_b_400k/modu_list_602_steps.pt'
input_path_modu_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_b_400k/modu_list_899_steps.pt'
input_path_ln_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_b_400k/ln_list_0_steps.pt'
input_path_ln_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_b_400k/ln_list_301_steps.pt'
input_path_ln_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_b_400k/ln_list_602_steps.pt'
input_path_ln_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_b_400k/ln_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_meshgrid/wreg12_b_400k'
results_state_more_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_state_more/wreg12_b_400k'

visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    input_path_modu_step0,
    input_path_modu_step301,
    input_path_modu_step602,
    input_path_modu_step899,
    input_path_ln_step0,
    input_path_ln_step301,
    input_path_ln_step602,
    input_path_ln_step899,
    results_feature_norm,
    results_state_more_norm
)


# wreg12_s_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_s_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_s_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_s_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/wreg12_s_400k/feat_list_899_steps.pt'
input_path_modu_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_s_400k/modu_list_0_steps.pt'
input_path_modu_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_s_400k/modu_list_301_steps.pt'
input_path_modu_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_s_400k/modu_list_602_steps.pt'
input_path_modu_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/wreg12_s_400k/modu_list_899_steps.pt'
input_path_ln_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_s_400k/ln_list_0_steps.pt'
input_path_ln_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_s_400k/ln_list_301_steps.pt'
input_path_ln_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_s_400k/ln_list_602_steps.pt'
input_path_ln_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/wreg12_s_400k/ln_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_meshgrid/wreg12_s_400k'
results_state_more_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_state_more/wreg12_s_400k'

visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    input_path_modu_step0,
    input_path_modu_step301,
    input_path_modu_step602,
    input_path_modu_step899,
    input_path_ln_step0,
    input_path_ln_step301,
    input_path_ln_step602,
    input_path_ln_step899,
    results_feature_norm,
    results_state_more_norm
)


# woreg_b_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_b_400k/feat_list_899_steps.pt'
input_path_modu_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_b_400k/modu_list_0_steps.pt'
input_path_modu_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_b_400k/modu_list_301_steps.pt'
input_path_modu_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_b_400k/modu_list_602_steps.pt'
input_path_modu_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_b_400k/modu_list_899_steps.pt'
input_path_ln_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_b_400k/ln_list_0_steps.pt'
input_path_ln_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_b_400k/ln_list_301_steps.pt'
input_path_ln_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_b_400k/ln_list_602_steps.pt'
input_path_ln_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_b_400k/ln_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_meshgrid/woreg_b_400k'
results_state_more_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_state_more/woreg_b_400k'

visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    input_path_modu_step0,
    input_path_modu_step301,
    input_path_modu_step602,
    input_path_modu_step899,
    input_path_ln_step0,
    input_path_ln_step301,
    input_path_ln_step602,
    input_path_ln_step899,
    results_feature_norm,
    results_state_more_norm
)


# woreg_l_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_l_400k/feat_list_899_steps.pt'
input_path_modu_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_l_400k/modu_list_0_steps.pt'
input_path_modu_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_l_400k/modu_list_301_steps.pt'
input_path_modu_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_l_400k/modu_list_602_steps.pt'
input_path_modu_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_l_400k/modu_list_899_steps.pt'
input_path_ln_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_l_400k/ln_list_0_steps.pt'
input_path_ln_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_l_400k/ln_list_301_steps.pt'
input_path_ln_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_l_400k/ln_list_602_steps.pt'
input_path_ln_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_l_400k/ln_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_meshgrid/woreg_l_400k'
results_state_more_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_state_more/woreg_l_400k'

visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    input_path_modu_step0,
    input_path_modu_step301,
    input_path_modu_step602,
    input_path_modu_step899,
    input_path_ln_step0,
    input_path_ln_step301,
    input_path_ln_step602,
    input_path_ln_step899,
    results_feature_norm,
    results_state_more_norm
)


# woreg_s_400k
input_path_feat_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_0_steps.pt'
input_path_feat_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_301_steps.pt'
input_path_feat_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_602_steps.pt'
input_path_feat_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/feature/woreg_s_400k/feat_list_899_steps.pt'
input_path_modu_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_s_400k/modu_list_0_steps.pt'
input_path_modu_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_s_400k/modu_list_301_steps.pt'
input_path_modu_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_s_400k/modu_list_602_steps.pt'
input_path_modu_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/modulation/woreg_s_400k/modu_list_899_steps.pt'
input_path_ln_step0 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_s_400k/ln_list_0_steps.pt'
input_path_ln_step301 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_s_400k/ln_list_301_steps.pt'
input_path_ln_step602 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_s_400k/ln_list_602_steps.pt'
input_path_ln_step899 = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/layernorm/woreg_s_400k/ln_list_899_steps.pt'
results_feature_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_meshgrid/woreg_s_400k'
results_state_more_norm = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/token_norm_state_more/woreg_s_400k'

visualize_attention_feature(
    input_path_feat_step0,
    input_path_feat_step301,
    input_path_feat_step602,
    input_path_feat_step899,
    input_path_modu_step0,
    input_path_modu_step301,
    input_path_modu_step602,
    input_path_modu_step899,
    input_path_ln_step0,
    input_path_ln_step301,
    input_path_ln_step602,
    input_path_ln_step899,
    results_feature_norm,
    results_state_more_norm
)


