import torch
import numpy as np
import math
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import os
import re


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

def apply_heat_map(image, heat_map):
    """
    Add heat_map to image。

    Params:
    image (numpy.ndarray): The input image.
    heat_map (torch.Tensor): Heatmap tensor, shape: [h, w]。

    Return:
    numpy.ndarray: images with heatmap added.
    """
    heat_map = heat_map.cpu().numpy()
    heat_map = cv2.normalize(heat_map, None, 0, 255, cv2.NORM_MINMAX)
    heat_map_colored = cv2.applyColorMap(heat_map.astype(np.uint8), cv2.COLORMAP_JET)
    # heat_map_colored = cv2.resize(heat_map_colored, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    heat_map_colored = cv2.resize(heat_map_colored, (image.shape[1], image.shape[0]))
    overlay = cv2.addWeighted(image, 0.6, heat_map_colored, 0.4, 0)
    return overlay

def save_as_svg(image, path, dpi=300):
    """
    Save image as .svg file with RGB color space and specified DPI.

    Params:
    image (numpy.ndarray): The input image in RGB format.
    path (str): The path to save the .svg file.
    dpi (int): The DPI for the SVG file, default is 300.
    """
    # Ensure the image is in RGB format
    if image.ndim == 3 and image.shape[2] == 3:
        if image.dtype == np.uint8:
            image = image[..., ::-1]  # Convert from BGR to RGB if necessary
    else:
        raise ValueError("Image must be a 3-channel numpy array with dtype uint8.")

    # Create a figure with the same size as the image and save it
    fig, ax = plt.subplots()
    ax.imshow(image, origin='upper')
    ax.axis('off')  # Turn off axis

    try:
        plt.savefig(path, format='svg', dpi=dpi, bbox_inches='tight', pad_inches=0)
    except Exception as e:
        print(f"An error occurred while saving the SVG file: {e}")
    finally:
        plt.close(fig)


def visualize_attention(input_path_softmax_xl, results_folder):
    # Load images
    images_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/images/woreg_xl'
    images = load_images_from_folder(images_folder)
    print('len(images):', len(images))
    print('images[0].shape:', images[0].shape)
    
    # Load and process attention data
    attn_layer_1, attn_layer_7, attn_layer_14, attn_layer_21, attn_layer_28 = reshape_and_normalize_attention(input_path_softmax_xl)

    # Create results folder if it doesn't exist
    if not os.path.exists(results_folder):
        os.makedirs(results_folder)

    # Apply heat map to each image and save
    for i in range(len(images)):
        # image = cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)
        # layer 1
        heat_map_layer1 = attn_layer_1[i, :, :]
        result_image = apply_heat_map(images[i], heat_map_layer1)
        cv2.imwrite(os.path.join(results_folder, f'heatmap_{i}_layer_1.png'), result_image)
        save_as_svg(result_image, os.path.join(results_folder, f'heatmap_{i}_layer_1.svg'))
        # layer 7
        heat_map_layer7 = attn_layer_7[i, :, :]
        result_image = apply_heat_map(images[i], heat_map_layer7)
        cv2.imwrite(os.path.join(results_folder, f'heatmap_{i}_layer_7.png'), result_image)
        save_as_svg(result_image, os.path.join(results_folder, f'heatmap_{i}_layer_7.svg'))
        # layer 14
        heat_map_layer14 = attn_layer_14[i, :, :]
        result_image = apply_heat_map(images[i], heat_map_layer14)
        cv2.imwrite(os.path.join(results_folder, f'heatmap_{i}_layer_14.png'), result_image)
        save_as_svg(result_image, os.path.join(results_folder, f'heatmap_{i}_layer_14.svg'))
        # layer 21
        heat_map_layer21 = attn_layer_21[i, :, :]
        result_image = apply_heat_map(images[i], heat_map_layer21)
        cv2.imwrite(os.path.join(results_folder, f'heatmap_{i}_layer_21.png'), result_image)
        save_as_svg(result_image, os.path.join(results_folder, f'heatmap_{i}_layer_21.svg'))
        # layer 28
        heat_map_layer28 = attn_layer_28[i, :, :]
        result_image = apply_heat_map(images[i], heat_map_layer28)
        cv2.imwrite(os.path.join(results_folder, f'heatmap_{i}_layer_28.png'), result_image)
        save_as_svg(result_image, os.path.join(results_folder, f'heatmap_{i}_layer_28.svg'))



# steps_0
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_0_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_pixel/woreg_xl/steps_0/bilinear'
visualize_attention(input_path_softmax_xl, results_folder)

# steps_301
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_301_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_pixel/woreg_xl/steps_301/bilinear'
visualize_attention(input_path_softmax_xl, results_folder)

# steps_602
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_602_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_pixel/woreg_xl/steps_602/bilinear'
visualize_attention(input_path_softmax_xl, results_folder)

# steps_899
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/attention/woreg_xl/attn_list_899_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_register/heatmaps_pixel/woreg_xl/steps_899/bilinear'
visualize_attention(input_path_softmax_xl, results_folder)
