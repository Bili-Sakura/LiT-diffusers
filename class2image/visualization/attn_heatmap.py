import torch
import numpy as np
import math
import matplotlib.pyplot as plt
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
    # visualize layer 14
    attn_layer_14 = attention_avg[13,:,:].reshape(B, H, W)   # [B, H, W] 
    attn_layer_14 = attn_layer_14 / attn_layer_14.max()   # [B, H, W]
    # visualize layer 28
    attn_layer_28 = attention_avg[27,:,:].reshape(B, H, W)   # [B, H, W] 
    attn_layer_28 = attn_layer_28 / attn_layer_28.max()   # [B, H, W]

    return attn_layer_1, attn_layer_14, attn_layer_28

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
    heat_map_colored = cv2.resize(heat_map_colored, (image.shape[1], image.shape[0]))
    overlay = cv2.addWeighted(image, 0.6, heat_map_colored, 0.4, 0)
    return overlay


def visualize_attention(input_path_softmax_xl, results_folder):
    # Load images
    images_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/images/softmax_xl'
    images = load_images_from_folder(images_folder)
    print('len(images):', len(images))
    print('images[0].shape:', images[0].shape)
    
    # Load and process attention data
    attn_layer_1, attn_layer_14, attn_layer_28 = reshape_and_normalize_attention(input_path_softmax_xl)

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
        # layer 14
        heat_map_layer14 = attn_layer_14[i, :, :]
        result_image = apply_heat_map(images[i], heat_map_layer14)
        cv2.imwrite(os.path.join(results_folder, f'heatmap_{i}_layer_14.png'), result_image)
        # layer 28
        heat_map_layer28 = attn_layer_28[i, :, :]
        result_image = apply_heat_map(images[i], heat_map_layer28)
        cv2.imwrite(os.path.join(results_folder, f'heatmap_{i}_layer_28.png'), result_image)



# steps_0
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/attn_list/softmax_xl/attn_list_0_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/heatmaps/softmax_xl/steps_0'
visualize_attention(input_path_softmax_xl, results_folder)

# steps_301
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/attn_list/softmax_xl/attn_list_301_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/heatmaps/softmax_xl/steps_301'
visualize_attention(input_path_softmax_xl, results_folder)

# steps_602
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/attn_list/softmax_xl/attn_list_602_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/heatmaps/softmax_xl/steps_602'
visualize_attention(input_path_softmax_xl, results_folder)

# steps_899
input_path_softmax_xl = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/attn_list/softmax_xl/attn_list_899_steps.pt'
results_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/attention/heatmaps/softmax_xl/steps_899'
visualize_attention(input_path_softmax_xl, results_folder)
