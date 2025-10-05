import torch
import numpy as np
import math
from scipy.linalg import dft
import matplotlib.pyplot as plt


def compute_similarity(x, y):
    s = torch.matmul(torch.transpose(x, -2, -1), y)   # [96, 64, 64]
    l1, l2 = torch.linalg.norm(x, ord=2, dim=-2), torch.linalg.norm(y, ord=2, dim=-2)   # [96, 64]
    l = l1[..., :, None] * l2[..., None, :]   # [96, 64, 64]
    N = s.shape[-1]
    s = torch.abs(s / l)   # [96, 64, 64]
    return s.mean().item()

def analyze_key_vectors_and_plot_separate(input_file):
    key_value_list = torch.load(input_file)

    print('len(key_value_list):', len(key_value_list))  # 12
    print('key_value_list[0].shape:', key_value_list[0].shape)   # [96, 64, 64]
    key_value_list_all = torch.stack(key_value_list)
    print('key_value_list_all.shape:', key_value_list_all.shape)   # [12, 96, 64, 64]
    
    # Extracting key vectors for each layer
    key_value_list_all_layers = [
        key_value_list_all[i,:,:] for i in range(key_value_list_all.shape[0])
    ]
    
    # Compute similarity for each layer and store in a list
    similarity_list = [
        compute_similarity(layer, layer) for layer in key_value_list_all_layers
    ]
    
    return similarity_list


def plot_similarity_comparison(similarity_list_baseline, similarity_list_kvregister, output_folder_path, step):
    # 确保两个列表长度相同
    min_length = min(len(similarity_list_baseline), len(similarity_list_kvregister))
    similarity_list_baseline = similarity_list_baseline[:min_length]
    similarity_list_kvregister = similarity_list_kvregister[:min_length]

    # 计算两个列表的均值
    mean_baseline = np.mean(similarity_list_baseline)
    mean_kvregister = np.mean(similarity_list_kvregister)

    # 设置图表大小
    plt.figure(figsize=(10, 6))

    # 绘制基线折线图
    plt.plot(range(min_length), similarity_list_baseline, 
             label='Baseline', color='#00AEBA', marker='o', linestyle='-', linewidth=2)
    
    # 绘制KVRegister折线图
    plt.plot(range(min_length), similarity_list_kvregister, 
             label='KV Register', color='#F7B443', marker='o', linestyle='-', linewidth=2)

    # 绘制基线均值的虚线
    plt.axhline(mean_baseline, color='#00AEBA', linestyle='--', linewidth=1, label='Baseline Mean')

    # 绘制KVRegister均值的虚线
    plt.axhline(mean_kvregister, color='#F7B443', linestyle='--', linewidth=1, label='KV Register Mean')

    # 绘制文字信息
    text_pos = 3.1
    if step == 899:
        text_pos = 2.8
    # plt.text(text_pos, mean_baseline + 0.009, f'mean', 
    #             color='#00AEBA', fontsize=12, ha='left', va='center')
    # plt.text(text_pos, mean_kvregister - 0.009, f'mean', 
    #             color='#F7B443', fontsize=12, ha='left', va='center')

    # 创建一个布尔数组，用于填充阴影区域
    # 当similarity_list_baseline的值大于或等于similarity_list_kvregister时，条件为True
    where_condition = np.array(similarity_list_baseline, dtype=bool) >= np.array(similarity_list_kvregister, dtype=bool)

    # 在两条折线之间添加浅灰色阴影，但仅在where_condition为True的区域
    plt.fill_between(range(min_length), similarity_list_baseline, similarity_list_kvregister,
                    where=where_condition, 
                    color='lightgrey', alpha=0.5, interpolate=True)  # 添加interpolate=True以确保阴影连续
    
    # 设置图例
    # plt.tight_layout()
    plt.legend(fontsize=12)

    # 设置标题和轴标签
    plt.xlabel('Layer Index', fontsize=12)
    plt.ylabel('Cosine Similarity', fontsize=12)

    # 设置坐标轴刻度字体大小
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)

    # 显示网格
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    # 保存图表为PDF和SVG格式
    plt.savefig(f'{output_folder_path}/cosine_similarity_steps{step}.pdf')
    plt.savefig(f'{output_folder_path}/cosine_similarity_steps{step}.png')
    plt.savefig(f'{output_folder_path}/cosine_similarity_steps{step}.svg')

    # 显示图表
    plt.show()


def plot_similarity_steps(similarity_list_steps, output_folder_path):
    # 确保所有列表长度相同
    lengths = [len(steps) for steps in similarity_list_steps]
    min_length = min(lengths)
    similarity_list_steps = [steps[:min_length] for steps in similarity_list_steps]

    # 创建渐变色
    colors = plt.cm.get_cmap('viridis', len(similarity_list_steps))
    color_list = [colors(i) for i in np.linspace(0, 1, len(similarity_list_steps))]
    color_list = ['#9edfe2', '#21bec7', '#008e97']  # 使用指定的颜色覆盖渐变色

    label_list = ['Baseline (Steps 100)', 'Baseline (Steps 502)', 'Baseline (Steps 899)']
    label_mean_list = ['Baseline Mean (Steps 100)', 'Baseline Mean (Steps 502)', 'Baseline Mean (Steps 899)']

    # 设置图表大小
    plt.figure(figsize=(10, 6))

    # 绘制每条折线图和均值虚线，并添加均值文本
    for i, similarity_list in enumerate(similarity_list_steps):
        plt.plot(range(min_length), similarity_list, 
                 label=label_list[i], color=color_list[i], marker='o', linestyle='-', linewidth=2)
        
        # 计算均值并绘制虚线
        mean_value = np.mean(similarity_list)
        plt.axhline(y=mean_value, color=color_list[i], linestyle='--', linewidth=1, label=label_mean_list[i])
        
        # 添加均值文本
        plt.text(8.6, mean_value - 0.023, f'mean', 
                 color=color_list[i], fontsize=12, ha='left', va='center')

    # 设置图例
    # plt.tight_layout()
    plt.legend(fontsize=12)

    # 设置标题和轴标签
    plt.xlabel('Layer Index', fontsize=12)
    plt.ylabel('Cosine Similarity', fontsize=12)

    # 设置坐标轴刻度字体大小
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)

    # 显示网格
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    # 保存图表
    plt.savefig(f'{output_folder_path}/cosine_similarity_all_steps.pdf')
    plt.savefig(f'{output_folder_path}/cosine_similarity_all_steps.png')
    plt.savefig(f'{output_folder_path}/cosine_similarity_all_steps.svg')

    # 显示图表
    plt.show()


output_folder_path = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/feat_div_analysis'


# steps_0
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_0_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_0_steps.pt'
similarity_list_baseline_steps0 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps0 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps0, similarity_list_kvregister_steps0, output_folder_path, step=0)


# steps_100
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_100_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_100_steps.pt'
similarity_list_baseline_steps100 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps100 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps100, similarity_list_kvregister_steps100, output_folder_path, step=100)


# steps_201
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_201_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_201_steps.pt'
similarity_list_baseline_steps201 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps201 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps201, similarity_list_kvregister_steps201, output_folder_path, step=201)


# steps_301
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_301_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_301_steps.pt'
similarity_list_baseline_steps301 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps301 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps301, similarity_list_kvregister_steps301, output_folder_path, step=301)


# steps_401
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_401_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_401_steps.pt'
similarity_list_baseline_steps401 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps401 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps401, similarity_list_kvregister_steps401, output_folder_path, step=401)


# steps_502
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_502_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_502_steps.pt'
similarity_list_baseline_steps502 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps502 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps502, similarity_list_kvregister_steps502, output_folder_path, step=502)


# steps_602
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_602_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_602_steps.pt'
similarity_list_baseline_steps602 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps602 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps602, similarity_list_kvregister_steps602, output_folder_path, step=602)


# steps_702
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_702_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_702_steps.pt'
similarity_list_baseline_steps702 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps702 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps702, similarity_list_kvregister_steps702, output_folder_path, step=702)


# steps_802
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_802_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_802_steps.pt'
similarity_list_baseline_steps802 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps802 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps802, similarity_list_kvregister_steps802, output_folder_path, step=802)


# steps_899
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_899_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_899_steps.pt'
similarity_list_baseline_steps899 = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
similarity_list_kvregister_steps899 = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)
plot_similarity_comparison(similarity_list_baseline_steps899, similarity_list_kvregister_steps899, output_folder_path, step=899)



plot_similarity_steps([
    similarity_list_baseline_steps100, similarity_list_baseline_steps502, 
    similarity_list_baseline_steps899
], output_folder_path)