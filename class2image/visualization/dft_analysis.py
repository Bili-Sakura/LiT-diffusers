import torch
import numpy as np
import math
from scipy.linalg import dft
import matplotlib.pyplot as plt

def process_and_save_spectrum(key_value_matrix):
    n = key_value_matrix.shape[0]
    F = dft(n, scale='sqrtn')
    spectrum = F @ key_value_matrix @ F.T
    spectrum_norm = np.linalg.norm(spectrum, ord=2, axis=1)
    spectrum_combined = np.concatenate([
        spectrum_norm[-math.floor(n/2):],
        spectrum_norm[0:1],
        spectrum_norm[1:math.floor(n/2)]
    ])
    return spectrum_combined

def analyze_key_vectors_and_plot_separate(input_file):
    key_value_list = torch.load(input_file)

    print('len(key_value_list):', len(key_value_list))
    print('key_value_list[0].shape:', key_value_list[0].shape)
    key_value_list_mean = torch.mean(torch.stack(key_value_list), dim=1)
    print('key_value_list_mean.shape:', key_value_list_mean.shape)
    
    key_value_list_mean_layer1 = key_value_list_mean[0,:,:].cpu().numpy()
    key_value_list_mean_layer2 = key_value_list_mean[1,:,:].cpu().numpy()
    key_value_list_mean_layer3 = key_value_list_mean[2,:,:].cpu().numpy()
    key_value_list_mean_layer4 = key_value_list_mean[3,:,:].cpu().numpy()
    key_value_list_mean_layer5 = key_value_list_mean[4,:,:].cpu().numpy()
    key_value_list_mean_layer6 = key_value_list_mean[5,:,:].cpu().numpy()
    key_value_list_mean_layer7 = key_value_list_mean[6,:,:].cpu().numpy()
    key_value_list_mean_layer8 = key_value_list_mean[7,:,:].cpu().numpy()
    key_value_list_mean_layer9 = key_value_list_mean[8,:,:].cpu().numpy()
    key_value_list_mean_layer10 = key_value_list_mean[9,:,:].cpu().numpy()
    key_value_list_mean_layer11 = key_value_list_mean[10,:,:].cpu().numpy()
    key_value_list_mean_layer12 = key_value_list_mean[11,:,:].cpu().numpy()
    
    spectrum_layer1 = process_and_save_spectrum(key_value_list_mean_layer1)
    spectrum_layer2 = process_and_save_spectrum(key_value_list_mean_layer2)
    spectrum_layer3 = process_and_save_spectrum(key_value_list_mean_layer3)
    spectrum_layer4 = process_and_save_spectrum(key_value_list_mean_layer4)
    spectrum_layer5 = process_and_save_spectrum(key_value_list_mean_layer5)
    spectrum_layer6 = process_and_save_spectrum(key_value_list_mean_layer6)
    spectrum_layer7 = process_and_save_spectrum(key_value_list_mean_layer7)
    spectrum_layer8 = process_and_save_spectrum(key_value_list_mean_layer8)
    spectrum_layer9 = process_and_save_spectrum(key_value_list_mean_layer9)
    spectrum_layer10 = process_and_save_spectrum(key_value_list_mean_layer10)
    spectrum_layer11 = process_and_save_spectrum(key_value_list_mean_layer11)
    spectrum_layer12 = process_and_save_spectrum(key_value_list_mean_layer12)
    
    return spectrum_layer1, spectrum_layer2, spectrum_layer3, spectrum_layer4, spectrum_layer5, spectrum_layer6, spectrum_layer7, spectrum_layer8, spectrum_layer9, spectrum_layer10, spectrum_layer11, spectrum_layer12

# -----------------------   Baseline Steps0   -----------------------

def plot_frequency_response(*args, output_folder_path):
    """
    绘制并保存频率响应图。
    
    参数:
    *args: 一个包含24个数据数组的元组，前12个是基线数据，后12个是KV寄存器数据。
    output_folder_path: 输出文件夹的路径，用于保存图表。
    """
    # 解包参数，前12个是基线数据，后12个是KV寄存器数据
    baseline_data = args[:12]
    kvregister_data = args[12:]
    
    # 为每一层绘制图表并保存
    for i in range(1, 13):
        # 创建图形
        plt.figure(figsize=(6, 4))
        # 绘制基线和KV寄存器数据
        plt.plot(baseline_data[i-1], label='Baseline', color='#0071BC')
        plt.plot(kvregister_data[i-1], label='KV Register', color='#EB9B78')
        # 设置轴标签和刻度大小
        plt.xlabel('Frequency', fontsize=8)
        plt.ylabel('Magnitude', fontsize=8)
        plt.xticks(fontsize=8)
        plt.yticks(fontsize=8)
        # 设置图例和紧凑布局
        plt.legend()
        plt.tight_layout()
        # 保存图表为PDF和SVG格式
        plt.savefig(f'{output_folder_path}/layer{i}_spectrum.pdf')
        plt.savefig(f'{output_folder_path}/layer{i}_spectrum.svg')
    
    # 关闭图形
    plt.close()


# steps_0
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_0_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_0_steps.pt'
output_folder_path = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/dft_analysis/steps_0'

s_layer1_baseline, s_layer2_baseline, s_layer3_baseline, s_layer4_baseline, s_layer5_baseline, s_layer6_baseline, s_layer7_baseline, s_layer8_baseline, s_layer9_baseline, s_layer10_baseline, s_layer11_baseline, s_layer12_baseline = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
s_layer1_kvregister, s_layer2_kvregister, s_layer3_kvregister, s_layer4_kvregister, s_layer5_kvregister, s_layer6_kvregister, s_layer7_kvregister, s_layer8_kvregister, s_layer9_kvregister, s_layer10_kvregister, s_layer11_kvregister, s_layer12_kvregister = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)

plot_frequency_response(s_layer1_baseline, s_layer2_baseline, s_layer3_baseline, s_layer4_baseline, s_layer5_baseline, s_layer6_baseline, s_layer7_baseline, s_layer8_baseline, s_layer9_baseline, s_layer10_baseline, s_layer11_baseline, s_layer12_baseline, s_layer1_kvregister, s_layer2_kvregister, s_layer3_kvregister, s_layer4_kvregister, s_layer5_kvregister, s_layer6_kvregister, s_layer7_kvregister, s_layer8_kvregister, s_layer9_kvregister, s_layer10_kvregister, s_layer11_kvregister, s_layer12_kvregister, output_folder_path=output_folder_path)


# steps_502
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_502_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_502_steps.pt'
output_folder_path = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/dft_analysis/steps_502'

s_layer1_baseline, s_layer2_baseline, s_layer3_baseline, s_layer4_baseline, s_layer5_baseline, s_layer6_baseline, s_layer7_baseline, s_layer8_baseline, s_layer9_baseline, s_layer10_baseline, s_layer11_baseline, s_layer12_baseline = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
s_layer1_kvregister, s_layer2_kvregister, s_layer3_kvregister, s_layer4_kvregister, s_layer5_kvregister, s_layer6_kvregister, s_layer7_kvregister, s_layer8_kvregister, s_layer9_kvregister, s_layer10_kvregister, s_layer11_kvregister, s_layer12_kvregister = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)

plot_frequency_response(s_layer1_baseline, s_layer2_baseline, s_layer3_baseline, s_layer4_baseline, s_layer5_baseline, s_layer6_baseline, s_layer7_baseline, s_layer8_baseline, s_layer9_baseline, s_layer10_baseline, s_layer11_baseline, s_layer12_baseline, s_layer1_kvregister, s_layer2_kvregister, s_layer3_kvregister, s_layer4_kvregister, s_layer5_kvregister, s_layer6_kvregister, s_layer7_kvregister, s_layer8_kvregister, s_layer9_kvregister, s_layer10_kvregister, s_layer11_kvregister, s_layer12_kvregister, output_folder_path=output_folder_path)


# steps_899
input_file_path_baseline = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_899_steps.pt'
input_file_path_kvregister = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_899_steps.pt'
output_folder_path = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/dft_analysis/steps_899'

s_layer1_baseline, s_layer2_baseline, s_layer3_baseline, s_layer4_baseline, s_layer5_baseline, s_layer6_baseline, s_layer7_baseline, s_layer8_baseline, s_layer9_baseline, s_layer10_baseline, s_layer11_baseline, s_layer12_baseline = analyze_key_vectors_and_plot_separate(input_file_path_baseline)
s_layer1_kvregister, s_layer2_kvregister, s_layer3_kvregister, s_layer4_kvregister, s_layer5_kvregister, s_layer6_kvregister, s_layer7_kvregister, s_layer8_kvregister, s_layer9_kvregister, s_layer10_kvregister, s_layer11_kvregister, s_layer12_kvregister = analyze_key_vectors_and_plot_separate(input_file_path_kvregister)

plot_frequency_response(s_layer1_baseline, s_layer2_baseline, s_layer3_baseline, s_layer4_baseline, s_layer5_baseline, s_layer6_baseline, s_layer7_baseline, s_layer8_baseline, s_layer9_baseline, s_layer10_baseline, s_layer11_baseline, s_layer12_baseline, s_layer1_kvregister, s_layer2_kvregister, s_layer3_kvregister, s_layer4_kvregister, s_layer5_kvregister, s_layer6_kvregister, s_layer7_kvregister, s_layer8_kvregister, s_layer9_kvregister, s_layer10_kvregister, s_layer11_kvregister, s_layer12_kvregister, output_folder_path=output_folder_path)
