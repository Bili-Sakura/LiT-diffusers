import torch
import matplotlib.pyplot as plt
import numpy as np


def analyze_key_vectors(input_file):
    # 加载键值列表
    key_value_list = torch.load(input_file)
    
    # 计算每个位置的平均值
    key_value_list_mean = torch.mean(torch.stack(key_value_list), dim=1)
    
    # 提取特定层的平均键值矩阵
    print('extracting kv map of layer 1-12, mean head...')
    key_value_list_mean_layer1 = key_value_list_mean[0,:,:]
    key_value_list_mean_layer4 = key_value_list_mean[3,:,:]
    key_value_list_mean_layer8 = key_value_list_mean[7,:,:]
    key_value_list_mean_layer12 = key_value_list_mean[11,:,:]
    print('key_value_list_mean_layer1.shape:', key_value_list_mean_layer1.shape) # [64, 64]
    
    # 定义一个函数来处理每层的键值矩阵
    def process_layer(key_value_matrix):
        # 奇异值分解
        _, s_values, _ = torch.svd(key_value_matrix.cpu())
        # 对奇异值向量按照从大到小的顺序排列
        s_values = s_values.sort(descending=True).values
        # 归一化并进行累加求和
        singular_values = torch.cumsum(s_values / s_values.sum(), dim=0)
        return singular_values
    
    # 处理每一层的键值矩阵
    singular_key_value_1 = process_layer(key_value_list_mean_layer1)
    singular_key_value_4 = process_layer(key_value_list_mean_layer4)
    singular_key_value_8 = process_layer(key_value_list_mean_layer8)
    singular_key_value_12 = process_layer(key_value_list_mean_layer12)
    
    # 返回处理结果
    return singular_key_value_1, singular_key_value_4, singular_key_value_8, singular_key_value_12


input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_value_list_0_steps.pt'
singular_kv_1_baseline_steps0, singular_kv_4_baseline_steps0, singular_kv_8_baseline_steps0, singular_kv_12_baseline_steps0 = analyze_key_vectors(input_file)
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/kvregister/key_value_list_0_steps.pt'
singular_kv_1_kvregister_steps0, singular_kv_4_kvregister_steps0, singular_kv_8_kvregister_steps0, singular_kv_12_kvregister_steps0 = analyze_key_vectors(input_file)


# 画图
plt.figure(1)
plt.plot(range(1, 65), singular_kv_1_baseline_steps0.numpy(), color='#0071BC', label='Baseline')
plt.plot(range(1, 65), singular_kv_1_kvregister_steps0.numpy(), color='#EB9B78', label='KV Register')

plt.xlabel('singular value index')
plt.ylabel('normalized cumulative singular value')
plt.legend()

plt.tight_layout()
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer1.pdf')
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer1.svg')


plt.figure(2)
plt.plot(range(1, 65), singular_kv_4_baseline_steps0.numpy(), color='#0071BC', label='Baseline')
plt.plot(range(1, 65), singular_kv_4_kvregister_steps0.numpy(), color='#EB9B78', label='KV Register')

plt.xlabel('singular value index')
plt.ylabel('normalized cumulative singular value')
plt.legend()

plt.tight_layout()
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer4.pdf')
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer4.svg')


plt.figure(3)
plt.plot(range(1, 65), singular_kv_8_baseline_steps0.numpy(), color='#0071BC', label='Baseline')
plt.plot(range(1, 65), singular_kv_8_kvregister_steps0.numpy(), color='#EB9B78', label='KV Register')

plt.xlabel('singular value index')
plt.ylabel('normalized cumulative singular value')
plt.legend()

plt.tight_layout()
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer8.pdf')
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer8.svg')


plt.figure(4)
plt.plot(range(1, 65), singular_kv_12_baseline_steps0.numpy(), color='#0071BC', label='Baseline')
plt.plot(range(1, 65), singular_kv_12_kvregister_steps0.numpy(), color='#EB9B78', label='KV Register')

plt.xlabel('singular value index')
plt.ylabel('normalized cumulative singular value')
plt.legend()

plt.tight_layout()
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer12.pdf')
plt.savefig('visualization/feat_rank_analysis/baseline/feat_vis_rank_analysis_layer12.svg')


