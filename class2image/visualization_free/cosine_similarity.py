import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# 定义文件名和对应的标签、颜色和透明度
filenames = [
    '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/attention/attn_list/baseline_26_small/attn_list_0_steps.pt', 
    '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/attention/attn_list/baseline_26_small/attn_list_301_steps.pt', 
    '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/attention/attn_list/baseline_26_small/attn_list_602_steps.pt', 
    '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/attention/attn_list/baseline_26_small/attn_list_899_steps.pt'
    ]

labels = ['0 steps', '301 steps', '602 steps', '899 steps']
colors = ['#5d8dfd', '#f5a83d', '#88b06d', '#f5433d']
alphas = [1.0, 1.0, 1.0, 1.0]  # 设置每条曲线的透明度
layer_indices = list(range(1, 13))  # 层的索引，从1到12

results = []

for filename in filenames:
    # 加载attention map列表
    attn_list = torch.load(filename)  # 这是一个长度为12的列表，每个元素形状为[B, H, N, N]

    avg_cosine_sims_per_layer = []  # 存储每一层的平均余弦相似度

    for layer_idx in range(12):
        attn = attn_list[layer_idx]  # 取出第layer_idx层的attention map，形状为[B, H, N, N]
        B, H, N, _ = attn.shape

        # 将attention map展平成[B, H, N*N]
        attn_flat = attn.view(B, H, N*N)  # 形状：[B, H, N*N]

        # 对attention map进行归一化
        attn_norm = attn_flat / attn_flat.norm(dim=2, keepdim=True)  # 形状：[B, H, N*N]

        # 存储所有batch的头之间的余弦相似度
        cosine_sims = []

        for b in range(B):
            # 取出第b个batch的头的attention map，形状为[H, N*N]
            attn_b = attn_norm[b]

            # 计算头之间的余弦相似度矩阵，形状为[H, H]
            cos_sim_matrix = torch.matmul(attn_b, attn_b.T)  # 因为已经归一化，直接点积就是余弦相似度

            # 取上三角（不包括对角线）作为头的两两组合
            H_indices = torch.triu_indices(H, H, offset=1)
            cos_sims = cos_sim_matrix[H_indices[0], H_indices[1]]  # 形状为[num_pairs]

            cosine_sims.append(cos_sims)

        # 将所有batch的余弦相似度拼接起来
        cosine_sims = torch.cat(cosine_sims)  # 形状为[B * num_pairs]

        # 计算这一层的平均余弦相似度
        avg_cosine_sim = cosine_sims.mean().item()
        avg_cosine_sims_per_layer.append(avg_cosine_sim)

    results.append(avg_cosine_sims_per_layer)

# 创建图形并设置尺寸
plt.figure(figsize=(10, 8))

# 绘制折线图
for i, avg_cosine_sims_per_layer in enumerate(results):
    plt.plot(
        layer_indices,
        avg_cosine_sims_per_layer,
        label=labels[i],
        color=colors[i],
        alpha=alphas[i],
        marker='o',           # 添加小圆点标记
        markersize=5,         # 设置标记的大小
        linestyle='-',        # 保持线型为实线
        linewidth=1           # 设置线条宽度
    )

plt.xlabel('Layer Index', fontsize=14)
plt.ylabel('Average Cosine Similarity Between Heads', fontsize=14)
plt.title('Average Cosine Similarity Between Heads Across Layers', fontsize=16)
plt.legend()

# 添加浅灰色网格
plt.grid(color='lightgray', linestyle='-', linewidth=0.5)

# 指定输出路径
output_path = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/cosine_sim_results/'

# 如果输出目录不存在，创建该目录
if not os.path.exists(output_path):
    os.makedirs(output_path)

# 保存图像为SVG和PDF格式到指定位置
plt.savefig(output_path + 'cosine_similarity_plot.svg', format='svg')
plt.savefig(output_path + 'cosine_similarity_plot.pdf', format='pdf')

plt.show()