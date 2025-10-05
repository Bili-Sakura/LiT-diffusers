import numpy as np
import matplotlib.pyplot as plt
from math import pi

# 数据
labels = ['-FID', 'IS', 'Prec.', 'Rec.']
baseline = [-88.46, 15.11, 0.29, 0.45]
step1 = [-63.66, 22.16, 0.38, 0.58]
step2 = [-63.24, 22.07, 0.385, 0.570]
step3 = [-53.83, 27.16, 0.425, 0.614]
step4 = [-50.79, 29.17, 0.443, 0.618]

# 刻度范围
ranges = {
    'FID': (-90, -50),
    'IS': (15, 30),
    'Prec.': (0.28, 0.45),
    'Rec.': (0.44, 0.62)
}

# 设置角度，确保角度数量与数据点数量一致
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()

# 计算每个维度的归一化值
def normalize(values, min_vals, max_vals):
    return [(v - min_v) / (max_v - min_v) for v, min_v, max_v in zip(values, min_vals, max_vals)]

ranges_values = list(ranges.values())
min_vals = [x[0] for x in ranges_values]
max_vals = [x[1] for x in ranges_values]

baseline_norm = normalize(baseline, min_vals, max_vals)
step1_norm = normalize(step1, min_vals, max_vals)
step2_norm = normalize(step2, min_vals, max_vals)
step3_norm = normalize(step3, min_vals, max_vals)
step4_norm = normalize(step4, min_vals, max_vals)

# 确保数据点闭合
baseline_norm.append(baseline_norm[0])
step1_norm.append(step1_norm[0])
step2_norm.append(step2_norm[0])
step3_norm.append(step3_norm[0])
step4_norm.append(step4_norm[0])

# 重新计算角度数组，确保与数据维度一致
angles += angles[:1]  # 增加闭环角度

# 创建雷达图
fig, ax = plt.subplots(figsize=(8, 6), dpi=300, subplot_kw=dict(polar=True))  # 增大图形尺寸

# 设置背景网格，虚线透明度设置
ax.grid(True, color='gray', linestyle='--', linewidth=0.5, alpha=0.3)  # alpha 设置透明度

# 绘制每个步骤，设置指定颜色和线条加粗
ax.plot(angles, step4_norm, linewidth=3, linestyle='solid', label='Hybrid Knowledge Distillation (Gdl.5)', color='#88b06d')
ax.plot(angles, step3_norm, linewidth=3, linestyle='solid', label='Inheriting Weights (Gdl.3,4)', color='#f5a83d')
ax.plot(angles, step2_norm, linewidth=3, linestyle='solid', label='Using Few Heads (Gdl.2)', color='#f5433d')
ax.plot(angles, step1_norm, linewidth=3, linestyle='solid', label='Simplified Linear Attention (Gdl.1)', color='#5d8dfd')
ax.plot(angles, baseline_norm, linewidth=3, linestyle='solid', label='ReLU Linear Attention (Baseline)', color='gray')

# 填充每个区域
ax.fill(angles, step4_norm, alpha=0.25, color='#88b06d')
ax.fill(angles, step3_norm, alpha=0.25, color='#f5a83d')
ax.fill(angles, step2_norm, alpha=0.25, color='#f5433d')
ax.fill(angles, step1_norm, alpha=0.25, color='#5d8dfd')
ax.fill(angles, baseline_norm, alpha=0.25, color='gray')

# 设置标签和刻度，不显示坐标轴的名称和标题
ax.set_yticklabels([])
ax.set_xticks(angles[:-1])  # 不包括最后一个重复的角度
ax.set_xticklabels(labels)

# 去掉标题
# ax.set_title("四维雷达图 (从Baseline到Step4)")  # 不显示标题

# 调整图例位置，避免与图表重叠
ax.legend(loc='upper left', bbox_to_anchor=(0.7, 1.05), fontsize=10)

# 保存为 PDF 和 SVG，指定保存路径
plt.tight_layout()
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/radar_chart.pdf')
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/radar_chart.svg')

plt.show()
