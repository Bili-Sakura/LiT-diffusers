import matplotlib.pyplot as plt
import numpy as np

# 数据
steps_s2 = np.array([50, 100, 200, 300, 400])
fid_s2 = np.array([79.82, 60.91, 55.23, 52.70, 50.79])

steps_b2 = np.array([50, 100, 200, 300, 400])
fid_b2 = np.array([54.40, 38.39, 33.47, 31.13, 29.55])

steps_l2 = np.array([50, 100, 200, 300, 400])
fid_l2 = np.array([29.52, 17.80, 15.54, 14.73, 13.73])

steps_xl2 = np.array([50, 100, 200, 300, 400, 1000, 1400])
fid_xl2 = np.array([28.59, 12.90, 11.41, 10.97, 10.67, 10.36, 10.24])

# 横线数据
horizontal_lines = [68.40, 43.47, 23.33, 19.47]
horizontal_colors = ['#f5433d', '#f5a83d', '#88b06d', '#5d8dfd']
horizontal_labels = ['DiT-S/2 (400K)', 'DiT-B/2 (400K)', 'DiT-L/2 (400K)', 'DiT-XL/2 (400K)']

# 设置统一字体大小
plt.rcParams.update({'font.size': 18})

# 设置图形
plt.figure(figsize=(12, 9))

# 绘制折线图并加粗
plt.plot(steps_s2, fid_s2, marker='o', label=r"LiT-S/2", color="#f5433d", markersize=8, linewidth=2)
plt.plot(steps_b2, fid_b2, marker='o', label=r"LiT-B/2", color="#f5a83d", markersize=8, linewidth=2)
plt.plot(steps_l2, fid_l2, marker='o', label=r"LiT-L/2", color="#88b06d", markersize=8, linewidth=2)
plt.plot(steps_xl2, fid_xl2, marker='o', label=r"LiT-XL/2", color="#5d8dfd", markersize=8, linewidth=2)

# 绘制横线并设置线宽
for i, value in enumerate(horizontal_lines):
    plt.axhline(y=value, color=horizontal_colors[i], linestyle='--', linewidth=2, label=horizontal_labels[i])

# 设置横轴为对数坐标轴
plt.xscale('log')

# 设置横轴刻度
xticks = [50, 100, 200, 300, 400, 1000, 1400]
xtick_labels = ['50K', '100K', '200K', '300K', '400K', '1000K', '1400K']
plt.xticks(xticks, xtick_labels)

# 设置标签
plt.xlabel('Training Steps')
plt.ylabel('FID-50K')

# 显示图例
plt.legend()

# 设置灰色网格线并设为透明度0.3
plt.grid(True, color='gray', alpha=0.3)



# 保存为SVG格式
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/plot_results.svg', format='svg')

# 保存为PDF格式
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/plot_results.pdf', format='pdf')

# 展示图形
plt.show()