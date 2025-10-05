import matplotlib.pyplot as plt
import numpy as np

# S和B模型数据
heads_b = [1, 2, 3, 6, 12, 24, 48, 96, 192, 384, 768]
latency_b = [9153.84, 8759.80, 8346.95, 7949.26, 7796.67, 7896.66, 7913.15, 8088.72, 8606.80, 9761.75, 8991.39]
gmacs_b = [12.74, 10.03, 9.12, 8.22, 7.76, 7.54, 7.42, 7.37, 7.34, 7.32, 7.32]

heads_s = [1, 2, 3, 6, 12, 24, 48, 96, 192, 384]
latency_s = [2731.71, 2865.64, 2791.86, 2736.90, 2735.82, 2737.47, 2849.50, 3098.41, 3627.61, 3278.64]
gmacs_s = [3.20, 2.52, 2.30, 2.07, 1.96, 1.90, 1.87, 1.86, 1.85, 1.85]

# # L和XL模型数据
# heads_l = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
# latency_l = [5399.68, 6151.91, 5923.86, 5919.58, 5828.62, 5993.40, 6552.13, 7329.23, 8830.68, 19902.19, 13217.95]
# gmacs_l = [45.26, 35.60, 30.77, 28.35, 27.14, 26.54, 26.24, 26.08, 26.01, 25.97, 25.95]

# heads_xl = [1, 2, 4, 8, 16, 36, 72, 144, 288, 576, 1152]
# latency_xl = [7439.86, 8493.32, 8240.96, 8027.65, 8222.22, 8043.62, 8702.29, 9768.29, 11764.90, 26309.52, 17684.17]
# gmacs_xl = [66.80, 52.53, 45.40, 41.83, 40.05, 39.06, 38.66, 38.46, 38.36, 38.31, 38.29]

# 创建图1: S和B模型
fig, ax1 = plt.subplots(figsize=(10, 8))

# 设置x轴为对数坐标轴，以2为底
ax1.set_xscale('log', base=2)

# 设置刻度
ax1.set_xticks(heads_b)
ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())

# 绘制S和B模型
ax1.set_xlabel('Number of Heads (log scale base 2)', fontsize=14)
ax1.set_ylabel('Latency (ms)', color='#528ef9', fontsize=14)
ax1.plot(heads_b, latency_b, linestyle='--', color='#528ef9', marker='o', label='Latency (B)')
ax1.plot(heads_s, latency_s, linestyle='-', color='#528ef9', marker='o', label='Latency (S)')
ax1.tick_params(axis='y', labelcolor='#528ef9', labelsize=12)
ax1.tick_params(axis='x', labelsize=12)

ax2 = ax1.twinx()
ax2.set_ylabel('GMACs', color='#ff4444', fontsize=14)
ax2.plot(heads_b, gmacs_b, linestyle='--', color='#ff4444', marker='x', label='GMACs (B)')
ax2.plot(heads_s, gmacs_s, linestyle='-', color='#ff4444', marker='x', label='GMACs (S)')
ax2.tick_params(axis='y', labelcolor='#ff4444', labelsize=12)

plt.title('Latency and GMACs vs Number of Heads', fontsize=16)
ax1.legend(loc='upper right', fontsize=12)
ax2.legend(loc='lower right', fontsize=12)
plt.grid(True, which='both', linestyle='--', linewidth=0.5)

# 保存图表为PDF和SVG格式
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/latency_gmacs_comparison_S_B_plot_log_scale_v100.pdf', format='pdf', bbox_inches='tight')
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/latency_gmacs_comparison_S_B_plot_log_scale_v100.svg', format='svg', bbox_inches='tight')
plt.show()

# # 创建图2: L和XL模型
# fig, ax1 = plt.subplots(figsize=(10, 8))

# # 设置x轴为对数坐标轴，以2为底
# ax1.set_xscale('log', base=2)

# # 设置刻度
# ax1.set_xticks(heads_l)
# ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())

# # 绘制L和XL模型
# ax1.set_xlabel('Number of Heads (log scale base 2)', fontsize=14)
# ax1.set_ylabel('Latency (ms)', color='#528ef9', fontsize=14)
# ax1.plot(heads_l, latency_l, linestyle='--', color='#528ef9', marker='o', label='Latency (L)')
# ax1.plot(heads_xl, latency_xl, linestyle='-', color='#528ef9', marker='o', label='Latency (XL)')
# ax1.tick_params(axis='y', labelcolor='#528ef9', labelsize=12)
# ax1.tick_params(axis='x', labelsize=12)

# ax2 = ax1.twinx()
# ax2.set_ylabel('GMACs', color='#ff4444', fontsize=14)
# ax2.plot(heads_l, gmacs_l, linestyle='--', color='#ff4444', marker='x', label='GMACs (L)')
# ax2.plot(heads_xl, gmacs_xl, linestyle='-', color='#ff4444', marker='x', label='GMACs (XL)')
# ax2.tick_params(axis='y', labelcolor='#ff4444', labelsize=12)

# plt.title('Latency and GMACs vs Number of Heads', fontsize=16)
# ax1.legend(loc='upper right', fontsize=12)
# ax2.legend(loc='lower right', fontsize=12)
# plt.grid(True, which='both', linestyle='--', linewidth=0.5)

# # 保存图表为PDF和SVG格式
# plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/latency_gmacs_comparison_L_XL_plot_log_scale.pdf', format='pdf', bbox_inches='tight')
# plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/latency_gmacs_comparison_L_XL_plot_log_scale.svg', format='svg', bbox_inches='tight')
# plt.show()