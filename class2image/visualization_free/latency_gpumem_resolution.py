import matplotlib.pyplot as plt

# Resolution 数据
resolutions = [256, 512, 1024, 1280, 1536, 1792, 2048]

# Softmax Attention 和 Linear Attention 的 Latency 数据
latency_softmax = [1989.92, 1907.63, 6538.87, 14004.35, 27040.04, 54005.27, 98355.50]
latency_linear = [2550.83, 2634.33, 2662.18, 3625.97, 4733.84, 6352.45, 8102.71]

# Softmax Attention 和 Linear Attention 的 GPU Memory 数据
memory_softmax = [1948, 2016, 2776, 3918, 5962, 9318, 14440]
memory_linear = [1958, 1976, 2064, 2136, 2212, 2312, 2400]

# 创建图1: Latency 随 Resolution 变化
plt.figure(figsize=(10, 8))
plt.plot(resolutions, latency_softmax, linestyle='-', color='#fca84b', marker='o', label='Softmax Attention')
plt.plot(resolutions, latency_linear, linestyle='-', color='#84b071', marker='x', label='Linear Attention')
plt.xlabel('Resolution', fontsize=14)
plt.ylabel('Latency (ms)', fontsize=14)
plt.title('Latency vs Resolution (DiT-S/2)', fontsize=16)
plt.xticks(resolutions)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', linewidth=0.5)
# 保存图表为 PDF 和 SVG 格式
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/latency_vs_resolution.pdf', format='pdf', bbox_inches='tight')
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/latency_vs_resolution.svg', format='svg', bbox_inches='tight')
plt.show()

# 创建图2: GPU Memory 随 Resolution 变化
plt.figure(figsize=(10, 8))
plt.plot(resolutions, memory_softmax, linestyle='-', color='#fca84b', marker='o', label='Softmax Attention')
plt.plot(resolutions, memory_linear, linestyle='-', color='#84b071', marker='x', label='Linear Attention')
plt.xlabel('Resolution', fontsize=14)
plt.ylabel('GPU Memory (MB)', fontsize=14)
plt.title('GPU Memory vs Resolution (DiT-S/2)', fontsize=16)
plt.xticks(resolutions)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', linewidth=0.5)
# 保存图表为 PDF 和 SVG 格式
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/gpu_memory_vs_resolution.pdf', format='pdf', bbox_inches='tight')
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/gpu_memory_vs_resolution.svg', format='svg', bbox_inches='tight')
plt.show()