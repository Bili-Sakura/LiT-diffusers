
import matplotlib.pyplot as plt

def read_data(file_path, start_step=100, end_step=400000):
    steps = []
    losses = []
    with open(file_path, 'r') as f:
        for line in f:
            if "(step=" in line and "Train Loss:" in line:
                step_str = line.split("(step=")[1].split(")")[0].strip()
                loss_str = line.split("Train Loss:")[1].split(",")[0].strip()
                step = int(step_str)
                loss = float(loss_str)
                if start_step <= step <= end_step:
                    steps.append(step)
                    losses.append(loss)
    return steps, losses

# 读取文件1的数据
file1_path = '/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l75_train_dits2-256-in1k/005-DiT-S-2/log.txt'  # 请根据需要更换文件路径
steps1, losses1 = read_data(file1_path)

# 读取文件2的数据
file2_path = '/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/lkdist75_train_dits2-256-in1k/006-DiT-S-2/log.txt'  # 你可以上传第二个文件，然后替换路径
steps2, losses2 = read_data(file2_path)

# 创建图形
plt.figure(figsize=(10, 6))

# 绘制第一个文件的折线图
plt.plot(steps1, losses1, label='File 1', color='blue')  # 颜色可以修改

# 绘制第二个文件的折线图
plt.plot(steps2, losses2, label='File 2', color='orange')  # 颜色可以修改

# 添加图例和标签
plt.xlabel('Training Iteration')
plt.ylabel('Train Loss')
plt.title('Train Loss vs. Training Iteration')
plt.legend()

# 保存图形为SVG和PDF格式
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/train_loss_comparison.svg', format='svg')
plt.savefig('/mnt/petrelfs/wangjiahao/DiTLinear/visualization_free/train_loss_comparison.pdf', format='pdf')

# 展示图形
plt.show()









