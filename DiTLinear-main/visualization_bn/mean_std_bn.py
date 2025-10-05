import torch
import matplotlib.pyplot as plt
import os

# 指定权重文件的路径
# weight_file_path = '/mnt/hwfile/gveval/wangjiahao/DiTLinear/pretrained/DiT-XL-2-256x256.pt'
weight_file_path = '/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l16_train_ditb2-256-in1k/003-DiT-B-2/checkpoints/0400000.pt'
output_folder = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization_bn'  # 指定输出文件夹

# 创建输出文件夹（如果不存在）
os.makedirs(output_folder, exist_ok=True)

# 加载权重文件
checkpoint = torch.load(weight_file_path, map_location=torch.device('cpu'))

# 提取并绘制参数
def save_bar_plot(data, title, xlabel, ylabel, filename):
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(data)), data)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, filename))
    plt.close()

if 'model' in checkpoint:
    model_state_dict = checkpoint['model']

    # 检查并提取所需的参数
    keys_to_plot = ['blocks.11.norm1.norm2.bn.running_mean', 
                    'blocks.11.norm1.norm2.bn.running_var', 
                    'blocks.11.norm1.norm2.bn.weight', 
                    'blocks.11.norm1.norm2.bn.bias']

    titles = ['Running Mean', 'Running Variance', 'Weight', 'Bias']
    filenames = ['running_mean.pdf', 'running_var.pdf', 'weight.pdf', 'bias.pdf']

    for key, title, filename in zip(keys_to_plot, titles, filenames):
        if key in model_state_dict:
            data = model_state_dict[key].numpy()
            save_bar_plot(data, title, 'Channel', 'Value', filename)
        else:
            print(f'Key "{key}" not found in the state_dict.')

    print("PDF files saved successfully.")
else:
    print('Model key not found in the checkpoint.')