import torch
import matplotlib.pyplot as plt
import numpy as np

def plot_histogram(file_path, output_path, color, layer=0):
    data = torch.load(file_path)
    
    if isinstance(data, list):
        data_to_plot = [x.cpu().numpy() if torch.is_tensor(x) and x.is_cuda else x for x in data]
        
        if layer < len(data_to_plot):
            plt.hist(data_to_plot[layer].reshape(-1), bins=120, alpha=0.75, color=color, density=True)
            min_val = np.min(data_to_plot[layer].reshape(-1))
            plt.axvspan(min_val, 0, color='lightgrey', alpha=0.35, edgecolor='none')
            plt.axvline(x=0, color='red', linestyle='--', linewidth=1)
            
            plt.subplots_adjust(left=0.11, right=0.96, top=0.96, bottom=0.11)
            
            if 'query' in file_path:
                plt.xlabel('Q values')
            elif 'key' in file_path:
                plt.xlabel('K values')
            elif 'value' in file_path:
                plt.xlabel('V values')
            else:
                plt.xlabel('Values')
            plt.ylabel('Frequency')
            if 'query' in file_path:
                plt.savefig(f'{output_path}query_layer_{layer}.png', dpi=300)
                plt.savefig(f'{output_path}query_layer_{layer}.pdf', dpi=300)
                plt.savefig(f'{output_path}query_layer_{layer}.svg', dpi=300)
            elif 'key' in file_path:
                plt.savefig(f'{output_path}key_layer_{layer}.png', dpi=300)
                plt.savefig(f'{output_path}key_layer_{layer}.pdf', dpi=300)
                plt.savefig(f'{output_path}key_layer_{layer}.svg', dpi=300)
            elif 'value' in file_path:
                plt.savefig(f'{output_path}value_layer_{layer}.png', dpi=300)
                plt.savefig(f'{output_path}value_layer_{layer}.pdf', dpi=300)
                plt.savefig(f'{output_path}value_layer_{layer}.svg', dpi=300)
            plt.close()
        else:
            print(f"layer {layer} is out of range for the data list.")
    else:
        print(f"The loaded data from {file_path} is not a list.")


# ---------------- baseline ---------------- #
# Query, 0 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/query_list_0_steps.pt'
color = '#FEBE54'
output_dir = 'visualization/qkv_feature/baseline/steps_0/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Key, 0 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_list_0_steps.pt'
color = '#9CDADD'
output_dir = 'visualization/qkv_feature/baseline/steps_0/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Value, 0 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/value_list_0_steps.pt'
color = '#CA7483'
output_dir = 'visualization/qkv_feature/baseline/steps_0/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)



# Query, 502 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/query_list_502_steps.pt'
color = '#FEBE54'
output_dir = 'visualization/qkv_feature/baseline/steps_502/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Key, 502 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_list_502_steps.pt'
color = '#9CDADD'
output_dir = 'visualization/qkv_feature/baseline/steps_502/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Value, 502 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/value_list_502_steps.pt'
color = '#CA7483'
output_dir = 'visualization/qkv_feature/baseline/steps_502/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)



# Query, 899 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/query_list_899_steps.pt'
color = '#FEBE54'
output_dir = 'visualization/qkv_feature/baseline/steps_899/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Key, 899 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/key_list_899_steps.pt'
color = '#9CDADD'
output_dir = 'visualization/qkv_feature/baseline/steps_899/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Value, 899 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/baseline/value_list_899_steps.pt'
color = '#CA7483'
output_dir = 'visualization/qkv_feature/baseline/steps_899/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)




# ---------------- grelu ---------------- #
# Query, 0 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/query_list_0_steps.pt'
color = '#FEBE54'
output_dir = 'visualization/qkv_feature/grelu/steps_0/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Key, 0 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/key_list_0_steps.pt'
color = '#9CDADD'
output_dir = 'visualization/qkv_feature/grelu/steps_0/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Value, 0 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/value_list_0_steps.pt'
color = '#CA7483'
output_dir = 'visualization/qkv_feature/grelu/steps_0/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)



# Query, 502 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/query_list_502_steps.pt'
color = '#FEBE54'
output_dir = 'visualization/qkv_feature/grelu/steps_502/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Key, 502 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/key_list_502_steps.pt'
color = '#9CDADD'
output_dir = 'visualization/qkv_feature/grelu/steps_502/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Value, 502 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/value_list_502_steps.pt'
color = '#CA7483'
output_dir = 'visualization/qkv_feature/grelu/steps_502/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)



# Query, 899 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/query_list_899_steps.pt'
color = '#FEBE54'
output_dir = 'visualization/qkv_feature/grelu/steps_899/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Key, 899 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/key_list_899_steps.pt'
color = '#9CDADD'
output_dir = 'visualization/qkv_feature/grelu/steps_899/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)

# Value, 899 steps
input_file = '/mnt/petrelfs/wangjiahao/DiTLinear/visualization/qkv_list/grelu/value_list_899_steps.pt'
color = '#CA7483'
output_dir = 'visualization/qkv_feature/grelu/steps_899/'

layers = range(0, 12)  

for layer in layers:
    plot_histogram(input_file, output_dir, color=color, layer=layer)