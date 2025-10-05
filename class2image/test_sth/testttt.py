import torch

initialize_pth = '/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/l28_train_ditb2-256-in1k/000-DiT-B-2/checkpoints/0400000.pt'

state_dict = torch.load(initialize_pth, map_location="cpu")
print(state_dict.keys())
# dict_keys(['model', 'ema', 'opt', 'args'])

print(state_dict['model'].keys())
# odict_keys(['pos_embed', 'x_embedder.proj.weight', 'x_embedder.proj.bias', 
# 't_embedder.mlp.0.weight', 't_embedder.mlp.0.bias', 't_embedder.mlp.2.weight', 't_embedder.mlp.2.bias', 
# 'y_embedder.embedding_table.weight', 
# 'blocks.0.attn.scale', 'blocks.0.attn.kv_weight', 'blocks.0.attn.q.weight', 'blocks.0.attn.q.bias', 'blocks.0.attn.kv.weight', 'blocks.0.attn.kv.bias', 'blocks.0.attn.proj.weight', 'blocks.0.attn.proj.bias', 'blocks.0.attn.dwc.weight', 'blocks.0.attn.dwc.bias', 'blocks.0.mlp.fc1.weight', 'blocks.0.mlp.fc1.bias', 'blocks.0.mlp.fc2.weight', 'blocks.0.mlp.fc2.bias', 'blocks.0.adaLN_modulation.1.weight', 'blocks.0.adaLN_modulation.1.bias', 
# 'blocks.1.attn.scale', 'blocks.1.attn.kv_weight', 'blocks.1.attn.q.weight', 'blocks.1.attn.q.bias', 'blocks.1.attn.kv.weight', 'blocks.1.attn.kv.bias', 'blocks.1.attn.proj.weight', 'blocks.1.attn.proj.bias', 'blocks.1.attn.dwc.weight', 'blocks.1.attn.dwc.bias', 'blocks.1.mlp.fc1.weight', 'blocks.1.mlp.fc1.bias', 'blocks.1.mlp.fc2.weight', 'blocks.1.mlp.fc2.bias', 'blocks.1.adaLN_modulation.1.weight', 'blocks.1.adaLN_modulation.1.bias', 
# 'blocks.2.attn.scale', 'blocks.2.attn.kv_weight', 'blocks.2.attn.q.weight', 'blocks.2.attn.q.bias', 'blocks.2.attn.kv.weight', 'blocks.2.attn.kv.bias', 'blocks.2.attn.proj.weight', 'blocks.2.attn.proj.bias', 'blocks.2.attn.dwc.weight', 'blocks.2.attn.dwc.bias', 'blocks.2.mlp.fc1.weight', 'blocks.2.mlp.fc1.bias', 'blocks.2.mlp.fc2.weight', 'blocks.2.mlp.fc2.bias', 'blocks.2.adaLN_modulation.1.weight', 'blocks.2.adaLN_modulation.1.bias', 
# 'blocks.3.attn.scale', 'blocks.3.attn.kv_weight', 'blocks.3.attn.q.weight', 'blocks.3.attn.q.bias', 'blocks.3.attn.kv.weight', 'blocks.3.attn.kv.bias', 'blocks.3.attn.proj.weight', 'blocks.3.attn.proj.bias', 'blocks.3.attn.dwc.weight', 'blocks.3.attn.dwc.bias', 'blocks.3.mlp.fc1.weight', 'blocks.3.mlp.fc1.bias', 'blocks.3.mlp.fc2.weight', 'blocks.3.mlp.fc2.bias', 'blocks.3.adaLN_modulation.1.weight', 'blocks.3.adaLN_modulation.1.bias', 
# 'blocks.4.attn.scale', 'blocks.4.attn.kv_weight', 'blocks.4.attn.q.weight', 'blocks.4.attn.q.bias', 'blocks.4.attn.kv.weight', 'blocks.4.attn.kv.bias', 'blocks.4.attn.proj.weight', 'blocks.4.attn.proj.bias', 'blocks.4.attn.dwc.weight', 'blocks.4.attn.dwc.bias', 'blocks.4.mlp.fc1.weight', 'blocks.4.mlp.fc1.bias', 'blocks.4.mlp.fc2.weight', 'blocks.4.mlp.fc2.bias', 'blocks.4.adaLN_modulation.1.weight', 'blocks.4.adaLN_modulation.1.bias', 
# 'blocks.5.attn.scale', 'blocks.5.attn.kv_weight', 'blocks.5.attn.q.weight', 'blocks.5.attn.q.bias', 'blocks.5.attn.kv.weight', 'blocks.5.attn.kv.bias', 'blocks.5.attn.proj.weight', 'blocks.5.attn.proj.bias', 'blocks.5.attn.dwc.weight', 'blocks.5.attn.dwc.bias', 'blocks.5.mlp.fc1.weight', 'blocks.5.mlp.fc1.bias', 'blocks.5.mlp.fc2.weight', 'blocks.5.mlp.fc2.bias', 'blocks.5.adaLN_modulation.1.weight', 'blocks.5.adaLN_modulation.1.bias', 
# 'blocks.6.attn.scale', 'blocks.6.attn.kv_weight', 'blocks.6.attn.q.weight', 'blocks.6.attn.q.bias', 'blocks.6.attn.kv.weight', 'blocks.6.attn.kv.bias', 'blocks.6.attn.proj.weight', 'blocks.6.attn.proj.bias', 'blocks.6.attn.dwc.weight', 'blocks.6.attn.dwc.bias', 'blocks.6.mlp.fc1.weight', 'blocks.6.mlp.fc1.bias', 'blocks.6.mlp.fc2.weight', 'blocks.6.mlp.fc2.bias', 'blocks.6.adaLN_modulation.1.weight', 'blocks.6.adaLN_modulation.1.bias', 
# 'blocks.7.attn.scale', 'blocks.7.attn.kv_weight', 'blocks.7.attn.q.weight', 'blocks.7.attn.q.bias', 'blocks.7.attn.kv.weight', 'blocks.7.attn.kv.bias', 'blocks.7.attn.proj.weight', 'blocks.7.attn.proj.bias', 'blocks.7.attn.dwc.weight', 'blocks.7.attn.dwc.bias', 'blocks.7.mlp.fc1.weight', 'blocks.7.mlp.fc1.bias', 'blocks.7.mlp.fc2.weight', 'blocks.7.mlp.fc2.bias', 'blocks.7.adaLN_modulation.1.weight', 'blocks.7.adaLN_modulation.1.bias', 
# 'blocks.8.attn.scale', 'blocks.8.attn.kv_weight', 'blocks.8.attn.q.weight', 'blocks.8.attn.q.bias', 'blocks.8.attn.kv.weight', 'blocks.8.attn.kv.bias', 'blocks.8.attn.proj.weight', 'blocks.8.attn.proj.bias', 'blocks.8.attn.dwc.weight', 'blocks.8.attn.dwc.bias', 'blocks.8.mlp.fc1.weight', 'blocks.8.mlp.fc1.bias', 'blocks.8.mlp.fc2.weight', 'blocks.8.mlp.fc2.bias', 'blocks.8.adaLN_modulation.1.weight', 'blocks.8.adaLN_modulation.1.bias', 
# 'blocks.9.attn.scale', 'blocks.9.attn.kv_weight', 'blocks.9.attn.q.weight', 'blocks.9.attn.q.bias', 'blocks.9.attn.kv.weight', 'blocks.9.attn.kv.bias', 'blocks.9.attn.proj.weight', 'blocks.9.attn.proj.bias', 'blocks.9.attn.dwc.weight', 'blocks.9.attn.dwc.bias', 'blocks.9.mlp.fc1.weight', 'blocks.9.mlp.fc1.bias', 'blocks.9.mlp.fc2.weight', 'blocks.9.mlp.fc2.bias', 'blocks.9.adaLN_modulation.1.weight', 'blocks.9.adaLN_modulation.1.bias', 
# 'blocks.10.attn.scale', 'blocks.10.attn.kv_weight', 'blocks.10.attn.q.weight', 'blocks.10.attn.q.bias', 'blocks.10.attn.kv.weight', 'blocks.10.attn.kv.bias', 'blocks.10.attn.proj.weight', 'blocks.10.attn.proj.bias', 'blocks.10.attn.dwc.weight', 'blocks.10.attn.dwc.bias', 'blocks.10.mlp.fc1.weight', 'blocks.10.mlp.fc1.bias', 'blocks.10.mlp.fc2.weight', 'blocks.10.mlp.fc2.bias', 'blocks.10.adaLN_modulation.1.weight', 'blocks.10.adaLN_modulation.1.bias', 
# 'blocks.11.attn.scale', 'blocks.11.attn.kv_weight', 'blocks.11.attn.q.weight', 'blocks.11.attn.q.bias', 'blocks.11.attn.kv.weight', 'blocks.11.attn.kv.bias', 'blocks.11.attn.proj.weight', 'blocks.11.attn.proj.bias', 'blocks.11.attn.dwc.weight', 'blocks.11.attn.dwc.bias', 'blocks.11.mlp.fc1.weight', 'blocks.11.mlp.fc1.bias', 'blocks.11.mlp.fc2.weight', 'blocks.11.mlp.fc2.bias', 'blocks.11.adaLN_modulation.1.weight', 'blocks.11.adaLN_modulation.1.bias', 
# 'final_layer.linear.weight', 'final_layer.linear.bias', 'final_layer.adaLN_modulation.1.weight', 'final_layer.adaLN_modulation.1.bias'])   
print('shape of blocks.4.attn.kv.weight:', state_dict['model']['blocks.4.attn.kv.weight'].shape)   # torch.Size([1536, 768])
print('shape of blocks.4.attn.kv.bias:', state_dict['model']['blocks.4.attn.kv.bias'].shape)   # torch.Size([1536])




initialize_pth = '/mnt/hwfile/gveval/wangjiahao/DiTLinear/results/d5_train_dits2-256-in1k/000-DiT-S-2/checkpoints/0600000.pt'

state_dict = torch.load(initialize_pth, map_location="cpu")
print(state_dict.keys())
# dict_keys(['model', 'ema', 'opt', 'args'])

print(state_dict['model'].keys())

# odict_keys(['pos_embed', 'x_embedder.proj.weight', 'x_embedder.proj.bias', 
# 't_embedder.mlp.0.weight', 't_embedder.mlp.0.bias', 't_embedder.mlp.2.weight', 't_embedder.mlp.2.bias', 
# 'y_embedder.embedding_table.weight', 
# 'blocks.0.attn.qkv.weight', 'blocks.0.attn.qkv.bias', 'blocks.0.attn.proj.weight', 'blocks.0.attn.proj.bias', 'blocks.0.mlp.fc1.weight', 'blocks.0.mlp.fc1.bias', 'blocks.0.mlp.fc2.weight', 'blocks.0.mlp.fc2.bias', 'blocks.0.adaLN_modulation.1.weight', 'blocks.0.adaLN_modulation.1.bias', 
# 'blocks.1.attn.qkv.weight', 'blocks.1.attn.qkv.bias', 'blocks.1.attn.proj.weight', 'blocks.1.attn.proj.bias', 'blocks.1.mlp.fc1.weight', 'blocks.1.mlp.fc1.bias', 'blocks.1.mlp.fc2.weight', 'blocks.1.mlp.fc2.bias', 'blocks.1.adaLN_modulation.1.weight', 'blocks.1.adaLN_modulation.1.bias', 
# 'blocks.2.attn.qkv.weight', 'blocks.2.attn.qkv.bias', 'blocks.2.attn.proj.weight', 'blocks.2.attn.proj.bias', 'blocks.2.mlp.fc1.weight', 'blocks.2.mlp.fc1.bias', 'blocks.2.mlp.fc2.weight', 'blocks.2.mlp.fc2.bias', 'blocks.2.adaLN_modulation.1.weight', 'blocks.2.adaLN_modulation.1.bias', 
# 'blocks.3.attn.qkv.weight', 'blocks.3.attn.qkv.bias', 'blocks.3.attn.proj.weight', 'blocks.3.attn.proj.bias', 'blocks.3.mlp.fc1.weight', 'blocks.3.mlp.fc1.bias', 'blocks.3.mlp.fc2.weight', 'blocks.3.mlp.fc2.bias', 'blocks.3.adaLN_modulation.1.weight', 'blocks.3.adaLN_modulation.1.bias', 
# 'blocks.4.attn.qkv.weight', 'blocks.4.attn.qkv.bias', 'blocks.4.attn.proj.weight', 'blocks.4.attn.proj.bias', 'blocks.4.mlp.fc1.weight', 'blocks.4.mlp.fc1.bias', 'blocks.4.mlp.fc2.weight', 'blocks.4.mlp.fc2.bias', 'blocks.4.adaLN_modulation.1.weight', 'blocks.4.adaLN_modulation.1.bias', 
# 'blocks.5.attn.qkv.weight', 'blocks.5.attn.qkv.bias', 'blocks.5.attn.proj.weight', 'blocks.5.attn.proj.bias', 'blocks.5.mlp.fc1.weight', 'blocks.5.mlp.fc1.bias', 'blocks.5.mlp.fc2.weight', 'blocks.5.mlp.fc2.bias', 'blocks.5.adaLN_modulation.1.weight', 'blocks.5.adaLN_modulation.1.bias', 
# 'blocks.6.attn.qkv.weight', 'blocks.6.attn.qkv.bias', 'blocks.6.attn.proj.weight', 'blocks.6.attn.proj.bias', 'blocks.6.mlp.fc1.weight', 'blocks.6.mlp.fc1.bias', 'blocks.6.mlp.fc2.weight', 'blocks.6.mlp.fc2.bias', 'blocks.6.adaLN_modulation.1.weight', 'blocks.6.adaLN_modulation.1.bias', 
# 'blocks.7.attn.qkv.weight', 'blocks.7.attn.qkv.bias', 'blocks.7.attn.proj.weight', 'blocks.7.attn.proj.bias', 'blocks.7.mlp.fc1.weight', 'blocks.7.mlp.fc1.bias', 'blocks.7.mlp.fc2.weight', 'blocks.7.mlp.fc2.bias', 'blocks.7.adaLN_modulation.1.weight', 'blocks.7.adaLN_modulation.1.bias', 
# 'blocks.8.attn.qkv.weight', 'blocks.8.attn.qkv.bias', 'blocks.8.attn.proj.weight', 'blocks.8.attn.proj.bias', 'blocks.8.mlp.fc1.weight', 'blocks.8.mlp.fc1.bias', 'blocks.8.mlp.fc2.weight', 'blocks.8.mlp.fc2.bias', 'blocks.8.adaLN_modulation.1.weight', 'blocks.8.adaLN_modulation.1.bias', 
# 'blocks.9.attn.qkv.weight', 'blocks.9.attn.qkv.bias', 'blocks.9.attn.proj.weight', 'blocks.9.attn.proj.bias', 'blocks.9.mlp.fc1.weight', 'blocks.9.mlp.fc1.bias', 'blocks.9.mlp.fc2.weight', 'blocks.9.mlp.fc2.bias', 'blocks.9.adaLN_modulation.1.weight', 'blocks.9.adaLN_modulation.1.bias', 
# 'blocks.10.attn.qkv.weight', 'blocks.10.attn.qkv.bias', 'blocks.10.attn.proj.weight', 'blocks.10.attn.proj.bias', 'blocks.10.mlp.fc1.weight', 'blocks.10.mlp.fc1.bias', 'blocks.10.mlp.fc2.weight', 'blocks.10.mlp.fc2.bias', 'blocks.10.adaLN_modulation.1.weight', 'blocks.10.adaLN_modulation.1.bias', 
# 'blocks.11.attn.qkv.weight', 'blocks.11.attn.qkv.bias', 'blocks.11.attn.proj.weight', 'blocks.11.attn.proj.bias', 'blocks.11.mlp.fc1.weight', 'blocks.11.mlp.fc1.bias', 'blocks.11.mlp.fc2.weight', 'blocks.11.mlp.fc2.bias', 'blocks.11.adaLN_modulation.1.weight', 'blocks.11.adaLN_modulation.1.bias', 
# 'final_layer.linear.weight', 'final_layer.linear.bias', 'final_layer.adaLN_modulation.1.weight', 'final_layer.adaLN_modulation.1.bias'])
print('shape of blocks.4.attn.qkv.weight:', state_dict['model']['blocks.4.attn.qkv.weight'].shape)   # torch.Size([1152, 384])
print('shape of blocks.4.attn.qkv.bias:', state_dict['model']['blocks.4.attn.qkv.bias'].shape)   # torch.Size([1152])


