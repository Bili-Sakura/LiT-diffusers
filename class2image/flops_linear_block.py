import torch
import torch.nn as nn
from thop import profile
import numpy as np

# 假设你已经定义了 LinearAttention 类

class LinearAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0., 
                 kernel_function=nn.ReLU, kernel_size=5):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.dwc = nn.Conv2d(in_channels=head_dim, out_channels=head_dim, kernel_size=kernel_size,
                             groups=head_dim, padding=kernel_size // 2)
        self.kernel_function = kernel_function()
        print('Linear Attention kernel_function{} kernel_size{}'.
              format(kernel_function, kernel_size))

    def forward(self, x):
        B, N, C = x.shape
        q = self.q(x)   # (B, N, C) (32, 256, 384)

        kv = self.kv(x).reshape(B, -1, 2, C).permute(2, 0, 1, 3)   # (2, B, N, C) (2, 32, 256, 384)
        k, v = kv[0], kv[1]   # (B, N, C) (32, 256, 384)

        q = self.kernel_function(q) + 1e-6   # (B, N, C) (32, 256, 384)
        k = self.kernel_function(k) + 1e-6   # (B, N, C) (32, 256, 384)

        q = q.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)   # (B, H, N, C/H) (32, 6, 256, 64)
        k = k.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)   # (B, H, N, C/H) (32, 6, 256, 64)
        v = v.reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)   # (B, H, N, C/H) (32, 6, 256, 64)

        z = 1 / (q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)   # (B, H, N, 1) (32, 6, 256, 1)
        kv = (k.transpose(-2, -1) * (N ** -0.5)) @ (v * (N ** -0.5))   # (B, H, C/H, N) @ (B, H, N, C/H) = (B, H, C/H, C/H): (32, 6, 256, 256) 
        x = q @ kv * z   # (B, H, N, C/H) @ (B, H, C/H, C/H) * (B, H, N, 1) = (B, H, N, C/H): (32, 6, 256, 64) 

        H = W = int(N ** 0.5)
        x = x.transpose(1, 2).reshape(B, N, C)   # (B, N, C): (32, 256, 384) 
        v = v.reshape(B * self.num_heads, H, W, -1).permute(0, 3, 1, 2)   # (B*H, C/H, H, W): (32*6, 64, 16, 16) 
        x = x + self.dwc(v).reshape(B, C, N).permute(0, 2, 1)   # (B, N, C): (32, 256, 384) 

        x = self.proj(x)
        x = self.proj_drop(x)

        return x

def calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L=1):
    """
    手动计算 LinearAttention 模块的 MACs（乘加操作数），并返回总的 MACs (L 层)。

    参数:
    - dim: 特征维度 C
    - num_heads: 注意力头的数量 H
    - N: 序列长度
    - kernel_size: 卷积核大小 K
    - L: 模块的层数

    返回:
    - 单层的 MACs
    - 总的 MACs（L 层的总 MACs）
    """

    # 线性层 MACs
    macs_q = N * dim * dim
    macs_kv = N * dim * 2 * dim
    macs_proj = N * dim * dim

    # 矩阵乘法 MACs
    macs_z = num_heads * N * dim // num_heads
    macs_kv_mult = num_heads * (dim // num_heads) * (dim // num_heads) * N
    macs_qk = num_heads * N * (dim // num_heads) * (dim // num_heads)
    macs_qkvz = num_heads * N * (dim // num_heads) * (dim // num_heads)

    # 卷积层 MACs
    H_out = W_out = int(np.sqrt(N))
    macs_dwc = num_heads * H_out * W_out * kernel_size * kernel_size * (dim // num_heads)

    # 单层的总 MACs
    single_layer_macs = macs_q + macs_kv + macs_proj + macs_z + macs_kv_mult + macs_qk + macs_qkvz + macs_dwc

    # 总 MACs = 单层 MACs * L
    total_macs = single_layer_macs * L

    return single_layer_macs, total_macs


B = 1
N = 256
kernel_size = 5

# DiT-S
L = 12  # 假设 L 层
dim = 384
num_heads = 6
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"DiT-S: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"DiT-S: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 201, MODEL 101: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 1
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 201, MODEL 101 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 201, MODEL 101 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 202, MODEL 102: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 2
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 202, MODEL 102 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 202, MODEL 102 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 203, MODEL 103: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 3
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 203, MODEL 103 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 203, MODEL 103 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 204, MODEL 104: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 6
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 204, MODEL 104 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 204, MODEL 104 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 205, MODEL 105: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 12
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 205, MODEL 105 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 205, MODEL 105 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 206, MODEL 106: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 24
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 206, MODEL 106 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 206, MODEL 106 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 207, MODEL 107: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 48
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 207, MODEL 107 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 207, MODEL 107 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 208, MODEL 108: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 96
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 208, MODEL 108 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 208, MODEL 108 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 209, MODEL 109: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 192
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 209, MODEL 109 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 209, MODEL 109 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 210, MODEL 110: Small
L = 12  # 假设 L 层
dim = 384
num_heads = 384
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 210, MODEL 110 Small: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 210, MODEL 110 Small: Total MACs for {L} layers: {total_macs / 1e9} GMACs")


# DiT-B
L = 12  # 假设 L 层
dim = 768
num_heads = 12
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"DiT-B: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"DiT-B: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 201, MODEL 101: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 1
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 201, MODEL 101 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 201, MODEL 101 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 202, MODEL 102: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 2
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 202, MODEL 102 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 202, MODEL 102 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 203, MODEL 103: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 3
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 203, MODEL 103 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 203, MODEL 103 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 204, MODEL 104: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 6
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 204, MODEL 104 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 204, MODEL 104 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 205, MODEL 105: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 12
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 205, MODEL 105 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 205, MODEL 105 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 206, MODEL 106: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 24
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 206, MODEL 106 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 206, MODEL 106 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 207, MODEL 107: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 48
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 207, MODEL 107 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 207, MODEL 107 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 208, MODEL 108: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 96
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 208, MODEL 108 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 208, MODEL 108 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 209, MODEL 109: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 192
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 209, MODEL 109 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 209, MODEL 109 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 210, MODEL 110: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 384
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 210, MODEL 110 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 210, MODEL 110 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 211, MODEL 111: Base
L = 12  # 假设 L 层
dim = 768
num_heads = 768
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 211, MODEL 111 Base: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 211, MODEL 111 Base: Total MACs for {L} layers: {total_macs / 1e9} GMACs")


# DiT-L
L = 24  # 假设 L 层
dim = 1024
num_heads = 16
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"DiT-L: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"DiT-L: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 201, MODEL 101: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 1
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 201, MODEL 101 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 201, MODEL 101 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 202, MODEL 102: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 2
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 202, MODEL 102 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 202, MODEL 102 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 203, MODEL 103: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 4
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 203, MODEL 103 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 203, MODEL 103 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 204, MODEL 104: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 8
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 204, MODEL 104 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 204, MODEL 104 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 205, MODEL 105: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 16
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 205, MODEL 105 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 205, MODEL 105 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 206, MODEL 106: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 32
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 206, MODEL 106 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 206, MODEL 106 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 207, MODEL 107: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 64
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 207, MODEL 107 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 207, MODEL 107 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 208, MODEL 108: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 128
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 208, MODEL 108 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 208, MODEL 108 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 209, MODEL 109: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 256
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 209, MODEL 109 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 209, MODEL 109 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 210, MODEL 110: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 512
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 210, MODEL 110 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 210, MODEL 110 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 211, MODEL 111: Large
L = 24  # 假设 L 层
dim = 1024
num_heads = 1024
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 211, MODEL 111 Large: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 211, MODEL 111 Large: Total MACs for {L} layers: {total_macs / 1e9} GMACs")


# DiT-XL
L = 28  # 假设 L 层
dim = 1152
num_heads = 16
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"DiT-XL: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"DiT-XL: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 201, MODEL 101: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 1
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 201, MODEL 101 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 201, MODEL 101 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 202, MODEL 102: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 2
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 202, MODEL 102 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 202, MODEL 102 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 203, MODEL 103: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 4
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 203, MODEL 103 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 203, MODEL 103 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 204, MODEL 104: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 8
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 204, MODEL 104 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 204, MODEL 104 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 205, MODEL 105: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 16
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 205, MODEL 105 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 205, MODEL 105 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 206, MODEL 106: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 36
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 206, MODEL 106 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 206, MODEL 106 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 207, MODEL 107: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 72
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 207, MODEL 107 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 207, MODEL 107 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 208, MODEL 108: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 144
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 208, MODEL 108 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 208, MODEL 108 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 209, MODEL 109: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 288
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 209, MODEL 109 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 209, MODEL 109 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 210, MODEL 110: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 576
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 210, MODEL 110 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 210, MODEL 110 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")

# MODEL 211, MODEL 111: XLarge
L = 28  # 假设 L 层
dim = 1152
num_heads = 1152
# 计算 MACs
single_layer_macs, total_macs = calculate_linear_attention_macs(dim, num_heads, N, kernel_size, L)
input_tensor = torch.randn(B, N, dim)
# 初始化 LinearAttention 模块
linear_attention = LinearAttention(dim=dim, num_heads=num_heads, kernel_function=nn.ReLU, kernel_size=kernel_size)
# 计算 Params
flops, params = profile(linear_attention, inputs=(input_tensor,))
total_params = params * L
print(f"MODEL 211, MODEL 111 XLarge: Total Params for {L} layers: {total_params / 1e6} MParams")
print(f"MODEL 211, MODEL 111 XLarge: Total MACs for {L} layers: {total_macs / 1e9} GMACs")






