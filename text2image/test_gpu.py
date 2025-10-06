import torch
print(torch.cuda.is_available())  # 输出 True 表示有 GPU 可用
print(torch.cuda.device_count())  # 输出 GPU 数量
print(torch.cuda.get_device_name(0))  # 输出第一个 GPU 的名称
