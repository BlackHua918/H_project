
"""
import torch
print(torch.version.cuda)  # 应输出 "11.8"
print(torch.cuda.get_arch_list())  # 应显示 GPU 架构（如 'sm_86' 对应 RTX 30/40 系列）

from ultralytics import YOLO

model = YOLO("yolov8s.pt")  # 加载预训练模型
print(model.model.model)    # 打印Backbone和Neck结构"""

import torch
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Number of GPUs:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Current GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))