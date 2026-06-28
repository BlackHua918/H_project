# coding: gbk
from ultralytics import YOLO
# import torch # 转换 ONNX 时不一定需要直接 import torch

# --- 1. 加载 YOLOv8 模型 ---
model_path = 'F:\\YAMINDIANZU\\zhimindianzi\\data_results\\train29\\weights\\best.pt' # 您的 .pt 文件路径
#map_location='cpu' 确保模型加载到 CPU，这对于导出过程通常更稳定
model = YOLO(model_path, task='detect') # 使用 ultralytics 库加载模型，task='detect' 明确指定是检测任务

# --- 2. 导出为 ONNX 格式 ---
# YOLOv8 的 export 方法内部会处理模型转换逻辑
onnx_model_path = 'F:\\yaminappnew\\ONNX\\converted_model_yolo8.onnx' # <--- 修改：包含完整文件名和 .onnx 扩展名
opset_version = 11 # ONNX 操作集版本，11 是一个常用且兼容性较好的版本

# 调用 export 方法
success = model.export(
    format='onnx',          # <--- 指定导出格式为 ONNX
    opset=opset_version,    # 指定 ONNX opset 版本
    # simplify=True,        # 可选：是否简化模型 (通常默认启用)
    # dynamic=True,         # 可选：是否导出动态尺寸模型 (batch, height, width 可变)
    # half=False,           # 可选：是否导出为 FP16 (默认 FP32)
    # int8=False,           # 可选：是否导出为 INT8 (需要额外校准数据)
    # workspace=4,          # 可选：TensorRT 引擎构建时的工作空间大小 (GB)
    # batch=1,              # 可选：指定导出时的 batch size
    imgsz=640,            # 可选：指定导出时的图像尺寸 (如果与训练时不同)
)

if success:
    print(f"YOLOv8 模型已成功转换为 ONNX 格式并保存至: {onnx_model_path}")
    print("现在您可以在上位机应用中使用 OpenCV 加载此 ONNX 模型进行推理。")
else:
    print("模型转换失败，请检查控制台输出的错误信息。")

# --- 3. (可选) 验证生成的 ONNX 模型 ---
# 如果转换成功，您可以使用 onnx 库来验证模型结构
# try:
#     import onnx
#     onnx_model = onnx.load(onnx_model_path)
#     onnx.checker.check_model(onnx_model) # 检查模型是否有效
#     print("生成的 ONNX 模型通过了有效性检查。")
# except Exception as e:
#     print(f"验证 ONNX 模型时出错: {e}")