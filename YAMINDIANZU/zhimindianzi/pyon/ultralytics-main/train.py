
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from ultralytics import YOLO

# if __name__ == '__main__':
#     model = YOLO("yolov8s.pt")
#     results = model.train(
#         data="F:/YAMINDIANZU/zhimindianzi/NEW928/data.yaml",
#         batch=2,          # 增大批次（根据GPU内存调整） 可以使用梯度累计，不增加显存
#         epochs=255,         # 增加训练轮次  
#         imgsz=640,         # 增大分辨率（提升精度）
#         device="0",
#         lr0=0.001,          # 恢复默认学习率  可以使用动态调整学习率
#         optimizer="SGD",   # 显式指定优化器  数据集较小的话可以尝试ADam优化器 收敛更快，泛化能力稍微差一点
#         momentum=0.937,      # 动量优化器参数 加速SGD收敛，减小震荡 可能陷入局部最优
#         weight_decay=0.0005,      #小更稳 权重衰减（L2正则化）用于防止过拟合，通过惩罚较大的权重值。
#         #patience=20,       # 启用早停
#         project="F:/YAMINDIANZU/zhimindianzi/data_results",
#         workers=4,         # 启用多进程数据加载
#        # exist_ok=False      # 允许覆盖已有实验
#         warmup_epochs=5,    # 增加warmup轮数（默认通常为3，根据需求调整）
#         warmup_momentum=0.8, # warmup阶段的动量（可选，与optimizer相关）
#         warmup_bias_lr=0.1,  # warmup阶段bias的学习率权重（可选）

#         amp=True,               # 2. 混合精度加速
#         cos_lr=True,            # 3. 官方余弦开关（源码版也认）
#         close_mosaic=10,        # 4. 最后 10 epoch 关 mosaic，稳收敛
#         exist_ok=False,         # 5. 防止误覆盖旧实验
#     )

model = YOLO("F:/YAMINDIANZU/train5/weights/best.pt")
 
# Export the model,参数opset为导出版本，dynamic=True表示输入图片是否可以是动态的，反之则限制为一定尺寸，imgsz即是限定尺寸为640x640（没有onnx就pip install onnx）
model.export(format="onnx", opset=12, simplify=True, dynamic=False, imgsz=640)


"""



from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("F:/YAMINDIANZU/zhimindianzi/data_results/train20/weights/last.pt")
    results = model.train(
        data="F:/YAMINDIANZU/zhimindianzi/NEW923/data.yaml",
        batch=2,# 批处理大小
        epochs=400,
        imgsz=640,
        device="0",
       # patience=10,
        lr0=0.001,
       # optimizer="AdamW",
        project="F:/YAMINDIANZU/zhimindianzi/data_results",
        workers=0  # 如果仍报错，尝试降低 workers 数值
    )
"""
""""""
"""
from ultralytics import YOLO
if __name__ == '__main__':
    model = YOLO("yolov8s.pt")
    results = model.train(
        data="F:/YAMINDIANZU/zhimindianzi/NEW928/data.yaml",
        epochs=255,             # 先观察 30
        imgsz=640,
        device="0",
        batch=2,
        #lr0=5e-6,              # 1. 再砍 LR
        #lrf=5e-7,
        lr0=0.001,
        momentum=0.98,
        weight_decay=0.001,    # 2. 加重正则
        close_mosaic=80,       # 3. 早关增强
        mixup=0.0,
        box=12.0,
        cls=2.0,
        patience=0,
        project="F:/YAMINDIANZU/zhimindianzi/data_results",
        #  name="best_ovf_fix"
    )
    """
"""
if __name__ == '__main__':
    model = YOLO("F:/YAMINDIANZU/zhimindianzi/pyon/ultralytics-main/ultralytics/cfg/models/v8/yolov8.yaml", verbose=True)
    model.train(data="F:/zhimindianzi/robotflow2/data.yaml", batch=16, epochs=80, imgsz=480, device="0", patience=10, lr0=0.001, optimizer="AdamW", project="F:/zhimindianzi/pyon/ultralytics-main/runs/detect", workers=0)







    results = model.train(data="data.yaml", epochs=50, imgsz=640, device="mps")  # Mac M1/M2
    results = model.train(data="data.yaml", epochs=50, imgsz=640, device="cuda") # NVIDIA GPU
    results = model.train(data="data.yaml", epochs=50, imgsz=640, device="cpu")  # 通用模式


import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

# 设置 GPU 内存增长
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ 使用 GPU 进行训练")
    except RuntimeError as e:
        print(e)

# 加载数据集（假设是文件夹结构）
# train_dir = r'F:\zhimindianzi/roboflow/train'
#val_dir = r'F:\zhimindianzi/roboflow/
# valid'


img_size = (224, 224)
batch_size = 32

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode='categorical',
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode='categorical',
)

# 构建模型（简单 CNN）
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(img_size[0], img_size[1], 3)),
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(train_ds.class_names), activation='softmax')
])

# 编译模型
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])

# 开始训练
model.fit(train_ds, validation_data=val_ds, epochs=50)

# 保存模型
model.save("my_model.h5")
print("✅ 模型已保存为 my_model.h5")
"""













































