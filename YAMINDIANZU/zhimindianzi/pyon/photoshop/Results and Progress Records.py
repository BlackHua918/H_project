from ultralytics import YOLO
import cv2
import numpy as np
import time
import os
import torch

def predict_image(model_path, image_path, conf_threshold=0.25, save_result=True, show_result=True):
    """
    使用训练好的YOLO模型预测图片

    Args:
        model_path (str): 训练好的模型文件路径 (.pt文件)
        image_path (str): 要预测的图片路径
        conf_threshold (float): 检测置信度阈值, 默认0.25
        save_result (bool): 是否保存带检测框的结果图片, 默认True
        show_result (bool): 是否显示结果图片, 默认True
    """
    # 首先检查文件是否存在
    if not os.path.exists(image_path):
        print(f"错误：图片文件不存在 - {image_path}")
        return None
    if not os.path.exists(model_path):
        print(f"错误：模型文件不存在 - {model_path}")
        return None

    # 加载训练好的模型
    model = YOLO(model_path)

    # 进行预测
    results = model.predict(
        source=image_path,
        save=save_result,      # 保存结果图片
        show=show_result,      # 显示结果图片
        imgsz=640,             # 输入图像尺寸 (YOLOv8默认)
        conf=conf_threshold,   # 置信度阈值
        device='0'             # 使用GPU
    )

    # 处理并打印检测结果
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"错误：无法读取图片 - {image_path}")
        return results

    image_height, image_width = original_image.shape[:2]

    for result in results:
        boxes = result.boxes  # 获取边界框信息
        if boxes is not None and len(boxes) > 0:
            print(f"在图片 {image_path} 中检测到 {len(boxes)} 个目标:")
            for i, box in enumerate(boxes):
                # 获取类别信息
                class_id = int(box.cls)
                class_name = result.names[class_id]
                confidence = box.conf.item()

                # 获取边界框坐标 (格式为 [x1, y1, x2, y2])
                box_coords = box.xyxy[0].cpu().numpy()  # 转换为numpy数组
                x1, y1, x2, y2 = map(int, box_coords)

                # 计算边界框的宽高 (像素)
                bbox_width = x2 - x1
                bbox_height = y2 - y1

                # 计算边界框的周长和面积 (像素)
                perimeter_px = 2 * (bbox_width + bbox_height)
                area_px = bbox_width * bbox_height

                print(f"  目标 {i+1}:")
                print(f"    类别: {class_name}")
                print(f"    置信度: {confidence:.3f}")
                print(f"    边界框坐标 (像素): [x1={x1}, y1={y1}, x2={x2}, y2={y2}]")
                print(f"    边界框尺寸 (像素): 宽={bbox_width}, 高={bbox_height}")
                print(f"    边界框周长 (像素): {perimeter_px}")
                print(f"    边界框面积 (像素): {area_px}")

                # 如果需要计算物理尺寸 (需要知道相机参数或参考物尺寸)
                # physical_width_cm = (bbox_width * real_world_reference_width_cm) / reference_pixel_width
                # physical_height_cm = (bbox_height * real_world_reference_height_cm) / reference_pixel_height
                # physical_perimeter_cm = 2 * (physical_width_cm + physical_height_cm)

        else:
            print(f"在图片 {image_path} 中未检测到任何目标。")

    return results

if __name__ == '__main__':
    # --- 请根据您的实际情况修改以下路径 ---
    # 您训练好的模型路径
    model_path = r'E:/YAMIN/D/yolov8s_D4/weights/best.pt'

    # 您要预测的图片路径 - 修正：去掉多余的双引号
    image_path = r'E:/YAMIN/图片1.png'

    # --- 可选参数 ---
    confidence_threshold = 0.25  # 调整置信度阈值，过滤低置信度检测

    print(f"模型路径: {model_path}")
    print(f"图片路径: {image_path}")
    print(f"文件是否存在: {os.path.exists(image_path)}")

    # 执行预测
    results = predict_image(
        model_path=model_path,
        image_path=image_path,
        conf_threshold=confidence_threshold,
        save_result=True,  # 设置为 False 则不保存结果图片
        show_result=True   # 设置为 False 则不弹窗显示结果图片
    )