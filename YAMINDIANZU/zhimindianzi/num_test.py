import cv2
import time
import os
import torch
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont  # 确保导入 ImageFont
import numpy as np
class YOLODetector:
    def __init__(self, model_path, device='auto'):
        """初始化 YOLO 检测器"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
            
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
        self.model = YOLO(model_path).to(self.device)
        self.class_names = self.model.names
        print(f" 模型加载成功: {model_path} | 设备: {self.device}")
        
    def detect_image(self, image_path, conf=0.5, save=True, show=False):
        """检测单张图片"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片不存在: {image_path}")
            
        results = self.model(image_path, conf=conf, save=save, show=show)
        detections = []
        
        for box in results[0].boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            xyxy = [round(x) for x in box.xyxy.tolist()[0]]
            detections.append({
                'class_id': cls_id,
                'class_name': self.class_names[cls_id],
                'confidence': conf,
                'box': xyxy
            })
            
        return detections
        
    def detect_camera(self, camera_id=0, conf=0.25, show=True, fps_limit=30):
        """实时摄像头检测"""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            raise IOError(f"无法打开摄像头 {camera_id}")
            
        print(f"摄像头 {camera_id} 已启动，按 'q' 退出")
        prev_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("读取帧失败，尝试重新连接...")
                    cap.release()
                    cap = cv2.VideoCapture(camera_id)
                    continue
                    
                results = self.model(frame, conf=conf, verbose=False)
                annotated_frame = results[0].plot(line_width=2)
                
                # 计算 FPS
                current_time = time.time()
                delta_time = current_time - prev_time
                fps = 1.0 / delta_time if delta_time > 0 else 0.0
                prev_time = current_time
                
                # 绘制中文文本
                annotated_frame = self.cv2_put_chinese_text(
                    annotated_frame,
                    f"FPS: {fps:.1f}",
                    (10, 30),
                    font_scale=0.8,
                    color=(0, 255, 0),
                    thickness=2
                )
                
                if len(results[0].boxes) > 0:
                    annotated_frame = self.cv2_put_chinese_text(
                        annotated_frame,
                        f"检测到 {len(results[0].boxes)} 个目标",
                        (10, 60),
                        font_scale=0.7,
                        color=(0, 0, 255),
                        thickness=2
                    )
                
                if show:
                    cv2.imshow("YOLOv8 实时检测", annotated_frame)
                    
                if cv2.waitKey(1) == ord('q'):
                    break
                
        except Exception as e:
            print(f"❌ 运行异常: {str(e)}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("程序已安全退出")
    
    def cv2_put_chinese_text(self, img, text, position, font_scale=1, color=(0, 255, 0), thickness=2):
        """在OpenCV图像上绘制中文文本（兼容新版Pillow）"""
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 使用默认字体（可能不支持所有中文，需系统字体支持）
        try:
            font = ImageFont.load_default()
            
            # ---------------- 关键修改：兼容新版Pillow ----------------
            # 旧方法（已弃用）：text_width, text_height = draw.textsize(text, font=font)
            # 新方法：使用 getbbox() 获取文本边界框
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
            # ----------------------------------------------------------
            
            x, y = position
            draw.text(
                (x, y - text_height),  # 调整Y坐标避免文字被截断
                text,
                font=font,
                fill=(color[2], color[1], color[0]),  # BGR转RGB
                align="left"
            )
            
        except Exception as e:
            print(f"绘制中文文本失败: {e}")
            # 备用方案：绘制英文文本
            draw.text(
                position,
                f"FPS: {font_scale:.1f}" if "FPS" in text else f"Detections: {font_scale}",
                font=font,
                fill=(color[2], color[1], color[0])
            )
            
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    model_path = r"F:/zhimindianzi/pyon/ultralytics-main/runs/detect/train39/weights/best.pt"
    
    try:
        detector = YOLODetector(model_path)
        mode = input("请选择检测模式 (1: 图片检测, 2: 摄像头实时检测): ")
        
        if mode == '1':
            image_path = input("请输入图片路径: ")
            detections = detector.detect_image(image_path, conf=0.25, save=True, show=True)
            print("\n检测结果:")
            for det in detections:
                print(f"{det['class_name']}: {det['confidence']:.2f}, 坐标: {det['box']}")
                
        elif mode == '2':
            camera_id = int(input("请输入摄像头ID (默认0): ") or "0")
            detector.detect_camera(camera_id, conf=0.6, fps_limit=30)
            
        else:
            print("无效选择")
            
    except KeyboardInterrupt:
        print("\n用户中断程序")