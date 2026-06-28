from PIL import Image
import os

def resize_images(input_dir, output_dir, target_size=(640, 640), fill_color=(0, 0, 0)):
    """
    将图片调整为指定尺寸，保持宽高比并填充空白区域
    
    参数:
    input_dir: 输入图片目录
    output_dir: 输出图片目录
    target_size: 目标尺寸，默认为 (480, 480)
    fill_color: 填充颜色，默认为黑色
    """
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # 遍历所有图片文件
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            try:
                # 打开图片
                img_path = os.path.join(input_dir, filename)
                img = Image.open(img_path)
                
                # 计算调整后的尺寸（保持宽高比）
                width, height = img.size
                ratio = min(target_size[0]/width, target_size[1]/height)
                new_size = (int(width * ratio), int(height * ratio))
                
                # 调整大小
                img = img.resize(new_size, Image.LANCZOS)
                
                # 创建黑色背景并居中粘贴
                new_img = Image.new('RGB', target_size, fill_color)
                new_img.paste(img, ((target_size[0]-new_size[0])//2, (target_size[1]-new_size[1])//2))
                
                # 保存图片
                output_path = os.path.join(output_dir, filename)
                new_img.save(output_path)
                print(f"已处理: {filename}")
                
            except Exception as e:
                print(f"处理失败: {filename}, 错误: {e}")

# 使用示例
input_directory = r"F:/压敏电阻检测/压敏电阻图像/9.18"  # 替换为你的输入目录
output_directory = r"F:/YAMINDIANZU/数据集"  # 替换为你的输出目录
resize_images(input_directory, output_directory)