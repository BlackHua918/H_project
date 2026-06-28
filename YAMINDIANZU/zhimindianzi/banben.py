import torch
import subprocess

# 获取 CUDA 版本
try:
    cuda_version = torch.version.cuda
except:
    cuda_version = "无法获取 PyTorch 的 CUDA 版本"

# 获取 PyTorch 版本
pytorch_version = torch.__version__

# 获取系统 CUDA 版本（如果安装了 nvcc）
try:
    result = subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
    nvcc_output = result.stdout
    # 提取版本号
    for line in nvcc_output.split('\n'):
        if 'release' in line:
            system_cuda = line.strip()
            break
    else:
        system_cuda = "未找到 nvcc 版本信息"
except FileNotFoundError:
    system_cuda = "未安装 nvcc（系统 CUDA 工具包）"
except Exception as e:
    system_cuda = f"获取系统 CUDA 版本时出错: {e}"

# 检查 CUDA 是否可用
cuda_available = torch.cuda.is_available()
cuda_device_count = torch.cuda.device_count() if cuda_available else 0

# 打印信息
print("=" * 50)
print("PyTorch 和 CUDA 版本信息")
print("=" * 50)
print(f"PyTorch 版本: {pytorch_version}")
print(f"PyTorch 编译时 CUDA 版本: {cuda_version}")
print(f"系统 CUDA 版本 (nvcc): {system_cuda}")
print(f"CUDA 是否可用: {cuda_available}")
print(f"可用 GPU 数量: {cuda_device_count}")

if cuda_available and cuda_device_count > 0:
    for i in range(cuda_device_count):
        device_name = torch.cuda.get_device_name(i)
        print(f"GPU {i}: {device_name}")
        
print("=" * 50)