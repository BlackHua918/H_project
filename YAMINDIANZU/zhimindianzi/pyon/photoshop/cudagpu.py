import os
import subprocess
import platform
import glob

def run_command(cmd):
    """运行命令并返回输出"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        return None
    except FileNotFoundError:
        return None

def find_qt_versions():
    system = platform.system().lower()
    print(f"操作系统: {system}")
    print("=" * 50)
    
    # 常见Qt安装路径（可根据你的安装调整）
    if system == "windows":
        qt_paths = [
            r"C:\Qt",
            os.path.expanduser(r"~\Qt"),
            r"C:\Program Files\Qt",
            os.path.expanduser(r"%USERPROFILE%\Qt")
        ]
    elif system == "linux":
        qt_paths = [
            "/usr/lib/qt",
            "/usr/local/Qt",
            "/opt/Qt",
            os.path.expanduser("~/.Qt")
        ]
    elif system == "darwin":  # macOS
        qt_paths = [
            "/usr/local/Qt",
            "/opt/Qt",
            os.path.expanduser("~/Qt"),
            "/Library/Frameworks"
        ]
    else:
        qt_paths = ["/usr/lib/qt", "/opt/Qt", os.path.expanduser("~/.Qt")]
    
    found_versions = []
    
    # 方法1: 搜索qmake可执行文件
    print("正在搜索qmake工具...")
    if system == "windows":
        qmake_patterns = ["**/qmake.exe", "**/Qt*/bin/qmake.exe"]
    else:
        qmake_patterns = ["**/qmake", "**/Qt*/bin/qmake"]
    
    for pattern in qmake_patterns:
        for qmake_path in glob.glob(pattern, recursive=True):
            version_output = run_command(f'"{qmake_path}" -version')
            if version_output:
                lines = version_output.split('\n')
                qmake_ver = lines[0] if lines else "未知"
                qt_ver = lines[1] if len(lines) > 1 else "未知"
                found_versions.append({
                    'path': qmake_path,
                    'qmake_version': qmake_ver,
                    'qt_version': qt_ver
                })
                print(f"找到: {qmake_path}")
                print(f"  QMake版本: {qmake_ver}")
                print(f"  Qt版本: {qt_ver}")
                print()
    
    # 方法2: 搜索目录中的版本文件夹
    print("正在搜索Qt安装目录...")
    for base_path in qt_paths:
        if os.path.exists(base_path):
            for item in os.listdir(base_path):
                item_path = os.path.join(base_path, item)
                if os.path.isdir(item_path) and ('Qt' in item or any(v in item for v in ['5.', '6.'])):
                    # 尝试在bin目录找qmake
                    bin_dir = os.path.join(item_path, 'bin')
                    if os.path.exists(bin_dir):
                        qmake_path = os.path.join(bin_dir, 'qmake' + '.exe' if system == "windows" else '')
                        version_output = run_command(f'"{qmake_path}" -version')
                        if version_output:
                            lines = version_output.split('\n')
                            qt_ver = lines[1] if len(lines) > 1 else item  # fallback to folder name
                            found_versions.append({
                                'path': item_path,
                                'folder_version': item,
                                'qt_version': qt_ver
                            })
                            print(f"找到目录: {item_path}")
                            print(f"  版本: {qt_ver}")
                            print()
    
    if not found_versions:
        print("未找到Qt安装。可能路径不对，或Qt未添加到PATH。")
        print("提示: 手动检查常见路径，或运行 'where qmake' (Windows) / 'which qmake' (Linux/Mac)。")
    
    return found_versions

if __name__ == "__main__":
    find_qt_versions()