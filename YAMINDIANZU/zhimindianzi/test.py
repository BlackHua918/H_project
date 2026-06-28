import cv2
import numpy as np
import sys

def nothing(x):
    pass

# 图片路径
image_path = "F:/STM32Project/DIANSAI512/pthoto/shjui.jpg"

img = cv2.imread(image_path)
if img is None:
    print(f"错误：无法读取图片 '{image_path}'")
    sys.exit(1)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# ========================
# ✅ 关键修复：创建窗口时允许自由缩放（显示完整原图）
# ========================
cv2.namedWindow('Adjust', cv2.WINDOW_NORMAL)
cv2.namedWindow('Original', cv2.WINDOW_NORMAL)  # 原图窗口可缩放
cv2.namedWindow('Mask', cv2.WINDOW_NORMAL)      # 二值图窗口可缩放

# 创建滑块
cv2.createTrackbar('H_low', 'Adjust', 0, 180, nothing)
cv2.createTrackbar('H_high', 'Adjust', 180, 180, nothing)
cv2.createTrackbar('S_low', 'Adjust', 0, 255, nothing)
cv2.createTrackbar('S_high', 'Adjust', 255, 255, nothing)
cv2.createTrackbar('V_low', 'Adjust', 0, 255, nothing)
cv2.createTrackbar('V_high', 'Adjust', 255, 255, nothing)

cv2.setTrackbarPos('H_low', 'Adjust', 0)
cv2.setTrackbarPos('H_high', 'Adjust', 10)
cv2.setTrackbarPos('S_low', 'Adjust', 100)
cv2.setTrackbarPos('S_high', 'Adjust', 255)
cv2.setTrackbarPos('V_low', 'Adjust', 100)
cv2.setTrackbarPos('V_high', 'Adjust', 255)

print("开始调参，按 ESC 键退出")

while True:
    h_low = cv2.getTrackbarPos('H_low', 'Adjust')
    h_high = cv2.getTrackbarPos('H_high', 'Adjust')
    s_low = cv2.getTrackbarPos('S_low', 'Adjust')
    s_high = cv2.getTrackbarPos('S_high', 'Adjust')
    v_low = cv2.getTrackbarPos('V_low', 'Adjust')
    v_high = cv2.getTrackbarPos('V_high', 'Adjust')

    mask = cv2.inRange(hsv, (h_low, s_low, v_low), (h_high, s_high, v_high))

    cv2.imshow('Original', img)
    cv2.imshow('Mask', mask)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()

# import cv2
# import numpy as np
# import sys

# def nothing(x):
#     pass

# # ==================== 图片路径 ====================
# image_path = "F:/STM32Project/DIANSAI512/pthoto/7ba47827605bff5dd6523a7b596a036e.png"
# # ================================================

# # 使用 imdecode 支持中文路径
# try:
#     with open(image_path, 'rb') as f:
#         data = np.frombuffer(f.read(), dtype=np.uint8)
#     img = cv2.imdecode(data, cv2.IMREAD_COLOR)
#     if img is None:
#         raise ValueError
#     print("图片加载成功")
# except:
#     print(f"错误：无法读取图片 '{image_path}'")
#     sys.exit(1)

# hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# # 创建窗口
# cv2.namedWindow('Thresholds')
# cv2.resizeWindow('Thresholds', 600, 400)

# # ---------------- HSV 滑动条 ----------------
# cv2.createTrackbar('H_low', 'Thresholds', 0, 180, nothing)
# cv2.createTrackbar('H_high', 'Thresholds', 180, 180, nothing)
# cv2.createTrackbar('S_low', 'Thresholds', 0, 255, nothing)
# cv2.createTrackbar('S_high', 'Thresholds', 255, 255, nothing)
# cv2.createTrackbar('V_low', 'Thresholds', 0, 255, nothing)
# cv2.createTrackbar('V_high', 'Thresholds', 255, 255, nothing)

# # ---------------- RGB 滑动条 ----------------
# cv2.createTrackbar('R_low', 'Thresholds', 0, 255, nothing)
# cv2.createTrackbar('R_high', 'Thresholds', 255, 255, nothing)
# cv2.createTrackbar('G_low', 'Thresholds', 0, 255, nothing)
# cv2.createTrackbar('G_high', 'Thresholds', 255, 255, nothing)
# cv2.createTrackbar('B_low', 'Thresholds', 0, 255, nothing)
# cv2.createTrackbar('B_high', 'Thresholds', 255, 255, nothing)

# # 可选：设置初始值（例如识别红色物体）
# # HSV 红色初始
# cv2.setTrackbarPos('H_low', 'Thresholds', 0)
# cv2.setTrackbarPos('H_high', 'Thresholds', 10)
# cv2.setTrackbarPos('S_low', 'Thresholds', 100)
# cv2.setTrackbarPos('S_high', 'Thresholds', 255)
# cv2.setTrackbarPos('V_low', 'Thresholds', 100)
# cv2.setTrackbarPos('V_high', 'Thresholds', 255)

# # RGB 红色初始：R > 150, G < 80, B < 80
# cv2.setTrackbarPos('R_low', 'Thresholds', 150)
# cv2.setTrackbarPos('R_high', 'Thresholds', 255)
# cv2.setTrackbarPos('G_low', 'Thresholds', 0)
# cv2.setTrackbarPos('G_high', 'Thresholds', 80)
# cv2.setTrackbarPos('B_low', 'Thresholds', 0)
# cv2.setTrackbarPos('B_high', 'Thresholds', 80)

# print("开始调参，按 ESC 退出")
# print("窗口显示：HSV_mask | RGB_mask | Fusion_mask (AND)")

# while True:
#     # 获取 HSV 阈值
#     h_low = cv2.getTrackbarPos('H_low', 'Thresholds')
#     h_high = cv2.getTrackbarPos('H_high', 'Thresholds')
#     s_low = cv2.getTrackbarPos('S_low', 'Thresholds')
#     s_high = cv2.getTrackbarPos('S_high', 'Thresholds')
#     v_low = cv2.getTrackbarPos('V_low', 'Thresholds')
#     v_high = cv2.getTrackbarPos('V_high', 'Thresholds')

#     # 获取 RGB 阈值
#     r_low = cv2.getTrackbarPos('R_low', 'Thresholds')
#     r_high = cv2.getTrackbarPos('R_high', 'Thresholds')
#     g_low = cv2.getTrackbarPos('G_low', 'Thresholds')
#     g_high = cv2.getTrackbarPos('G_high', 'Thresholds')
#     b_low = cv2.getTrackbarPos('B_low', 'Thresholds')
#     b_high = cv2.getTrackbarPos('B_high', 'Thresholds')

#     # 计算 HSV 掩膜（注意红色需要用两段合并）
#     mask_hsv_red1 = cv2.inRange(hsv, (0, s_low, v_low), (h_high, s_high, v_high))
#     # 如果 H_low 很小且 H_high 较大，说明用户想要一个连续范围，则只用一个范围
#     # 这里为了支持红色两端，当 H_low <= 10 且 H_high >= 170 时，自动添加第二段（170-180）
#     if h_low <= 10 and h_high >= 170:
#         mask_hsv_red2 = cv2.inRange(hsv, (170, s_low, v_low), (180, s_high, v_high))
#         mask_hsv = cv2.bitwise_or(mask_hsv_red1, mask_hsv_red2)
#     else:
#         mask_hsv = mask_hsv_red1

#     # 计算 RGB 掩膜
#     mask_rgb = cv2.inRange(img, (b_low, g_low, r_low), (b_high, g_high, r_high))

#     # 融合掩膜 (AND)
#     mask_fusion = cv2.bitwise_and(mask_hsv, mask_rgb)

#     # 显示三个掩膜
#     cv2.imshow('HSV_mask', mask_hsv)
#     cv2.imshow('RGB_mask', mask_rgb)
#     cv2.imshow('Fusion_mask (AND)', mask_fusion)
#     # 可选：显示原图
#     cv2.imshow('Original', img)

#     # 在控制台打印当前阈值（便于记录）
#     print(f"HSV: H={h_low}-{h_high} S={s_low}-{s_high} V={v_low}-{v_high} | "
#           f"RGB: R={r_low}-{r_high} G={g_low}-{g_high} B={b_low}-{b_high}", end='\r')

#     if cv2.waitKey(1) & 0xFF == 27:
#         break

# cv2.destroyAllWindows()