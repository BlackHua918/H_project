"""
import numpy as np
import cv2
img=cv2.imread('1.jpg',cv2.IMREAD_UNCHANGED)
cv2.namedWindow('img',cv2.WINDOW_AUTOSIZE)
cv2.imshow('img',img)
cv2.waitKey(0)
cv2.destroyAllWindows()
"""

import pandas as pd
import numpy as np

# Step 1: 读取数据
# 假设你的数据文件为 '附件1 校园微农场土壤指标.xlsx'
df = pd.read_excel('附件1 校园微农场土壤指标.xlsx', sheet_name='土壤指标')

# Step 2: 数据预处理
# 去除无关列（如“学院”和空列）
# 这里假设数据列名是 ['学院', '水分', '电导率', '氮', '磷', '钾', '肥力']
# 如果实际列名不同，请根据实际情况调整
# 修复列名中的拼写错误 '电导率' 而不是 '电电率'
df.columns = ['学院', '水分', '电导率', '氮', '磷', '钾', '肥力']

# 提取关键指标
data = df[['水分', '电导率', '氮', '磷', '钾', '肥力']].values

# Step 3: 正向化处理（统一最大化方向）
# 氮、磷、钾、肥力：越大越好 → 直接归一化
# 电导率：越小越好 → 转换为 1 - x/max(x)
# 水分：适中偏好型（理想范围20%~30%）

def normalize(x, ideal_min=20, ideal_max=30):
    # 电导率归一化（越小越好）
    x_conductivity = 1 - x[:, 1] / np.max(x[:, 1])
    
    # 氮、磷、钾、肥力归一化（越大越好）
    x_others = (x[:, 2:] - np.min(x[:, 2:], axis=0)) / (np.max(x[:, 2:], axis=0) - np.min(x[:, 2:], axis=0))
    
    # 水分归一化（适中偏好型）
    x_moisture = np.zeros_like(x[:, 0])
    for i in range(len(x_moisture)):
        if x[i, 0] < ideal_min:
            x_moisture[i] = 0
        elif ideal_min <= x[i, 0] <= ideal_max:
            x_moisture[i] = (x[i, 0] - ideal_min) / (ideal_max - ideal_min)
        else:
            x_moisture[i] = 0
    
    return np.column_stack((x_moisture, x_conductivity, x_others))

# 正向化处理
normalized_data = normalize(data)

# Step 4: 权重分配（参考农业行业标准）
weights = np.array([0.1, 0.15, 0.25, 0.2, 0.2, 0.1])  # 水分、电导率、氮、磷、钾、肥力

# Step 5: 加权规范化矩阵
weighted_data = normalized_data * weights

# Step 6: 确定正/负理想解
positive_ideal = np.max(weighted_data, axis=0)
negative_ideal = np.min(weighted_data, axis=0)

# Step 7: 计算距离和接近度
dist_positive = np.sqrt(np.sum((weighted_data - positive_ideal) ** 2, axis=1))
dist_negative = np.sqrt(np.sum((weighted_data - negative_ideal) ** 2, axis=1))
closeness = dist_negative / (dist_positive + dist_negative)

# Step 8: 结果整合
df['综合得分'] = closeness
df = df.sort_values(by='综合得分', ascending=False)
df['排名'] = range(1, len(df)+1)

# 输出结果
print(df[['学院', '综合得分', '排名']])

# Step 9: 根据排名建议适合种植的农作物
# 这里可以参考附件2中的农业行业标准或者其他相关资料
# 例如：
# 根据参考资料, 南方地区适合种植的农作物有水稻、玉米、甘蔗、蔬菜等

# 假设根据土壤条件推荐的农作物如下：
recommended_crops = {
    1: '水稻',
    2: '玉米',
    3: '甘蔗',
    4: '蔬菜',
    5: '蔬菜',
    6: '蔬菜'
}

# 将推荐的农作物添加到 DataFrame 中
df['推荐农作物'] = df['排名'].map(recommended_crops)

# 输出最终结果
print(df[['学院', '综合得分', '排名', '推荐农作物']])
