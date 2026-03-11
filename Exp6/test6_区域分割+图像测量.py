import cv2
import numpy as np
import matplotlib.pyplot as plt

# 读取图像
image_path = '../image6_3.jpg'
original_image = cv2.imread(image_path)
gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)

# 应用自适应阈值处理
adaptive_threshold = cv2.adaptiveThreshold(
    gray_image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2
)

# 查找轮廓
contours, _ = cv2.findContours(adaptive_threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 遍历轮廓
for contour in contours:
    # 计算轮廓的周长
    perimeter = cv2.arcLength(contour, True)

    # 计算轮廓的面积
    area = cv2.contourArea(contour)

    # 绘制轮廓
    cv2.drawContours(original_image, [contour], -1, (0, 255, 0), 2)

    # 输出周长和面积
    print(f"周长: {perimeter}, 面积: {area}")
# 将图像和带有轮廓的图像放在一起显示
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
axes[0].set_title('Original Image')

axes[1].imshow(adaptive_threshold, cmap='gray')
axes[1].set_title('Adaptive Threshold')

plt.show()
