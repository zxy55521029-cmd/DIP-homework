import cv2
import numpy as np
import matplotlib.pyplot as plt

def nearest_neighbor_interpolation(image, scale_factor):
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    result = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return result

def bilinear_interpolation(image, scale_factor):
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    result = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return result

# 读取图像
original_image = cv2.imread('../image5_1.jpg')

# 放大因子
scale_factor = 2

# 使用最邻近点插值放大算法
nearest_neighbor_image = nearest_neighbor_interpolation(original_image, scale_factor)

# 使用基于双线性插值的图像放大方法
bilinear_image = bilinear_interpolation(original_image, scale_factor)

# 显示结果在一行中
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.text(0.5, -0.1, f'Size: {original_image.shape[1]} x {original_image.shape[0]}', ha='center', va='center', transform=plt.gca().transAxes)
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(nearest_neighbor_image, cv2.COLOR_BGR2RGB))
plt.title('Nearest Neighbor Interpolation')
plt.text(0.5, -0.1, f'Size: {nearest_neighbor_image.shape[1]} x {nearest_neighbor_image.shape[0]}', ha='center', va='center', transform=plt.gca().transAxes)
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(bilinear_image, cv2.COLOR_BGR2RGB))
plt.title('Bilinear Interpolation')
plt.text(0.5, -0.1, f'Size: {bilinear_image.shape[1]} x {bilinear_image.shape[0]}', ha='center', va='center', transform=plt.gca().transAxes)
plt.axis('off')

plt.show()
