import cv2
import numpy as np
import matplotlib.pyplot as plt

def subsample(image, scale_factor):
    h, w = image.shape[:2]
    new_h, new_w = int(h / scale_factor), int(w / scale_factor)
    result = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return result

def mean_downsample(image, scale_factor):
    h, w = image.shape[:2]
    new_h, new_w = int(h / scale_factor), int(w / scale_factor)
    small_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    result = cv2.resize(small_image, (w, h), interpolation=cv2.INTER_NEAREST)
    return result

# 读取图像
original_image = cv2.imread('../image5_1.jpg')

# 缩小因子
scale_factor = 2

# 使用等间隔采样缩小法
subsampled_image = subsample(original_image, scale_factor)

# 使用基于局部均值的图像缩小
mean_downsampled_image = mean_downsample(original_image, scale_factor)

# 调整图像高度使它们相等
min_height = min(subsampled_image.shape[0], mean_downsampled_image.shape[0])
subsampled_image = subsampled_image[:min_height, :]
mean_downsampled_image = mean_downsampled_image[:min_height, :]

# 显示结果在一行中
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.text(0.5, -0.1, f'Size: {original_image.shape[1]} x {original_image.shape[0]}', ha='center', va='center', transform=plt.gca().transAxes)
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(subsampled_image, cv2.COLOR_BGR2RGB))
plt.title('Subsampled Image')
plt.text(0.5, -0.1, f'Size: {subsampled_image.shape[1]} x {subsampled_image.shape[0]}', ha='center', va='center', transform=plt.gca().transAxes)
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(mean_downsampled_image, cv2.COLOR_BGR2RGB))
plt.title('Mean Downsampled Image')
plt.text(0.5, -0.1, f'Size: {mean_downsampled_image.shape[1]} x {mean_downsampled_image.shape[0]}', ha='center', va='center', transform=plt.gca().transAxes)
plt.axis('off')

plt.show()
