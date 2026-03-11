import cv2
import numpy as np
import matplotlib.pyplot as plt

# 读取图像
input_image = cv2.imread('../R.jpg', cv2.IMREAD_GRAYSCALE)

# 直方图均衡化
equalized_image = cv2.equalizeHist(input_image)

# 线性变换
alpha = 1.5  # 线性变换的参数
beta = 50   # 线性变换的参数
linear_transformed_image = cv2.convertScaleAbs(input_image, alpha=alpha, beta=beta)

# 非线性变换（对数变换）
nonlinear_transformed_image = np.log1p(input_image)
nonlinear_transformed_image = (255 * nonlinear_transformed_image / np.max(nonlinear_transformed_image)).astype(np.uint8)

# 设置matplotlib图像的大小
plt.figure(figsize=(12, 6))

# 显示原始图像
plt.subplot(1, 4, 1)
plt.imshow(input_image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

# 显示直方图均衡化的图像
plt.subplot(1, 4, 2)
plt.imshow(equalized_image, cmap='gray')
plt.title('Equalized Image')
plt.axis('off')

# 显示线性变换的图像
plt.subplot(1, 4, 3)
plt.imshow(linear_transformed_image, cmap='gray')
plt.title('Linear Transformed Image')
plt.axis('off')

# 显示非线性变换的图像
plt.subplot(1, 4, 4)
plt.imshow(nonlinear_transformed_image, cmap='gray')
plt.title('Nonlinear Transformed Image')
plt.axis('off')

# 显示图像
plt.show()
