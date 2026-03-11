import cv2
import matplotlib.pyplot as plt
import numpy as np

# 读取灰度图像
img = cv2.imread('../image5_1.jpg', 0)

# 计算灰度直方图
hist = cv2.calcHist([img], [0], None, [256], [0, 256])

# Otsu 二值化
ret, thresh_img = cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)

# 展示结果
fig = plt.figure()
ax1 = fig.add_subplot(1,3,1)
ax1.imshow(img, cmap='gray')
ax1.set_title('Original')
ax2 = fig.add_subplot(1,3,2)
ax2.plot(hist)
ax2.set_title('hist')
ax3 = fig.add_subplot(1,3,3)
ax3.imshow(thresh_img, cmap='gray')
ax3.set_title('Otsu Threshold')
plt.show()