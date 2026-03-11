import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# 读取灰度图像
img_gray = Image.open('../R.jpg').convert('L')
img_gray = np.array(img_gray)

# 计算灰度直方图
hist_gray, bins = np.histogram(img_gray.flatten(), 256, [0, 256])

# 绘制灰度直方图
plt.figure()
plt.title('Grayscale Histogram')
plt.xlabel('Bins')
plt.ylabel('Number of Pixels')
plt.plot(hist_gray)
plt.xlim([0, 256])

# 读取彩色图像
img_color = Image.open('../R.jpg')
img_color = np.array(img_color)

# 计算三个颜色分量的直方图
for i, col in enumerate(['b', 'g', 'r']):
    hist, bins = np.histogram(img_color[:, :, i].flatten(), 256, [0, 256])
    plt.plot(hist, color=col)
    plt.xlim([0, 256])

plt.title('Color Histogram')
plt.xlabel('Bins')
plt.ylabel('Number of Pixels')

plt.show()