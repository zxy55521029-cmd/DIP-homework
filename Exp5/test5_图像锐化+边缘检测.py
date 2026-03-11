import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Sobel锐化
def sobel_sharpen(img):
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=5)
    sobel = sobelx + sobely

    weight = 1.5
    sharpened = img + weight * sobel
    sharpened = np.clip(sharpened, 0, 255)
    sharpened = sharpened.astype(np.uint8)

    return sharpened

# Canny锐化
def canny_sharpen(img):
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)

    sharpened = np.float32(img)
    sharpened += 0.5 * edges

    sharpened = np.clip(sharpened, 0, 255)
    sharpened = sharpened.astype(np.uint8)

    return sharpened

# LoG锐化
def log_sharpen(img):
    gauss = cv2.GaussianBlur(img, (3, 3), 0)
    log = cv2.Laplacian(gauss, cv2.CV_64F)
    sharpened = img - 1 * log

    sharpened = np.clip(sharpened, 0, 255)
    sharpened = sharpened.astype(np.uint8)

    return sharpened

# 遍历图像路径进行处理
images = ['image5_1.jpg', 'image5_2.jpg', 'image5_3.jpg', 'image5_4.jpg', 'image5_5.jpg']

# 把生成的图片集中在类似于表格的形式中展示出来
fig = plt.figure(figsize=(12, 15))
gs = GridSpec(5, 4, width_ratios=[1, 1, 1, 1], height_ratios=[1, 1, 1, 1, 1])

for i, img_path in enumerate(images, start=1):  # Start enumeration from 1
    img = cv2.imread(img_path, 0)

    # 放置原图
    ax = fig.add_subplot(gs[i-1, 0])  # Adjust the row index
    ax.imshow(img, cmap='gray')
    ax.axis('off')
    ax.set_title(f'image5_{i}')

    # 锐化
    # sobel_sharped = sobel_sharpen(img)
    # ax = fig.add_subplot(gs[i-1, 1])  # Adjust the row index
    # ax.imshow(sobel_sharped, cmap='gray')
    # ax.axis('off')
    # ax.set_title('Sobel')
    #
    # canny_sharped = canny_sharpen(img)
    # ax = fig.add_subplot(gs[i-1, 2])  # Adjust the row index
    # ax.imshow(canny_sharped, cmap='gray')
    # ax.axis('off')
    # ax.set_title('Canny')
    #
    # log_sharped = log_sharpen(img)
    # ax = fig.add_subplot(gs[i-1, 3])  # Adjust the row index
    # ax.imshow(log_sharped, cmap='gray')
    # ax.axis('off')
    # ax.set_title('LoG')


    # 边缘检测
    sobel_edges = cv2.Canny(sobel_sharpen(img), 100, 200)
    ax = fig.add_subplot(gs[i - 1, 1])  # Adjust the row index
    ax.imshow(sobel_edges, cmap='gray')
    ax.axis('off')
    ax.set_title('Sobel')
    cv2.imwrite(img_path + '_sobel_edges.jpg', sobel_edges)

    canny_edges = cv2.Canny(canny_sharpen(img), 100, 200)
    ax = fig.add_subplot(gs[i - 1, 2])  # Adjust the row index
    ax.imshow(canny_edges, cmap='gray')
    ax.axis('off')
    ax.set_title('Canny')
    cv2.imwrite(img_path + '_canny_edges.jpg', canny_edges)

    log_edges = cv2.Canny(log_sharpen(img), 100, 200)
    ax = fig.add_subplot(gs[i - 1, 3])  # Adjust the row index
    ax.imshow(log_edges, cmap='gray')
    ax.axis('off')
    ax.set_title('LoG')
    cv2.imwrite(img_path + '_log_edges.jpg', log_edges)

plt.tight_layout()
plt.show()