import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


# 添加均匀噪声
def add_uniform_noise(img, intensity=50):
    noise = np.random.randint(0, intensity, img.shape)
    noisy_img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return noisy_img


# 添加椒盐噪声
def add_salt_pepper_noise(img, prob=0.01):
    noise = np.random.random(img.shape)
    salt = (noise < prob).astype(np.uint8) * 255
    pepper = (noise > 1 - prob).astype(np.uint8) * 255
    noisy_img = img + salt + pepper
    return noisy_img


# 添加高斯噪声
def add_gaussian_noise(img, mean=0, sigma=0.1):
    noise = np.random.normal(mean, sigma, img.shape)
    noisy_img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return noisy_img


# 去噪滤波函数
def denoise(img, method='median'):
    if method == 'mean':
        return cv2.blur(img, (3, 3))
    if method == 'median':
        return cv2.medianBlur(img, 3)
    if method == 'knn':
        return cv2.fastNlMeansDenoising(img)

def show_images(imgs, row, col):
    '''展示所有图像的函数'''
    fig = plt.figure(figsize=(15, 6))
    total = row*col
    for i in range(total):
        img = imgs[i]
        fig.add_subplot(row, col, i)
        plt.imshow(img, cmap='gray')
        plt.axis('off')
    plt.show()

if __name__ == '__main__':

    img = cv2.imread('image6_1.jpg', 0)

    noises = [add_uniform_noise, add_salt_pepper_noise, add_gaussian_noise]
    imgs = [img]
    for noise in noises:
        noisy_img = noise(img)
        imgs.append(noisy_img)
        for method in ['mean', 'median', 'knn']:
            d = denoise(noisy_img, method)
            imgs.append(d)

    show_images(imgs, 3, 7)  # 展示所有图像