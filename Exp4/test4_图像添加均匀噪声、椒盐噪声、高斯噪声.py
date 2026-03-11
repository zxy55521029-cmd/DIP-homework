from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1. 读取灰度图像
original_image = cv2.imread('../image6_1.jpg', 0)

plt.subplot(4, 4, 1)
plt.imshow(original_image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

# 2. 添加均匀噪声
def add_uniform_noise(image, intensity=50):
    np_image = np.array(image)
    noise = np.random.randint(0, intensity, np_image.shape, dtype=np.uint8)
    noisy_image = np.clip(np_image + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_image)

uniform_noise_image = add_uniform_noise(original_image)

plt.subplot(4, 4, 2)
plt.imshow(uniform_noise_image, cmap='gray')
plt.title('Uniform Noise')
plt.axis('off')

# 3. 添加椒盐噪声
def add_salt_and_pepper_noise(image, density=0.01):
    np_image = np.array(image)
    salt_and_pepper = np.random.random(np_image.shape) < density
    np_image[salt_and_pepper] = 0
    pepper = np.random.random(np_image.shape) < density
    np_image[pepper] = 255
    return Image.fromarray(np_image)

salt_pepper_noise_image = add_salt_and_pepper_noise(original_image)

plt.subplot(4, 4, 3)
plt.imshow(salt_pepper_noise_image, cmap='gray')
plt.title('Salt and Pepper Noise')
plt.axis('off')

# 4. 添加高斯噪声
def add_gaussian_noise(image, mean=0, std=25):
    np_image = np.array(image)
    noise = np.random.normal(mean, std, np_image.shape).astype(np.uint8)
    noisy_image = np.clip(np_image + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_image)

gaussian_noise_image = add_gaussian_noise(original_image)

plt.subplot(4, 4, 4)
plt.imshow(gaussian_noise_image, cmap='gray')
plt.title('Gaussian Noise')
plt.axis('off')

uniform_noise_np = np.array(uniform_noise_image)
salt_pepper_noise_np = np.array(salt_pepper_noise_image)
gaussian_noise_np = np.array(gaussian_noise_image)

# 6. 均值滤波
mean_filtered_uniform = cv2.blur(uniform_noise_np, (5, 5))
mean_filtered_salt_pepper = cv2.blur(salt_pepper_noise_np, (5, 5))
mean_filtered_gaussian = cv2.blur(gaussian_noise_np, (5, 5))


plt.subplot(4, 4, 6)
plt.imshow(mean_filtered_uniform, cmap='gray')
plt.title('Mean Filtered Uniform Noise')
plt.axis('off')

plt.subplot(4, 4, 7)
plt.imshow(mean_filtered_salt_pepper, cmap='gray')
plt.title('Mean Filtered Salt and Pepper Noise')
plt.axis('off')

plt.subplot(4, 4, 8)
plt.imshow(mean_filtered_gaussian, cmap='gray')
plt.title('Mean Filtered Gaussian Noise')
plt.axis('off')

# 7. 中值滤波
median_filtered_uniform = cv2.medianBlur(np.array(uniform_noise_image), 5)
median_filtered_salt_pepper = cv2.medianBlur(np.array(salt_pepper_noise_image), 5)
median_filtered_gaussian = cv2.medianBlur(np.array(gaussian_noise_image), 5)

plt.subplot(4, 4, 10)
plt.imshow(median_filtered_uniform, cmap='gray')
plt.title('Median Filtered Uniform Noise')
plt.axis('off')

plt.subplot(4, 4, 11)
plt.imshow(median_filtered_salt_pepper, cmap='gray')
plt.title('Median Filtered Salt and Pepper Noise')
plt.axis('off')

plt.subplot(4, 4, 12)
plt.imshow(median_filtered_gaussian, cmap='gray')
plt.title('Median Filtered Gaussian Noise')
plt.axis('off')

# 8. K近邻平滑滤波
knn_filtered_uniform = cv2.fastNlMeansDenoising(np.array(uniform_noise_image), None, h=10, templateWindowSize=7, searchWindowSize=21)
knn_filtered_salt_pepper = cv2.fastNlMeansDenoising(np.array(salt_pepper_noise_image), None, h=10, templateWindowSize=7, searchWindowSize=21)
knn_filtered_gaussian = cv2.fastNlMeansDenoising(np.array(gaussian_noise_image), None, h=10, templateWindowSize=7, searchWindowSize=21)

plt.subplot(4, 4, 14)
plt.imshow(knn_filtered_uniform, cmap='gray')
plt.title('KNN Filtered Uniform Noise')
plt.axis('off')

plt.subplot(4, 4, 15)
plt.imshow(knn_filtered_salt_pepper, cmap='gray')
plt.title('KNN Filtered Salt and Pepper Noise')
plt.axis('off')

plt.subplot(4, 4, 16)
plt.imshow(knn_filtered_gaussian, cmap='gray')
plt.title('KNN Filtered Gaussian Noise')
plt.axis('off')

# 9. 展示所有结果
plt.show()