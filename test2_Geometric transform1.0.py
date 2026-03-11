import numpy as np
import cv2

# 先读取图片，再对图片进行重塑，读取图片的像素点个数，和位置信息
# 重构一个pixel_num*2的矩阵，每行为对应像素的位置x,y
img = cv2.imread('R.jpg')
img_pixels = img.reshape(-1, 2) # 出错位置，生成不是位置信息，是像素值
# image_array = np.array(img)
# print(image_array)
print(img_pixels)
# 平移
# 1、平移距离
tx, ty = 100, 50

# 2、平移变换矩阵
M = np.float32([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
])

# 3、矩阵乘法运算，对每个像素的位置信息进行计算
# 扩展为齐次坐标
img_pixels_h = np.hstack([img_pixels, np.ones((img_pixels.shape[0], 1))])

# 矩阵乘法运算,@表示两个矩阵的乘法运算，.T是转置
translated_pixels_h = img_pixels_h @ M

# 去掉第3维
translated_pixels = translated_pixels_h[:, :2]

# 4、将像素位置信息还原回图片
translated_img = translated_pixels.reshape(img.shape)

cv2.imshow('translated', translated_img[:,:,::-1])
cv2.waitKey(0)
