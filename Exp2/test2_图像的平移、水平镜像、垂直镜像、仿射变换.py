import cv2
import numpy as np

# 读取图像,转换为灰度图
img = cv2.imread('../R.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 保存原始图像
cv2.imwrite('../original.jpg', gray)

# 平移变换
M = np.float32([[1, 0, 100], [0, 1, 50]])
shifted = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]))
cv2.imwrite('../shifted.jpg', shifted)

# 水平镜像
flipped_horizontally = np.fliplr(gray)
cv2.imwrite('../flipped_horizontally.jpg', flipped_horizontally)

# 垂直镜像
flipped_vertically = np.flipud(gray)
cv2.imwrite('../flipped_vertically.jpg', flipped_vertically)

# 仿射变换
pts1 = np.float32([[0,0], [300,0], [0,300]])
pts2 = np.float32([[0,0], [200,0], [100,250]])
M = cv2.getAffineTransform(pts1, pts2)
affine = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]))
cv2.imwrite('../affine.jpg', affine)