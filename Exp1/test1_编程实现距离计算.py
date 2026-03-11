import math

# 定义5x5邻域
grid = [(i, j) for i in range(5) for j in range(5)]

# 中心像素坐标
center = (2, 2)

# 计算欧式距离
def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

# 计算城市距离
def cityblock_distance(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

# 计算棋盘距离
def chessboard_distance(p1, p2):
    return max(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))

# 遍历每个像素,计算距离
for p in grid:
    print(p, end='')
    print(': 欧式距离=%.2f' % euclidean_distance(p, center), end='')
    print(', 城市距离=%d' % cityblock_distance(p, center), end='')
    print(', 棋盘距离=%d' % chessboard_distance(p, center))