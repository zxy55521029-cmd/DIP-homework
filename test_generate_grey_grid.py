from PIL import Image, ImageDraw

# 创建一个200x200像素的新图像
image = Image.new('RGB', (100, 100))

# 获取图像的绘图上下文
draw = ImageDraw.Draw(image)

# 确定每个格子的大小
cell_width = 100 // 3
cell_height = 100 // 3

# 不同的灰度级别
gray_levels = [50, 100, 150, 200, 100, 120, 170, 90, 220]

# 绘制九宫格
for i in range(3):
    for j in range(3):
        # 计算每个格子的坐标
        left = i * cell_width
        top = j * cell_height
        right = left + cell_width
        bottom = top + cell_height
        # 使用绘图上下文填充每个格子为不同的灰度级别
        gray_level = gray_levels[i * 3 + j]
        draw.rectangle([left, top, right, bottom], fill=(gray_level, gray_level, gray_level))

# 保存图像为.jpg格式
image.save('gray_grid.jpg')

# 显示图像（可选）
image.show()
