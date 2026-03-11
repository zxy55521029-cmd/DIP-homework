from PIL import Image

# 读取图片
img = Image.open('R.bmp')

width, height = img.size
data_type = img.mode

print(f'Resolution: {width} x {height}')
print(f'Data type: {data_type}')