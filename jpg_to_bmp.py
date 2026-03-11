from PIL import Image

# 输入和输出文件名
input_image_file = "R.jpg"
output_image_file = "R.bmp"

# 打开输入图片
# Image.open()对图片格式的文件进行读取，并转换为python可以处理的格式
image = Image.open(input_image_file)

# 将图片保存为.bmp格式
# Image.save(图片路径/名称,保存格式)
image.save(output_image_file, "BMP")

print(f"{input_image_file} 已成功转换为 {output_image_file}")
