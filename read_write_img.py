import torch
import torchvision.transforms as transforms
from PIL import Image
import os

# 指定图片路径和目标文件夹路径
image_path = '/home/user/workspace/data/distri_shift/CelebA/data/'
output_folder = '/home/user/workspace/data/tmp_img/'

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

# 读取图片
i = 0
for imgp in zip(self.filename_array, self.y_array, self.group_array):
    if i < 3214//2:
        # h = self.y_array[i]==1
        h = 1
    else:
        # h = self.y_array[i]==0
        h=0
    if h:
        image = Image.open(image_path +imgp[0])
        output_path = os.path.join(output_folder, '%sy_%s_g_%s_%s'%(i,imgp[1],imgp[2],imgp[0].split('/')[-1]))
        image.save(output_path)
    i=i+1

print(f"Image saved to {output_path}")