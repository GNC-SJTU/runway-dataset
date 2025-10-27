# 在data文件夹中创建并生成对应的时间戳和图像名称的csv文件
import os
import pandas as pd

# 获取data文件夹中的所有图片名称
path = "G:/ASL-Datasets/618_real_20240410-7/mav0/cam0"
images_path = os.path.join(path, "data")
csv_path = os.path.join(path, "data.csv")
files = os.listdir(images_path)
files.sort(key=lambda x: int(x.split('.')[0]))

# 生成时间戳和图像名称的csv文件
timestamps = [f.split('.')[0] for f in files]
df = pd.DataFrame({"#timestamp": timestamps, "filename": files})
df.to_csv(csv_path, index=False)

# 打印完成信息
print("Done!")