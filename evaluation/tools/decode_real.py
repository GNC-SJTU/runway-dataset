
import pyrealsense2 as rs
import numpy as np
import cv2

# 打开bag文件并获取RGB图像流
pipeline = rs.pipeline()
config = rs.config()
config.enable_device_from_file("G:/20241010_172908.bag", repeat_playback=False)
output_path = "G:/ASL-Datasets/618_real_20240410-7/mav0/cam0/data"
config.enable_stream(rs.stream.color, 1920, 1080, rs.format.rgb8, 30)
profile = pipeline.start(config)

# 逐帧读取RGB图像并保存为图片
i = 0
while True:
    # 等待下一帧
    frames = pipeline.wait_for_frames(90000)
    print(f"Frame {i} received")
    if not frames:
        break
    
    # 提取RGB图像
    color_frame = frames.get_color_frame()
    if not color_frame:
        continue
    
    # 将RGB图像保存为图片
    img = np.asanyarray(color_frame.get_data())
    cv2.imwrite(f"{output_path}/{i}.png", img)
    i += 1

# 关闭管道
pipeline.stop()
