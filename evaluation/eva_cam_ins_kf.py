"""
eva_cam_ins_kf.py

This script processes position estimation data from camera, INS, and KF, along with ground truth data,
and generates various plots to analyze the position estimation errors over time.

Usage:
    python eva_cam_ins_kf.py
Arguments:
    No arguments: The script will use the file paths specified in the configuration file.
    <VILand-IM-root-dir>/config/config.yaml
Input File Format:
    The <cam_file> is the output of the "main.exe" program -> res_cam.txt
    The <ins_file> is the output of the "main_ins.exe" program -> res_ins.txt
    The <kf_file> is the output of the "main.exe" program -> res_kf.txt
    The <gt_file> is the ground truth data file (data_runway.csv).
    The input files should contain lines of data with the following format:
    For cam_file:
        timestamp x y z std_x std_y std_z (vel_x vel_y vel_z use_threshold)
    For ins_file:
        timestamp x y z (vel_x vel_y vel_z roll pitch yaw)
    For kf_file:
        timestamp x y z roll pitch yaw
    For gt_file:
        timestamp x y z (q_w q_x q_y q_z)
Output:
    The script generates the following plots:
    1. Position (x, y, z) over Time for Ground Truth, CAM, INS, and KF
    2. Position Estimation Errors (x, y, z) over Time for CAM, INS, and KF
    3. Orientation (roll, pitch, yaw) over Time for Ground Truth and KF
Example:
    python eva_cam_ins_kf.py
"""
import matplotlib.pyplot as plt
import numpy as np
import cv2
import sys

TIME_LINE_INVIALID = 32.5

config_path = '../config/config.yaml'
config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
data_folder_path = config.getNode('data_folder_path').string()
result_folder_path = config.getNode('result_folder_path').string()

data_path = data_folder_path + '/mav0/state_groundtruth_estimate0/data_runway.csv'
res_kf_path = result_folder_path + '/res_kf.txt'
res_cam_path = result_folder_path + '/res_cam.txt'
res_ins_path = result_folder_path + '/res_ins.txt'


print('data_path:', data_path)
print('res_kf_path:', res_kf_path)
print('res_cam_path:', res_cam_path)
print('res_ins_path:', res_ins_path)



with open(res_kf_path, 'r') as file:
    line = file.readline()
    line = file.readline()
    parts = line.split( )
    initial_time = float(parts[0])


sys.path.append('.') 
from eva_cam import parse_cam_gt_data
from eva_ins import parse_ins_gt_data
from eva_kf import parse_kf_gt_data, calculate_errors

data_gt = parse_kf_gt_data(data_path, initial_time, is_gt=True)
data_cam = parse_cam_gt_data(res_cam_path, initial_time)
data_ins = parse_ins_gt_data(res_ins_path, initial_time)
data_kf = parse_kf_gt_data(res_kf_path, initial_time)
error_cam = calculate_errors(data_cam, data_gt)
error_ins = calculate_errors(data_ins, data_gt)
error_kf = calculate_errors(data_kf, data_gt)



filtered_indices = [i for i, t in enumerate(data_cam['timestamp']) if t <= TIME_LINE_INVIALID]
filtered_timestamps = [data_cam['timestamp'][i] for i in filtered_indices]
res_cam_x = [data_cam['x'][i] for i in filtered_indices]
error_cam_x = [error_cam['x'][i] for i in filtered_indices]



plt.subplots(1, 3, figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.scatter(data_gt['timestamp'], data_gt['x'], label='Ground Truth - x', s=3)
plt.scatter(data_kf['timestamp'], data_kf['x'], label='CAM+IMU - x', s=1)
plt.scatter(filtered_timestamps, res_cam_x, label='CAM - x', s=1)
plt.scatter(data_ins['timestamp'], data_ins['x'], label='INS - x', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Longitudinal Position(m)')
plt.ylim(-3000, 500)
plt.legend()
plt.title('Longitudinal Position over Time')

plt.subplot(1, 3, 2)
plt.scatter(data_gt['timestamp'], data_gt['y'], label='Ground Truth - y', s=3)
plt.scatter(data_kf['timestamp'], data_kf['y'], label='CAM+IMU - y', s=1)
plt.scatter(data_cam['timestamp'], data_cam['y'], label='CAM - y', s=1)
plt.scatter(data_ins['timestamp'], data_ins['y'], label='INS - y', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Lateral Position(m)')
plt.ylim(-10, 10)
plt.legend()
plt.title('Lateral Position over Time')

plt.subplot(1, 3, 3)
plt.scatter(data_gt['timestamp'], data_gt['z'], label='Ground Truth - z', s=3)
plt.scatter(data_kf['timestamp'], data_kf['z'], label='CAM+IMU - z', s=1)
plt.scatter(data_cam['timestamp'], data_cam['z'], label='CAM - z', s=1)
plt.scatter(data_ins['timestamp'], data_ins['z'], label='INS - z', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Vertical Position(m)')
plt.ylim(-200, 10)
plt.legend()
plt.title('Vertical Position over Time')
plt.show()


plt.subplots(1, 3, figsize=(12, 4))
dx = 20
dy = 10
dz = 5


plt.subplot(1, 3, 1)
plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Groud Truth - x', s=1)
plt.scatter(filtered_timestamps, error_cam_x, label='CAM Error - x', s=1)
plt.scatter(error_kf['timestamp'], error_kf['x'], label='CAM+IMU Error - x', s=1)
plt.scatter(error_ins['timestamp'], error_ins['x'], label='INS Error - x', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Longitudinal Error(m)')
plt.ylim(-dx, dx)
plt.legend()
plt.title('Longitudinal Error over Time')

plt.subplot(1, 3, 2)
plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Groud Truth - y', s=1)
plt.scatter(error_cam['timestamp'], error_cam['y'], label='CAM Error - y', s=1)
plt.scatter(error_kf['timestamp'], error_kf['y'], label='CAM+IMU Error - y', s=1)
plt.scatter(error_ins['timestamp'], error_ins['y'], label='INS Error - y', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Lateral Error(m)')
plt.ylim(-dy, dy)
plt.legend()
plt.title('Lateral Error over Time')

plt.subplot(1, 3, 3)
plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Groud Truth - z', s=1)
plt.scatter(error_cam['timestamp'], error_cam['z'], label='CAM Error - z', s=1)
plt.scatter(error_kf['timestamp'], error_kf['z'], label='CAM+IMU Error - z', s=1)
plt.scatter(error_ins['timestamp'], error_ins['z'], label='INS Error - z', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Vertical Error(m)')
plt.ylim(-dz, dz)
plt.legend()
plt.title('Vertical Error over Time')
plt.show()



plt.subplots(1, 3, figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.plot(data_gt['timestamp'], data_gt['roll'], label='Ground Truth - roll')
plt.plot(data_kf['timestamp'], data_kf['roll'], label='CAM+IMU - roll')
plt.xlabel('Timestamp(s)')
plt.ylabel('Roll(degree)')
plt.legend()
plt.title('Roll over Time')
plt.subplot(1, 3, 2)
plt.plot(data_gt['timestamp'], data_gt['pitch'], label='Ground Truth - pitch')
plt.plot(data_kf['timestamp'], data_kf['pitch'], label='CAM+IMU - pitch')
plt.xlabel('Timestamp(s)')
plt.ylabel('Pitch(degree)')
plt.legend()
plt.title('Pitch over Time')
plt.subplot(1, 3, 3)
plt.plot(data_gt['timestamp'], data_gt['yaw'], label='Ground Truth - yaw')
plt.plot(data_kf['timestamp'], data_kf['yaw'], label='CAM+IMU - yaw')
plt.xlabel('Timestamp(s)')
plt.ylabel('Yaw(degree)')
plt.legend()
plt.title('Yaw over Time')
plt.show()