"""
eva_im_results.py

This script processes position estimation data from camera, KF and IM, along with ground truth data,
and generates various plots to analyze the position estimation errors over time.

Usage:
    python eva_im_results.py <kf_file> <cam_file> <im_file> <gt_file> or python eva_im_results.py
Arguments:
    <kf_file> : Path to the input file containing KF-based position estimation data.
    <cam_file> : Path to the input file containing camera-based position estimation data.
    <im_file> : Path to the input file containing IM-based position estimation data.
    <gt_file>  : Path to the input file containing ground truth data.
    Or you can run the script without arguments.
    No arguments: The script will use the file paths specified in the configuration file.
    <VILand-IM-root-dir>/config/config.yaml
Input File Format:
    The <kf_file> is the output of the "main.exe" program -> res_kf.txt
    The <cam_file> is the output of the "main.exe" program -> res_cam.txt
    The <im_file> is the output of the "main.exe" program -> res_im.txt
    The <gt_file> is the ground truth data file (data_runway.csv).
    The input files should contain lines of data with the following format:
    For kf_file:
        timestamp x y z roll pitch yaw
    For cam_file:
        timestamp x y z std_x std_y std_z (vel_x vel_y vel_z use_threshold)
    For im_file:
        timestamp fault_detect HPL VPL HFOM VFOM PL[3] test_statistic[3] threshold[3] PL0[3] PL1[3] PL2[3]
    For gt_file:
        timestamp x y z (q_w q_x q_y q_z)
Output:
    The script generates the following plots:
    1. Fault existence situation, Protection Levels, and Accuracy Levels over Time
    2. Longitudinal, Lateral, and Vertical PL over Time
    3. Longitudinal, Lateral, and Vertical PL and PE over Time
    4. Standford plot for Vertical and Horizontal Performance
Example:
    python eva_im_results.py
"""
import matplotlib.pyplot as plt
import numpy as np
import cv2
import sys
import os
import math


# Input and parameters setting: 
if len(sys.argv) == 1:
    import cv2
    config_path = '../config/config.yaml'
    config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
    data_folder_path = config.getNode('data_folder_path').string()
    result_folder_path = config.getNode('result_folder_path').string()
    kf_file = result_folder_path + '/res_kf.txt'
    cam_file = result_folder_path + '/res_cam.txt'
    im_file = result_folder_path + '/res_im.txt'
    gt_file = data_folder_path + '/mav0/state_groundtruth_estimate0/data_runway.csv'
else:
    if len(sys.argv) != 5:
        print("Usage: python eva_.py <kf_file> <cam_file> <im_file> <gt_file>")
        sys.exit(1)
    kf_file = sys.argv[1]
    cam_file = sys.argv[2]
    im_file = sys.argv[3]
    gt_file = sys.argv[4]

TIME_LINE_INVIALID = 32.5

args_str = " ".join(sys.argv)
print(f"Command line: python {args_str}")

print("=====================================")
print("Input and parameters setting: ")
print(f"KF file:  {kf_file}")
print(f"Cam file: {cam_file}")
print(f"IM file:  {im_file}")
print(f"GT file:  {gt_file}")
print("=====================================")


VAL = 5.3
HAL = 15.5
HFOM_threshold = 6.2
VFOM_threshold = 2

# Initialize the variables
with open(kf_file, 'r') as file:
    line = file.readline()
    line = file.readline()
    parts = line.split( )
    initial_time = float(parts[0])
print("initial_time: ", initial_time)

sys.path.append('.') 
from eva_cam import parse_cam_gt_data
from eva_ins import parse_ins_gt_data
from eva_kf import parse_kf_gt_data, calculate_errors
from eva_im import parse_im_data

data_gt = parse_kf_gt_data(gt_file, initial_time, is_gt=True)
data_cam = parse_cam_gt_data(cam_file, initial_time)
data_kf = parse_kf_gt_data(kf_file, initial_time)
data_im = parse_im_data(im_file, initial_time, VAL, HAL, HFOM_threshold, VFOM_threshold)
error_cam = calculate_errors(data_cam, data_gt)
error_kf = calculate_errors(data_kf, data_gt)



filtered_indices = [i for i, t in enumerate(data_cam['timestamp']) if t <= TIME_LINE_INVIALID]
filtered_timestamps = [data_cam['timestamp'][i] for i in filtered_indices]
res_cam_x = [data_cam['x'][i] for i in filtered_indices]
error_cam_x = [error_cam['x'][i] for i in filtered_indices]
std_cam_x = [data_cam['std_x'][i] for i in filtered_indices]

marker_size = 1
plt.figure()
plt.scatter(data_im['timestamp'], data_im['VPLs'], color="green", label='VPL', s=marker_size)
plt.scatter(data_im['timestamp'], data_im['HPLs'], color="red", label='HPL', s=marker_size)
plt.plot(data_im['timestamp'], [VAL]*len(data_im['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_im['timestamp'], [HAL]*len(data_im['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')
plt.show()

## also in eva_im.py
plt.figure(figsize=(12, 15))
plt.subplots_adjust(hspace=0.5)
marker_size = 1

plt.subplot(3, 1, 1)
plt.scatter(data_im['timestamp'], data_im['fault'], color="red", label='Fault Detected', s=marker_size)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Fault Existence')
plt.yticks([0, 1], ['0', 'alert'])
plt.ylim(-0.1, 1.5)
plt.legend()
plt.title('Fault existence situation')

plt.subplot(3, 1, 2)
plt.scatter(data_im['timestamp'], data_im['VPLs'], color="green", label='VPL', s=marker_size)
plt.scatter(data_im['timestamp'], data_im['HPLs'], color="red", label='HPL', s=marker_size)
plt.plot(data_im['timestamp'], [VAL]*len(data_im['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_im['timestamp'], [HAL]*len(data_im['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')

plt.subplot(3, 1, 3)
plt.scatter(data_im['timestamp'], data_im['VFOMs'], color="green", label='VFOM', s=marker_size)
plt.scatter(data_im['timestamp'], data_im['HFOMs'], color="red", label='HFOM', s=marker_size)
plt.plot(data_im['timestamp'], [HFOM_threshold]*len(data_im['timestamp']), color="red", label='HFOM Threshold', linestyle='--', linewidth=0.5)
plt.plot(data_im['timestamp'], [VFOM_threshold]*len(data_im['timestamp']), color="green", label='VFOM Threshold', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Accuracy(m)')
plt.ylim(0, 10)
plt.legend()
plt.title('Accuracy Levels')
plt.show()


## also in eva_im.py
plt.figure()
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,0], color="red", label='Longitudinal PL', s=marker_size)
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,1], color="#FF7C80", label='Lateral yPL', s=marker_size)
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,2], color="green", label='Vertical PL', s=marker_size)
plt.plot(data_im['timestamp'], [VAL]*len(data_im['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_im['timestamp'], [HAL/np.sqrt(2)]*len(data_im['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')
plt.show()





plt.subplots(1, 3, figsize=(12, 4))
dx = 100
dy = 10
dz = 20
plt.subplot(1, 3, 1)
plt.scatter(data_im['timestamp'], np.array(np.abs(data_im['PLs']))[:,0], label='PL - x', s=1)
plt.scatter(filtered_timestamps, np.abs(error_cam_x), label='CAM Error - x', s=1)
plt.scatter(error_kf['timestamp'], np.abs(error_kf['x']), label='KF Error - x', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Longitudinal Error(m)')
plt.ylim(-0.2, dx)
plt.legend()
plt.title('Longitudinal Error over Time')
plt.subplot(1, 3, 2)
plt.scatter(data_im['timestamp'], np.array(np.abs(data_im['PLs']))[:,1], label='PL - y', s=1)
plt.scatter(error_cam['timestamp'], np.abs(error_cam['y']), label='CAM Error - y', s=1)
plt.scatter(error_kf['timestamp'], np.abs(error_kf['y']), label='KF Error - y', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Lateral Error(m)')
plt.ylim(-0.2, dy)
plt.legend()
plt.title('Lateral Error over Time')
plt.subplot(1, 3, 3)
plt.scatter(data_im['timestamp'], np.array(np.abs(data_im['PLs']))[:,2], label='PL - z', s=1)
plt.scatter(error_cam['timestamp'], np.abs(error_cam['z']), label='CAM Error - z', s=1)
plt.scatter(error_kf['timestamp'], np.abs(error_kf['z']), label='KF Error - z', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Vertical Error(m)')
plt.ylim(-0.2, dz)
plt.legend()
plt.title('Vertical Error over Time')
plt.show()



VPLs = data_im['VPLs']
HPLs = data_im['HPLs']
error_pe = error_kf
HPEs = []
VPEs = []
im_timestamp = data_im['timestamp']
def find_nearest_index(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx
for idx_time in im_timestamp:
    idx = find_nearest_index(error_pe['timestamp'], idx_time)
    VPEs.append(np.abs(error_pe['z'][idx]))
    HPEs.append(np.sqrt(error_pe['x'][idx]**2 + error_pe['y'][idx]**2))


import importlib
import standford_plot
importlib.reload(standford_plot)
from standford_plot import standford_plot
PE = np.array(VPEs)
PL = np.array(VPLs)
AL = VAL
standford_plot(PE,PL,AL,int(1.6*AL),int(1.6*AL),f'Vertical Performance: {im_timestamp[-1]-im_timestamp[0]:.1f}s at {len(im_timestamp)} epochs'),
PE = np.array(HPEs)
PL = np.array(HPLs)
AL = HAL
standford_plot(PE,PL,AL,int(1.6*AL),int(1.6*AL),f'Hortizontal Performance: {im_timestamp[-1]-im_timestamp[0]:.1f}s at {len(im_timestamp)} epochs'),
