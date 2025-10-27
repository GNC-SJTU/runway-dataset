"""
eva_pl_pe.py

Evaluation Code for Position Estimation and Integrity Monitoring —————— Part 1

This script processes position estimation data from KF and IM, along with ground truth data,
and generates various plots to analyze the position estimation errors over time.

Usage:
    python eva_pl_pe.py <kf_file> <cam_file> <im_file> <gt_file> or python eva_pl_pe.py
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
    The <im_file> is the output of the "main.exe" program -> res_im.txt
    The <gt_file> is the ground truth data file (data_runway.csv).
    The input files should contain lines of data with the following format:
    For kf_file:
        timestamp x y z roll pitch yaw
    For im_file:
        timestamp fault_detect HPL VPL HFOM VFOM PL[3] test_statistic[3] threshold[3] PL0[3] PL1[3] PL2[3]
    For gt_file:
        timestamp x y z (q_w q_x q_y q_z)
Output:
    The script generates the following plots:
    1. Vertical Distance over Reference Distance to Runway
    2. KF Position Error over distance to runway
    3. Protection Levels of HPL and VPL
    4. Protection Levels of each axis
    5. Fault existence situation, Protection Levels, and Accuracy Levels over Time

Example:
    python evaluation-part1.py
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
    im_file = result_folder_path + '/res_im.txt'
    gt_file = data_folder_path + '/mav0/state_groundtruth_estimate0/data_runway.csv'
else:
    if len(sys.argv) != 5:
        print("Usage: python eva_.py <kf_file> <im_file> <gt_file>")
        sys.exit(1)
    kf_file = sys.argv[1]
    im_file = sys.argv[3]
    gt_file = sys.argv[4]

TIME_LINE_INVIALID = 32.5

args_str = " ".join(sys.argv)
print(f"Command line: python {args_str}")

print("=====================================")
print("Input and parameters setting: ")
print(f"KF file:  {kf_file}")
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
from eva_ins import parse_ins_gt_data
from eva_kf import parse_kf_gt_data, calculate_errors
from eva_im import parse_im_data

data_gt = parse_kf_gt_data(gt_file, initial_time, is_gt=True)
data_kf = parse_kf_gt_data(kf_file, initial_time)
data_im = parse_im_data(im_file, initial_time, VAL, HAL, HFOM_threshold, VFOM_threshold)
error_kf = calculate_errors(data_kf, data_gt)




plt.figure()
plt.plot(error_kf['x_gt'], - np.array(error_kf['z_gt']), label='Ground Truth', linewidth=2)
plt.scatter(error_kf['x_gt'], - np.array(data_kf['z']), label='CAM+IMU', s=3,color='orange')
plt.plot([0, 3900], [0, 0], color='black', alpha=0.7, linestyle='-',label='Runway')
plt.plot([-1000, -300], [60.96, 60.96], color='black', alpha=0.7, linestyle='--', label='Decision Height')
plt.ylabel('- Vertical Displacement(m)')
plt.xlabel('Reference distance to runway(m)')
plt.xlim(-2600,600)
plt.ylim(-1, 210)
plt.grid(color='gray', linewidth=0.5, alpha=0.7)
plt.legend()
plt.title('Vertical Distance over Reference Distance to Runway')
plt.show()

# colors = ['#F28080', '#6B7EB9', '#70B48F']


colors = ['#F5A1A1', '#A5C2E2', '#72C3A3']

plt.figure()
plt.plot(error_kf['x_gt'], [0] * len((error_kf['x_gt'])), label='Reference', color='black', linewidth=2)
plt.scatter(error_kf['x_gt'], error_kf['x'], label='Longitudinal Estimation Error', c=colors[0], s=1)
plt.scatter(error_kf['x_gt'], error_kf['y'], label='Lateral Estimation Error', c=colors[1], s=1)
plt.scatter(error_kf['x_gt'], error_kf['z'], label='Vertical Estimation Error', c=colors[2], s=1)
plt.xlabel('Reference distance to runway(m)')
plt.ylabel('Position Error(m)')
plt.ylim(-10, 10)
plt.legend()
plt.grid(linestyle='--')
plt.title('KF Position Error over distance to runway')
plt.show()

plt.figure()
data = [(error_kf['x']), (error_kf['y']), (error_kf['z'])]

boxprops = dict(linestyle='-', linewidth=2)
flierprops = dict(marker='.', markersize=2)

for i in range(len(data)):
    plt.boxplot(data[i], positions=[i+1], patch_artist=True,
                boxprops=dict(facecolor=colors[i], color=colors[i]),
                flierprops=dict(markerfacecolor=colors[i], markeredgecolor=colors[i], **flierprops))
    
plt.xticks([1, 2, 3], [r'Lon. with $\Delta \mathbf{\mathrm{X}}_0$', r'Lat. with $\Delta \mathbf{\mathrm{X}}_0$', r'Ver. with $\Delta \mathbf{\mathrm{X}}_0$'])
plt.xlabel('Error Type')
plt.ylabel('Position Error (m)')
plt.ylim(-4, 8)
plt.grid(linestyle='--')
plt.title('KF Absolute Position Error Distribution')
plt.show()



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


## also in eva_im.py, eva_im_results.py
plt.figure()
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,0], color="red", label='Longitudinal PL', s=marker_size)
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,1], color="#FF7C80", label='Lateral yPL', s=marker_size)
plt.scatter(data_im['timestamp'], np.array(data_im['VPLs']), color="green", label='Vertical PL', s=marker_size)
plt.plot(data_im['timestamp'], [VAL]*len(data_im['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_im['timestamp'], [HAL/np.sqrt(2)]*len(data_im['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')
plt.show()



## also in eva_im.py, eva_im_results.py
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



