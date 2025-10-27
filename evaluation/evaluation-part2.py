"""
evaluation-part2.py

This script processes position estimation data from camera, KF and IM, along with ground truth data,
and generates various plots to analyze the position estimation errors over time.

Usage:
    python evaluation-part2.py <kf_file> <cam_file> <im_file> <gt_file> or python evaluation-part2.py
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
    python evaluation-part2.py
"""
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import sys
import os
import math
import pandas as pd
from tabulate import tabulate
import cv2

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

df_violations = pd.DataFrame(data_im['violations'], columns=['Timestamp', 'Fault', 'HPL', 'VPL', 'HFOM', 'VFOM'])

table = tabulate(df_violations, headers='keys', tablefmt='grid')
print(table)
print("Initial time: ", initial_time)


filtered_indices = [i for i, t in enumerate(data_cam['timestamp']) if t <= TIME_LINE_INVIALID]
filtered_timestamps = [data_cam['timestamp'][i] for i in filtered_indices]
res_cam_x = [data_cam['x'][i] for i in filtered_indices]
error_cam_x = [error_cam['x'][i] for i in filtered_indices]
std_cam_x = [data_cam['std_x'][i] for i in filtered_indices]




marker = 4
sample_rate = 5
plt.subplots(1, 3, figsize=(12, 4))
plt.subplot(1, 3, 1)
colors = matplotlib.colormaps.get_cmap('Reds')
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PLs'])[::sample_rate, 0], color=colors(0.9), label='LoPL', markersize=2)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL0s'])[::sample_rate, 0], 'o', fillstyle='none', color=colors(0.1), label='LoPL0', markersize=marker)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL1s'])[::sample_rate, 0], '+', color=colors(0.5), label='LoPL1', markersize=marker)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL2s'])[::sample_rate, 0], 'x', color=colors(0.7), label='LoPL2', markersize=marker)         
plt.xlabel('Timestamp(s)')
plt.ylabel('Protection Level(m)')
plt.ylim(1e-4, 3e2)
plt.legend()
plt.title('Longitudinal Protection Levels')
plt.subplot(1, 3, 2)
colors = matplotlib.colormaps.get_cmap('Blues')
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PLs'])[::sample_rate, 1], color=colors(0.9), label='LaPL', markersize=2)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL0s'])[::sample_rate, 1], 'o', fillstyle='none', color=colors(0.1), label='LaPL0', markersize=marker)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL1s'])[::sample_rate, 1], '+', color=colors(0.5), label='LaPL1', markersize=marker)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL2s'])[::sample_rate, 1], 'x', color=colors(0.7), label='LaPL2', markersize=marker)
plt.xlabel('Timestamp(s)')
plt.ylabel('Protection Level(m)')
plt.ylim(1e-4, 3e2)
plt.legend()
plt.title('Lateral Protection Levels')
plt.subplot(1, 3, 3)
colors = matplotlib.colormaps.get_cmap('Greens')
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PLs'])[::sample_rate, 2], color=colors(0.9), label='VPL', markersize=2)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL0s'])[::sample_rate, 2], 'o', fillstyle='none', color=colors(0.1), label='VPL0', markersize=marker)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL1s'])[::sample_rate, 2], '+', color=colors(0.5), label='VPL1', markersize=marker)
plt.semilogy(data_im['timestamp'][::sample_rate], np.array(data_im['PL2s'])[::sample_rate, 2], 'x', color=colors(0.7), label='VPL2', markersize=marker)
plt.xlabel('Timestamp(s)')
plt.ylabel('Protection Level(m)')
plt.ylim(1e-4, 3e2)
plt.legend()
plt.title('Vertical Protection Levels')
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


marker = 1
plt.subplot(2, 1, 1)
plt.subplots_adjust(hspace=0.6)
plt.semilogy(data_im['timestamp'], np.array(data_im['test_statistics'])[:, 0], 'x', color="blue", label='$S_{lon}^2$', markersize=marker)
plt.semilogy(data_im['timestamp'], np.array(data_im['test_statistics'])[:, 1], 'o', color="red", label='$S_{lat}^2$', markersize=marker)
plt.semilogy(data_im['timestamp'], np.array(data_im['test_statistics'])[:, 2], '+', color="green", label='$S_{ver}^2$', markersize=marker)   
plt.semilogy(data_im['timestamp'], np.array(data_im['thresholds'])[:, 0], color="blue", label='$D_{lon}$')
plt.semilogy(data_im['timestamp'], np.array(data_im['thresholds'])[:, 1], color="red", label='$D_{lat}$')
plt.semilogy(data_im['timestamp'], np.array(data_im['thresholds'])[:, 2], color="green", label='$D_{ver}$')      
plt.xlabel('Timestamp(s)')
plt.ylabel('Test statistics $s^2$ ($m^2$)')
plt.ylim(1e-4, 2e3)
plt.legend()
plt.title('Actual and required Fault Detection performance')
faults_zero = np.array(data_im['fault'], dtype=float)
faults_zero[faults_zero != 0] = np.nan
faults_one = np.array(data_im['fault'], dtype=float)
faults_one[faults_one != 1] = np.nan

plt.subplot(2, 1, 2)
plt.scatter(data_im['timestamp'], faults_zero, color="blue", label='No Fault', s=marker)
plt.scatter(data_im['timestamp'], faults_one, color="red", label='Fault Detected', s=marker)
plt.xlabel('Timestamp(s)')
plt.ylabel('Fault Existence')
plt.yticks([0, 1], ['0', 'alert'])
plt.ylim(-0.1, 1.1)
plt.legend()
plt.title('Fault existence situation')
plt.show()


import pandas as pd
data_gt = pd.DataFrame(data_gt)
filtered_times = data_gt[data_gt['z'] > -100]['timestamp']
min_time = filtered_times.min()
VPLs = [data_im['VPLs'][i] for i in range(len(data_im['timestamp'])) if data_im['timestamp'][i] > min_time and not math.isnan(data_im['VPLs'][i])]
HPLs = [data_im['HPLs'][i] for i in range(len(data_im['timestamp'])) if data_im['timestamp'][i] > min_time and not math.isnan(data_im['HPLs'][i])]
LaPLs = [data_im['PLs'][i][1] for i in range(len(data_im['timestamp'])) if data_im['timestamp'][i] > min_time and not math.isnan(data_im['PLs'][i][1])]
timestamp60 = [data_im['timestamp'][i] for i in range(len(data_im['timestamp'])) if data_im['timestamp'][i] > min_time and not math.isnan(data_im['HPLs'][i])]



# VPLs = data_im['VPLs']
# HPLs = data_im['HPLs']
error_pe = error_kf
HPEs = []
VPEs = []
LaPEs = []
im_timestamp = data_im['timestamp']
def find_nearest_index(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx
for idx_time in timestamp60:
    idx = find_nearest_index(error_pe['timestamp'], idx_time)
    VPEs.append(np.abs(error_pe['z'][idx]))
    HPEs.append(np.sqrt(error_pe['x'][idx]**2 + error_pe['y'][idx]**2))
    LaPEs.append(np.abs(error_pe['y'][idx]))

print("=====================================")
print(len(VPEs), len(HPEs), len(LaPEs))
print("max(VPLs): ", max(VPLs))
print("max(HPLs): ", max(HPLs))
print("max(LaPLs): ", max(LaPLs))
VPE_95 = np.percentile(VPEs, 95)
HPE_95 = np.percentile(HPEs, 95)
LaPE_95 = np.percentile(LaPEs, 95)
print("VPE_95: ", VPE_95)
print("HPE_95: ", HPE_95)
print("LaPE_95: ", LaPE_95)
print("=====================================")

import importlib
import standford_plot
importlib.reload(standford_plot)
from standford_plot import standford_plot
PE = np.array(VPEs)
PL = np.array(VPLs)
AL = VAL
plt.figure()
hist_PE, bins_PE = np.histogram(PE, bins=50, density=True)
hist_PL, bins_PL = np.histogram(PL, bins=50, density=True)
hist_PE = hist_PE / hist_PE.max()
hist_PL = hist_PL / hist_PL.max()
plt.hist(bins_PE[:-1], bins_PE, weights=hist_PE, alpha=0.5, label='VPE', color='#00933f')
plt.hist(bins_PL[:-1], bins_PL, weights=hist_PL, alpha=0.5, label='VPL', color='#6a6fec')
plt.plot([AL, AL], [0, 1], label='VAL', color='red')
plt.xlabel('PE/PL Value(m)')
plt.ylabel('Frequency')
plt.title('Histogram of Vertical Protection Errors (PE) and Limits (PL)')
plt.ylim(0, 1.1) 
plt.legend()
plt.show()
standford_plot(PE,PL,AL,int(1.6*AL),int(1.6*AL),f'Vertical Performance: {im_timestamp[-1]-im_timestamp[0]:.1f}s at {len(timestamp60)} epochs'),
PE = np.array(HPEs)
PL = np.array(HPLs)
AL = HAL
plt.figure()
hist_PE, bins_PE = np.histogram(PE, bins=50, density=True)
hist_PL, bins_PL = np.histogram(PL, bins=50, density=True)
hist_PE = hist_PE / hist_PE.max()
hist_PL = hist_PL / hist_PL.max()
plt.hist(bins_PE[:-1], bins_PE, weights=hist_PE, alpha=0.5, label='HPE', color='#00933f')
plt.hist(bins_PL[:-1], bins_PL, weights=hist_PL, alpha=0.5, label='HPL', color='#6a6fec')
plt.plot([AL, AL], [0, 1], label='HAL', color='red')
plt.xlabel('PE/PL Value(m)')
plt.ylabel('Frequency')
plt.title('Histogram of Hortizontal Protection Errors (PE) and Limits (PL)')
plt.ylim(0, 1.1)
plt.legend()
plt.show()
standford_plot(PE,PL,AL,int(1.6*AL),int(1.6*AL),f'Hortizontal Performance: {im_timestamp[-1]-im_timestamp[0]:.1f}s at {len(timestamp60)} epochs'),
