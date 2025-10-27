"""
evaluation-part3.py

This script processes position estimation data from camera, KF, and IM, along with ground truth data,
and generates various plots to analyze the position estimation errors over time.

Usage:
    python evaluation-part3.py <kf_file> <cam_file> <im_file> <gt_fault_file> <gt_file> or python evaluation-part3.py
Arguments:
    <kf_file> : Path to the input file containing KF-based position estimation data.
    <cam_file> : Path to the input file containing camera-based position estimation data.
    <im_file> : Path to the input file containing IM-based position estimation data.
    <gt_fault_file> : Path to the input file containing ground truth fault data.
    <gt_file>  : Path to the input file containing ground truth data.
    Or you can run the script without arguments.
    No arguments: The script will use the file paths specified in the configuration file.
    <VILand-IM-root-dir>/config/config.yaml
Input File Format:
    The <kf_file> is the output of the "main_add_fault.exe" program -> res_kf.txt
    The <cam_file> is the output of the "main_add_fault.exe" program -> res_cam.txt
    The <im_file> is the output of the "main_add_fault.exe" program -> res_im.txt
    The <gt_fault_file> is the ground truth fault data file, is the output of the "main_add_fault.exe" program -> gt_fault.txt
    The <gt_file> is the ground truth data file (data_runway.csv).
    The input files should contain lines of data with the following format:
    For kf_file:
        timestamp x y z roll pitch yaw
    For cam_file:
        timestamp x y z std_x std_y std_z (vel_x vel_y vel_z use_threshold)
    For im_file:
        timestamp fault_detect HPL VPL HFOM VFOM PL[3] test_statistic[3] threshold[3] PL0[3] PL1[3] PL2[3]
    For gt_fault_file:
        timestamp isfault repro_error[6] cam_est_pos[3] cam_truth_pos[3] (fault_type)
    For gt_file:
        timestamp x y z (q_w q_x q_y q_z)
Output:
    The script generates the following plots:
    1. Missed Detection and False Alartm Rate Satistics, Fault Detection and Fault Occured Situation over Time 
    2. Longitudinal, Lateral, and Vertical Protection Levels over Time
    3. HPL、VPL、HFOM、VFOM over Time
    4. CAM, KF Longitudinal, Lateral, and Vertical Position Estimation Errors and Protection Level over Time
    5. Stanford plot for Vertical and Horizontal Performance
Example:
    python evaluation-part3.py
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


if len(sys.argv) == 1:
    import cv2
    config_path = '../config/config.yaml'
    config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
    data_folder_path = config.getNode("data_folder_path").string()
    result_folder_path_raw = config.getNode("result_folder_path").string()
    result_folder_path = result_folder_path_raw + '/added_fault' ##!!!
    if not os.path.exists(data_folder_path):
        print(f"Error: {data_folder_path} does not exist! The current mode is fault mode")
    config.release()
    kf_file = result_folder_path + '/res_kf.txt'
    cam_file = result_folder_path + '/res_cam.txt'
    im_file = result_folder_path + '/res_im.txt'
    gt_fault_file = result_folder_path + '/gt_fault.txt'
    gt_file = data_folder_path + '/mav0/state_groundtruth_estimate0/data_runway.csv'
else:
    if len(sys.argv) != 6:
        print("Usage: python evaluation-part3.py kf_file cam_file im_file gt_fault_file gt_file")
        sys.exit(1)
    kf_file = sys.argv[1]
    cam_file = sys.argv[2]
    im_file = sys.argv[3]
    gt_fault_file = sys.argv[4]
    gt_file = sys.argv[5]


TIME_LINE_INVIALID = 32.5
VAL = 5.3
HAL = 15.5
HFOM_threshold = 6.2
VFOM_threshold = 2

args_str = " ".join(sys.argv)
print(f"Command line: python {args_str}")

print("=====================================")
print("Input and parameters setting: ")
print(f"KF file:  {kf_file}")
print(f"Cam file: {cam_file}")
print(f"IM file:  {im_file}")
print(f"GT fault file:  {gt_fault_file}")
print(f"GT file:  {gt_file}")
print("=====================================")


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
error_cam_x = [error_cam['x'][i] for i in filtered_indices]


data_gt_fault = {
    "timestamp": [],
    "isfault": [],
    'repro_error': [],
    'cam_est_pos': [],
    'cam_truth_pos': [],
    'fault_type': []
}
with open(gt_fault_file, 'r') as file:
    next(file)
    for line in file:
        parts = line.split( )
        data_gt_fault["timestamp"].append(float(parts[0]) - initial_time)
        if int(parts[1]) > 0 or ((int(parts[1])==0) & (np.abs(float(parts[10])-float(parts[13])) > 10)):
            data_gt_fault["isfault"].append(1)
        else:
            data_gt_fault["isfault"].append(0)        
        data_gt_fault["repro_error"].append(np.array([float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]))
        data_gt_fault["cam_est_pos"].append(np.array([float(parts[8]), float(parts[9]), float(parts[10])]))
        data_gt_fault["cam_truth_pos"].append(np.array([float(parts[11]), float(parts[12]), float(parts[13])]))
        if len(parts) == 15:
            data_gt_fault["fault_type"].append(str(parts[14]))
        else:
            data_gt_fault["fault_type"].append('None')


md = 0
fd = 0
md_t = []
fd_t = []
def find_nearest_index(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

error_pe = error_kf
HPEs = []
VPEs = []
HPEs_cam = []
VPEs_cam = []
for idx_time in  data_im['timestamp']:
    idx = find_nearest_index(error_pe['timestamp'], idx_time)
    VPEs.append(np.abs(error_pe['z'][idx]))
    HPEs.append(np.sqrt(error_pe['x'][idx]**2 + error_pe['y'][idx]**2))

    idx2 = find_nearest_index(error_cam['timestamp'], idx_time)
    if np.sqrt(error_cam['x'][idx2]**2 + error_cam['y'][idx2]**2) > 30:
        HPEs_cam.append(30)
    else:
        HPEs_cam.append(np.sqrt(error_cam['x'][idx2]**2 + error_cam['y'][idx2]**2))

    if np.abs(error_cam['z'][idx2]) > 30:
        VPEs_cam.append(30)
    else:
        VPEs_cam.append(np.abs(error_cam['z'][idx2]))

for idx_time in data_im['timestamp']:
    idx = find_nearest_index(data_gt_fault['timestamp'], idx_time)
    idx2 = find_nearest_index(data_im['timestamp'], idx_time)
    if (data_gt_fault['isfault'][idx] == 1) & (data_im['fault'][idx2] == 0) & ((VPEs[idx2] > VAL) or (HPEs[idx2] > HAL)): # |PE|>AL and |test_statistic|<threshold
        md += 1
        md_t.append(round(idx_time,2))
    if (data_gt_fault['isfault'][idx] == 0) & (data_im['fault'][idx2] == 1) & ((VPEs[idx2] < VAL) & (HPEs[idx2] < HAL)): # |PE|<AL and |test_statistic|>threshold
        fd += 1
        fd_t.append(round(idx_time,2))
        
gt_corresponding_timestamps = []
gt_corresponding_PLs = []
for idx_time in data_gt_fault['timestamp']:
    idx = find_nearest_index(data_gt_fault['timestamp'], idx_time)
    if data_gt_fault['isfault'][idx] == 1:
        idx = find_nearest_index(data_im['timestamp'], idx_time)
        if (data_im['fault'][idx] == 0) & ((VPEs[idx2] > VAL) or (HPEs[idx] > HAL)):
            gt_corresponding_timestamps.append(idx_time)
            gt_corresponding_PLs.append(data_im['PLs'][idx])


fd_data = {
    "Counts": [fd],
    "Normal/Fault Counts": [data_im['fault'].count(0)],
    "Total Counts": [len(data_im['timestamp'])],
    "Rate": [fd/(data_im['fault'].count(0))],
    "Corresponding Timestamp": [fd_t]
}

md_data = {
    "Counts": [md],
    "Normal/Fault Counts": [data_gt_fault["isfault"].count(1)],
    "Total Counts": [len(data_im['timestamp'])],
    "Rate": [md/(data_gt_fault["isfault"].count(1))],
    "Corresponding Timestamp": [md_t]
}

df1 = pd.DataFrame(fd_data, index=['False Alert'])
df2 = pd.DataFrame(md_data, index=['Missed Detection'])

df = pd.concat([df1, df2])

print("===============================================================================================================")
print(df)
print("===============================================================================================================")


sample_rate = 10
maker = 3

fig, axs = plt.subplots(3, 1, sharex=True, figsize=(10, 8))

axs[0].plot(np.array(data_gt_fault['timestamp'])[::sample_rate], np.array(data_gt_fault['isfault'])[::sample_rate], '-', color="blue", label='fault added', markersize=maker)
axs[0].set_ylim(-0.1, 1.4)
axs[0].set_yticks([0, 1])
axs[0].set_yticklabels(['', 'fault added'], rotation=90)
axs[0].legend()
axs[0].fill_between(np.array(data_gt_fault['timestamp'])[::sample_rate], -1, 2, where=np.array(data_gt_fault['isfault'])[::sample_rate] == 1, color='gray', alpha=0.3, edgecolor='gray')

axs[1].plot(data_im['timestamp'], [VAL]*len(data_im['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
axs[1].plot(data_im['timestamp'], [HAL/np.sqrt(2)]*len(data_im['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
axs[1].plot(np.array(data_im['timestamp'])[::sample_rate], np.array(HPEs)[::sample_rate], color="red", label='HPE-KF')
axs[1].plot(np.array(data_im['timestamp'])[::sample_rate], np.array(VPEs)[::sample_rate], color="green", label='VPE-KF')
axs[1].scatter(np.array(data_im['timestamp'])[::sample_rate], np.array(HPEs_cam)[::sample_rate], color="red", label='HPE-CAM', s=maker)
axs[1].scatter(np.array(data_im['timestamp'])[::sample_rate], np.array(VPEs_cam)[::sample_rate], color="green", label='VPE-CAM', s=maker)
axs[1].set_ylabel('Position Error(m)')
axs[1].set_ylim(-1, 32)
axs[1].set_yticks([0, 10, 20, 30])
axs[1].set_yticklabels(['0', '10', '20', '>30'])
axs[1].legend()
axs[1].fill_between(np.array(data_gt_fault['timestamp'])[::sample_rate], -2, 40, where=np.array(data_gt_fault['isfault'])[::sample_rate] == 1, color='gray', alpha=0.3, edgecolor='gray')

axs[2].plot(np.array(data_im['timestamp'])[::sample_rate], np.array(data_im['fault'])[::sample_rate], '--', color="blue", label='fault detected', markersize=maker)
axs[2].set_ylim(-0.1, 1.4)
axs[2].set_xlabel('Timestamp(s)')
axs[2].set_yticks([0, 1])
axs[2].set_yticklabels(['', 'fault detected'], rotation=90)
axs[2].legend()
axs[2].fill_between(np.array(data_gt_fault['timestamp'])[::sample_rate], -1, 2, where=np.array(data_gt_fault['isfault'])[::sample_rate] == 1, color='gray', alpha=0.3, edgecolor='gray')

plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.show()


maker = 0.5
plt.figure()
plt.plot(data_gt_fault['timestamp'], data_gt_fault['isfault'], 'x', color="blue", label='occurred', markersize=maker)
plt.plot(data_im['timestamp'], data_im['fault'], 'o', color="red", label='detected', markersize=maker)
if (md > 0):
    plt.scatter(gt_corresponding_timestamps, [1] * len(gt_corresponding_timestamps), edgecolor='black', facecolor='none', s=15, label = 'Missed Detection')
plt.xlabel('Timestamp(s)')
plt.ylim(-0.1, 1.4)
plt.ylabel('Fault Detected or Occurred')
plt.yticks([0, 1], ['0', 'fault'])
plt.legend()
plt.title('Fault detected and occurred situation comparison')
plt.show()





marker_size = 1
## also in eva_im.py, eva_im_results.py
plt.figure()
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,0], color="red", label='Longitudinal PL', s=marker_size)
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,1], color="#FF7C80", label='Lateral yPL', s=marker_size)
plt.scatter(data_im['timestamp'], np.array(data_im['PLs'])[:,2], color="green", label='Vertical PL', s=marker_size)
plt.plot(data_im['timestamp'], [VAL]*len(data_im['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_im['timestamp'], [HAL/np.sqrt(2)]*len(data_im['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
## when the fault is detected, the PL value is nan, so the scatter below is missed detection
if (len(gt_corresponding_timestamps) > 0):
    plt.scatter(gt_corresponding_timestamps, np.array(gt_corresponding_PLs)[:,0], edgecolor='black', facecolor='none', s=15, label='Missed Detection Timestamps')
    plt.scatter(gt_corresponding_timestamps, np.array(gt_corresponding_PLs)[:,1], edgecolor='black', facecolor='none', s=15)
    plt.scatter(gt_corresponding_timestamps, np.array(gt_corresponding_PLs)[:,2], edgecolor='black', facecolor='none', s=15)

plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')
plt.show()





## also in eva_im.py, eva_im_results.py
plt.figure(figsize=(10, 4))
plt.subplots_adjust(hspace=0.5)
marker_size = 1
plt.subplot(1, 2, 1)
plt.scatter(data_im['timestamp'], data_im['VPLs'], color="green", label='VPL', s=marker_size)
plt.scatter(data_im['timestamp'], data_im['HPLs'], color="red", label='HPL', s=marker_size)
plt.plot(data_im['timestamp'], [VAL]*len(data_im['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_im['timestamp'], [HAL]*len(data_im['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')
plt.subplot(1, 2, 2)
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





import pandas as pd
data_gt = pd.DataFrame(data_gt)
filtered_times = data_gt[data_gt['z'] > -100]['timestamp']
min_time = filtered_times.min()
VPLs = [data_im['VPLs'][i] for i in range(len(data_im['timestamp'])) if data_im['timestamp'][i] > min_time and not math.isnan(data_im['VPLs'][i])]
HPLs = [data_im['HPLs'][i] for i in range(len(data_im['timestamp'])) if data_im['timestamp'][i] > min_time and not math.isnan(data_im['HPLs'][i])]
timestamp60 = [data_im['timestamp'][i] for i in range(len(data_im['timestamp'])) if data_im['timestamp'][i] > min_time and not math.isnan(data_im['HPLs'][i])]



# VPLs = data_im['VPLs']
# HPLs = data_im['HPLs']
error_pe = error_kf
HPEs = []
VPEs = []
im_timestamp = data_im['timestamp']
def find_nearest_index(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx
for idx_time in timestamp60:
    idx = find_nearest_index(error_pe['timestamp'], idx_time)
    VPEs.append(np.abs(error_pe['z'][idx]))
    HPEs.append(np.sqrt(error_pe['x'][idx]**2 + error_pe['y'][idx]**2))

df_violations = pd.DataFrame(data_im['violations'], columns=['Timestamp', 'Fault', 'HPL', 'VPL', 'HFOM', 'VFOM'])

table = tabulate(df_violations, headers='keys', tablefmt='grid')
print(table)
print("Initial time: ", initial_time)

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
