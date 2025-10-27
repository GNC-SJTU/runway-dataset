"""
evaluation-part4.py

This script processes position estimation data from camera, KF, and IM, along with ground truth data,
and generates various plots to analyze the position estimation errors over time. 
It is the extension of evaluation-part3.py for process more files.

Example:
    python evaluation-part4.py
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






data_storage = {
    "timestamps": [],
    "kf_timestamps": [],
    "isfault": [],
    "fault": [],
    "PLs": [],
    "VPLs": [],
    "HPLs": [],
    "VFOMs": [],
    "HFOMs": [],
    "error_cam_x": [],
    "error_kf_x": [],
    "error_cam_y": [],
    "error_kf_y": [],
    "error_cam_z": [],
    "error_kf_z": [],
    "VPEs": [],
    "HPEs": [],
    "filtered_timestamps": [],
    "gt_corresponding_timestamps": [],
    "gt_corresponding_PLs": []
}

result_folder_paths = [
    result_folder_path,
    # 'G:/618/zspd-overbounding/mav0_zspd_cloudy_noon/added_fault',
    # 'G:/618/zspd-overbounding/mav0_zspd_rainy_noon/added_fault',
    # 'G:/618/zspd-overbounding/mav0_zspd_snow_noon/added_fault',
    # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_dusk/added_fault',
    # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_dusk_birds/added_fault',
    # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_morning/added_fault',
    # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_noon/added_fault',

]

for result_folder_path in result_folder_paths:
    kf_file = result_folder_path + '/res_kf.txt'
    cam_file = result_folder_path + '/res_cam.txt'
    im_file = result_folder_path + '/res_im.txt'
    gt_fault_file = result_folder_path + '/gt_fault.txt'

    TIME_LINE_INVIALID = 32.5
    VAL = 5.3
    HAL = 15.5
    HFOM_threshold = 6.2
    VFOM_threshold = 2

    args_str = " ".join(sys.argv)
    print("=====================================")
    print("Input and parameters setting: ")
    print(f"IM file:  {im_file}")
    print(f"GT fault file:  {gt_fault_file}")

    with open(kf_file, 'r') as file:
        line = file.readline()
        line = file.readline()
        parts = line.split()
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
            parts = line.split()
            data_gt_fault["timestamp"].append(float(parts[0]) - initial_time)
            if int(parts[1]) > 0 or ((int(parts[1]) == 0) & (np.abs(float(parts[10]) - float(parts[13])) > 10)):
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
    for idx_time in data_im['timestamp']:
        idx = find_nearest_index(error_pe['timestamp'], idx_time)
        VPEs.append(np.abs(error_pe['z'][idx]))
        HPEs.append(np.sqrt(error_pe['x'][idx]**2 + error_pe['y'][idx]**2))

    for idx_time in data_im['timestamp']:
        idx = find_nearest_index(data_gt_fault['timestamp'], idx_time)
        idx2 = find_nearest_index(data_im['timestamp'], idx_time)
        # if (data_gt_fault['isfault'][idx] == 1) & (data_im['fault'][idx2] == 0) & ((VPEs[idx2] > VAL) or (HPEs[idx2] > HAL)): # |PE|>AL and |test_statistic|<threshold
        #     md += 1
        #     md_t.append(round(idx_time,2))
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
    print(md_t)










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
    # print(table)

    data_storage["timestamps"].extend(data_im['timestamp'])
    data_storage["kf_timestamps"].extend(data_kf['timestamp'])
    data_storage["isfault"].extend(data_gt_fault['isfault'])
    data_storage["fault"].extend(data_im['fault'])
    data_storage["PLs"].extend(data_im['PLs'])
    data_storage["VPLs"].extend(data_im['VPLs'])
    data_storage["HPLs"].extend(data_im['HPLs'])
    data_storage["VFOMs"].extend(data_im['VFOMs'])
    data_storage["HFOMs"].extend(data_im['HFOMs'])
    data_storage["filtered_timestamps"].extend(filtered_timestamps)
    data_storage["error_cam_x"].extend(error_cam_x)
    data_storage["error_kf_x"].extend(error_kf['x'])
    data_storage["error_cam_y"].extend(error_cam['y'])
    data_storage["error_kf_y"].extend(error_kf['y'])
    data_storage["error_cam_z"].extend(error_cam['z'])
    data_storage["error_kf_z"].extend(error_kf['z'])
    data_storage["VPEs"].extend(VPEs)
    data_storage["HPEs"].extend(HPEs)



maker = 0.5
plt.figure()
plt.plot(data_storage['timestamps'], data_storage['isfault'], 'x', color="blue", label='occurred', markersize=maker)
plt.plot(data_storage['timestamps'], data_storage['fault'], 'o', color="red", label='detected', markersize=maker)
plt.xlabel('Timestamp(s)')
plt.ylim(-0.1, 1.4)
plt.ylabel('Fault Detected or Occurred')
plt.yticks([0, 1], ['0', 'fault'])
plt.legend()
plt.title('Fault detected and occurred situation comparison')
plt.show()

marker_size = 1
plt.figure()
plt.scatter(data_storage['timestamps'], np.array(data_storage['PLs'])[:,0], color="red", label='Longitudinal PL', s=marker_size)
plt.scatter(data_storage['timestamps'], np.array(data_storage['PLs'])[:,1], color="#FF7C80", label='Lateral yPL', s=marker_size)
plt.scatter(data_storage['timestamps'], np.array(data_storage['PLs'])[:,2], color="green", label='Vertical PL', s=marker_size)
plt.plot(data_storage['timestamps'], [VAL]*len(data_storage['timestamps']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_storage['timestamps'], [HAL/np.sqrt(2)]*len(data_storage['timestamps']), color="red", label='HAL', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')
plt.show()

plt.figure(figsize=(10, 4))
plt.subplots_adjust(hspace=0.5)
marker_size = 1
plt.subplot(1, 2, 1)
plt.scatter(data_storage['timestamps'], data_storage['VPLs'], color="green", label='VPL', s=marker_size)
plt.scatter(data_storage['timestamps'], data_storage['HPLs'], color="red", label='HPL', s=marker_size)
plt.plot(data_storage['timestamps'], [VAL]*len(data_storage['timestamps']), color="green", label='VAL', linestyle='--', linewidth=0.5)
plt.plot(data_storage['timestamps'], [HAL]*len(data_storage['timestamps']), color="red", label='HAL', linestyle='--', linewidth=0.5)
plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
plt.ylabel('Protection Level(m)')
plt.ylim(0, 20)
plt.legend()
plt.title('Protection Levels')
plt.subplot(1, 2, 2)
plt.scatter(data_storage['timestamps'], data_storage['VFOMs'], color="green", label='VFOM', s=marker_size)
plt.scatter(data_storage['timestamps'], data_storage['HFOMs'], color="red", label='HFOM', s=marker_size)
plt.plot(data_storage['timestamps'], [HFOM_threshold]*len(data_storage['timestamps']), color="red", label='HFOM Threshold', linestyle='--', linewidth=0.5)
plt.plot(data_storage['timestamps'], [VFOM_threshold]*len(data_storage['timestamps']), color="green", label='VFOM Threshold', linestyle='--', linewidth=0.5)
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
plt.scatter(data_storage['timestamps'], np.array(np.abs(data_storage['PLs']))[:,0], label='PL - x', s=1)
plt.scatter(data_storage['filtered_timestamps'], np.abs(data_storage['error_cam_x']), label='CAM Error - x', s=1)
plt.scatter(data_storage["kf_timestamps"], np.abs(data_storage['error_kf_x']), label='KF Error - x', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Longitudinal Error(m)')
plt.ylim(-0.2, dx)
plt.legend()
plt.title('Longitudinal Error over Time')
plt.subplot(1, 3, 2)
plt.scatter(data_storage['timestamps'], np.array(np.abs(data_storage['PLs']))[:,1], label='PL - y', s=1)
plt.scatter(data_storage['timestamps'], np.abs(data_storage['error_cam_y']), label='CAM Error - y', s=1)
plt.scatter(data_storage["kf_timestamps"], np.abs(data_storage['error_kf_y']), label='KF Error - y', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Lateral Error(m)')
plt.ylim(-0.2, dy)
plt.legend()
plt.title('Lateral Error over Time')
plt.subplot(1, 3, 3)
plt.scatter(data_storage['timestamps'], np.array(np.abs(data_storage['PLs']))[:,2], label='PL - z', s=1)
plt.scatter(data_storage['timestamps'], np.abs(data_storage['error_cam_z']), label='CAM Error - z', s=1)
plt.scatter(data_storage["kf_timestamps"], np.abs(data_storage['error_kf_z']), label='KF Error - z', s=1)
plt.xlabel('Timestamp(s)')
plt.ylabel('Vertical Error(m)')
plt.ylim(-0.2, dz)
plt.legend()
plt.title('Vertical Error over Time')
plt.show()

import importlib
import standford_plot
importlib.reload(standford_plot)
from standford_plot import standford_plot
PE = np.array(data_storage['VPEs'])
PL = np.array(data_storage['VPLs'])
AL = VAL
PE = np.array([x for x in PE if not np.isnan(x) and x <= AL])
PL = np.array([x for x in PL if not np.isnan(x) and x <= AL])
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
# standford_plot(PE, PL, AL, int(1.6*AL), int(1.6*AL), f'Vertical Performance: {data_storage["timestamps"][-1]-data_storage["timestamps"][0]:.1f}s at {len(data_storage["timestamps"])} epochs')

PE = np.array(data_storage['HPEs'])
PL = np.array(data_storage['HPLs'])
AL = HAL
PE = np.array([x for x in PE if not np.isnan(x) and x <= AL+8])
PL = np.array([x for x in PL if not np.isnan(x) and x <= AL+16])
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
plt.title('Histogram of Horizontal Protection Errors (PE) and Limits (PL)')
plt.ylim(0, 1.1)
plt.legend()
plt.show()
# standford_plot(PE, PL, AL, int(1.6*AL), int(1.6*AL), f'Horizontal Performance: {data_storage["timestamps"][-1]-data_storage["timestamps"][0]:.1f}s at {len(data_storage["timestamps"])} epochs')