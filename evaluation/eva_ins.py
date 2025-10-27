"""
eva_ins.py

This script processes INS-based position estimation data and ground truth data, 
and generates various plots to analyze the position estimation errors over time.

Usage:
    python eva_ins.py <ins_file> <gt_file>
Arguments:
    <ins_file> : Path to the input file containing INS-based position estimation data.
    <gt_file>  : Path to the input file containing ground truth data.
    No arguments: The script will use the default file paths.
Input File Format:
    The <ins_file> is the output of the "main_ins.exe" program -> res_ins.txt
    The input files should contain lines of data with the following format:
    For ins_file:
        timestamp x y z
    For gt_file:
        timestamp x y z
Output:
    The script generates the following plots:
    1. INS Estimation Position and Ground Truth over Time
    2. INS Estimation Error and STD over Time
Example:
    python eva_ins.py D:/Code/618/mav0_zspd/res_ins.txt D:/Code/618/mav0_zspd/data.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import math
import sys


def parse_ins_gt_data(file_path, initial_time, is_gt=False):
    data = {
        'timestamp': [],
        'x': [],
        'y': [],
        'z': [],
        'std_x': [],
        'std_y': [],
        'std_z': []
    }
    
    with open(file_path, 'r') as file:
        next(file)
        for line in file:
            if is_gt:
                parts = line.split(',')
                data['timestamp'].append(float(parts[0]) / 1e9 - initial_time)
            else:
                parts = line.split()
                data['timestamp'].append(float(parts[0]) - initial_time)
            data['x'].append(float(parts[1]))
            data['y'].append(float(parts[2]))
            data['z'].append(float(parts[3]))
            if not is_gt:
                data['std_x'].append(float(parts[10]))
                data['std_y'].append(float(parts[11]))
                data['std_z'].append(float(parts[12]))
    return data

def calculate_errors(ins_data, gt_data):
    def find_nearest_index(array, value):
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return idx
    errors = {
        'timestamp': ins_data['timestamp'],
        'x': [],
        'y': [],
        'z': []
    }

    for i, timestamp in enumerate(ins_data['timestamp']):
        idx = find_nearest_index(gt_data['timestamp'], timestamp)
        errors['x'].append(ins_data['x'][i] - gt_data['x'][idx])
        errors['y'].append(ins_data['y'][i] - gt_data['y'][idx])
        errors['z'].append(ins_data['z'][i] - gt_data['z'][idx])
    
    return errors



if __name__ == '__main__':

    # Input and parameters setting:
    if len(sys.argv) > 2:
        ins_file = sys.argv[1]
        gt_file = sys.argv[2]
    else:
        print("Usage: python eva_ins.py <ins_file> <gt_file>")
        import cv2
        config_path = '../config/config.yaml'
        config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
        data_folder_path = config.getNode('data_folder_path').string()
        result_folder_path = config.getNode('result_folder_path').string()
        ins_file = result_folder_path + '/res_ins.txt'
        gt_file = data_folder_path + '/mav0/state_groundtruth_estimate0/data_runway.csv'
    print("INS file path to process:", ins_file)
    print("GT file path to process:", gt_file)

    with open(ins_file, 'r') as file:
        line = file.readline()
        line = file.readline()
        parts = line.split()
        initial_time = float(parts[0])

    print("initial_time: ", initial_time)

    data_gt = parse_ins_gt_data(gt_file, initial_time, is_gt=True)
    data_ins = parse_ins_gt_data(ins_file, initial_time)
    errors = calculate_errors(data_ins, data_gt)

    plt.subplots(1, 3, figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.scatter(data_gt['timestamp'], data_gt['x'], label='Ground Truth - x', s=3)
    plt.scatter(data_ins['timestamp'], data_ins['x'], label='INS - x', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Longitudinal Position(m)')
    plt.ylim(-1000, 500)
    plt.legend()
    plt.title('Longitudinal Position over Time')

    plt.subplot(1, 3, 2)
    plt.scatter(data_gt['timestamp'], data_gt['y'], label='Ground Truth - y', s=3)
    plt.scatter(data_ins['timestamp'], data_ins['y'], label='INS - y', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Lateral Position(m)')
    plt.ylim(-10, 10)
    plt.legend()
    plt.title('Lateral Position over Time')

    plt.subplot(1, 3, 3)
    plt.scatter(data_gt['timestamp'], data_gt['z'], label='Ground Truth - z', s=3)
    plt.scatter(data_ins['timestamp'], data_ins['z'], label='INS - z', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Vertical Position(m)')
    plt.ylim(-100, 10)
    plt.legend()
    plt.title('Vertical Position over Time')
    plt.show()

    # Plot the results
    plt.subplots(1, 3, figsize=(12, 4))
    dx = 40
    dy = 10
    dz = 10
    plt.subplot(1, 3, 1)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Ground Truth - x', s=1)
    plt.scatter(data_ins['timestamp'], errors['x'], label='INS Error - x', s=1)
    plt.plot(data_ins['timestamp'], data_ins['std_x'], label='INS STD - x', linestyle='-.', linewidth=0.8, color='black')
    plt.plot(data_ins['timestamp'], [-std for std in data_ins['std_x']], linestyle='-.', linewidth=0.8, color='black')
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Longitudinal Error(m)')
    plt.ylim(-dx, dx)
    plt.legend()
    plt.title('Longitudinal Error and STD over Time')
    plt.subplot(1, 3, 2)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Ground Truth - y', s=1)
    plt.scatter(data_ins['timestamp'], errors['y'], label='INS Error - y', s=1)
    plt.plot(data_ins['timestamp'], data_ins['std_y'], label='INS STD - y', linestyle='-.', linewidth=0.8, color='black')
    plt.plot(data_ins['timestamp'], [-std for std in data_ins['std_y']], linestyle='-.', linewidth=0.8, color='black')
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Lateral Error(m)')
    plt.ylim(-dy, dy)
    plt.legend()
    plt.title('Lateral Error and STD over Time')
    plt.subplot(1, 3, 3)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Ground Truth - z', s=1)
    plt.scatter(data_ins['timestamp'], errors['z'], label='INS Error - z', s=1)
    plt.plot(data_ins['timestamp'], data_ins['std_z'], label='INS STD - z', linestyle='-.', linewidth=0.8, color='black')
    plt.plot(data_ins['timestamp'], [-std for std in data_ins['std_z']], linestyle='-.', linewidth=0.8, color='black')
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Vertical Error(m)')
    plt.ylim(-dz, dz)
    plt.legend()
    plt.title('Vertical Error and STD over Time')
    plt.show()