"""
eva_cam.py

This script processes camera-based position estimation data and ground truth data, 
and generates various plots to analyze the position estimation errors over time.

Usage:
    python eva_cam.py <cam_file> <gt_file>
Arguments:
    <cam_file> : Path to the input file containing camera-based position estimation data.
    <gt_file>  : Path to the input file containing ground truth data.
    No arguments: The script will use the default file paths.
Input File Format:
    The <cam_file> is the output of the "main.exe" program -> res_cam.txt
    The input files should contain lines of data with the following format:
    For cam_file:
        timestamp x y z std_x std_y std_z
    For gt_file:
        timestamp x y z
Output:
    The script generates the following plots:
    1. Cam Estimation Position and Ground Truth over Time
    2. Cam Estimation Error and STD over Time
    3. Cam Estimation Vertical Distance over x^R
    4. Cam Estimation Error and STD over x^R
    
Example:
    python eva_cam.py D:/Code/618/mav0_zspd/res_cam.txt D:/Code/618/mav0_zspd/data.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import math
import sys


def parse_cam_gt_data(file_path, initial_time, is_gt=False):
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
                data['std_x'].append(float(parts[4]))
                data['std_y'].append(float(parts[5]))
                data['std_z'].append(float(parts[6]))
    return data

def calculate_errors(cam_data, gt_data):
    def find_nearest_index(array, value):
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return idx
    errors = {
        'timestamp': cam_data['timestamp'],
        'x_gt': [],
        'z_gt': [],
        'x': [],
        'y': [],
        'z': []
    }

    for i, timestamp in enumerate(cam_data['timestamp']):
        idx = find_nearest_index(gt_data['timestamp'], timestamp)
        errors['x_gt'].append(gt_data['x'][idx])
        errors['z_gt'].append(gt_data['z'][idx])
        errors['x'].append(cam_data['x'][i] - gt_data['x'][idx])
        errors['y'].append(cam_data['y'][i] - gt_data['y'][idx])
        errors['z'].append(cam_data['z'][i] - gt_data['z'][idx])
    
    return errors



if __name__ == '__main__':

    # Input and parameters setting:
    if len(sys.argv) > 2:
        cam_file = sys.argv[1]
        gt_file = sys.argv[2]
    else:
        print("Usage: python eva_cam.py <cam_file> <gt_file>")
        import cv2
        config_path = '../config/config.yaml'
        config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
        data_folder_path = config.getNode('data_folder_path').string()
        result_folder_path = config.getNode('result_folder_path').string()
        cam_file = result_folder_path + '/res_cam.txt'
        gt_file = data_folder_path + '/mav0/state_groundtruth_estimate0/data_runway.csv'
    print("CAM file path to process:", cam_file)
    print("GT file path to process:", gt_file)

    TIME_LINE_INVIALID = 32.48

    with open(cam_file, 'r') as file:
        line = file.readline()
        line = file.readline()
        parts = line.split()
        initial_time = float(parts[0])

    print("initial_time: ", initial_time)

    data_gt = parse_cam_gt_data(gt_file, initial_time, is_gt=True)
    data_cam = parse_cam_gt_data(cam_file, initial_time)
    errors = calculate_errors(data_cam, data_gt)

    filtered_indices = [i for i, t in enumerate(data_cam['timestamp']) if t <= TIME_LINE_INVIALID]
    filtered_timestamps = [data_cam['timestamp'][i] for i in filtered_indices]
    gt_x = [errors['x_gt'][i] for i in filtered_indices]
    res_cam_x = [data_cam['x'][i] for i in filtered_indices]
    error_cam_x = [errors['x'][i] for i in filtered_indices]
    std_x = [data_cam['std_x'][i] for i in filtered_indices]

    plt.subplots(1, 3, figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.scatter(data_gt['timestamp'], data_gt['x'], label='Ground Truth - x', s=3)
    plt.scatter(filtered_timestamps, res_cam_x, label='CAM - x', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Longitudinal Position(m)')
    plt.ylim(-2600, 500)
    plt.legend()
    plt.title('Longitudinal Position over Time')

    plt.subplot(1, 3, 2)
    plt.scatter(data_gt['timestamp'], data_gt['y'], label='Ground Truth - y', s=3)
    plt.scatter(data_cam['timestamp'], data_cam['y'], label='CAM - y', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Lateral Position(m)')
    plt.ylim(-10, 10)
    plt.legend()
    plt.title('Lateral Position over Time')

    plt.subplot(1, 3, 3)
    plt.scatter(data_gt['timestamp'], data_gt['z'], label='Ground Truth - z', s=3)
    plt.scatter(data_cam['timestamp'], data_cam['z'], label='CAM - z', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Vertical Position(m)')
    plt.ylim(-180, 10)
    plt.legend()
    plt.title('Vertical Position over Time')
    plt.show()

    # Plot the results
    plt.subplots(1, 3, figsize=(12, 4))
    dx = 80
    dy = 10
    dz = 10
    plt.subplot(1, 3, 1)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Ground Truth - x', s=1)
    plt.scatter(filtered_timestamps, error_cam_x, label='CAM Error - x', s=1)
    plt.plot(filtered_timestamps, std_x, label='CAM STD - x', linestyle='-.', linewidth=0.8, color='black')
    plt.plot(filtered_timestamps, - np.array(std_x), linestyle='-.', linewidth=0.8, color='black')
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Longitudinal Error(m)')
    plt.ylim(-dx, dx)
    plt.legend()
    plt.title('Longitudinal Error and STD over Time')
    plt.subplot(1, 3, 2)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Ground Truth - y', s=1)
    plt.scatter(data_cam['timestamp'], errors['y'], label='CAM Error - y', s=1)
    plt.plot(data_cam['timestamp'], data_cam['std_y'], label='CAM STD - y', linestyle='-.', linewidth=0.8, color='black')
    plt.plot(data_cam['timestamp'], [-std for std in data_cam['std_y']], linestyle='-.', linewidth=0.8, color='black')
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Lateral Error(m)')
    plt.ylim(-dy, dy)
    plt.legend()
    plt.title('Lateral Error and STD over Time')
    plt.subplot(1, 3, 3)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Ground Truth - z', s=1)
    plt.scatter(data_cam['timestamp'], errors['z'], label='CAM Error - z', s=1)
    plt.plot(data_cam['timestamp'], data_cam['std_z'], label='CAM STD - z', linestyle='-.', linewidth=0.8, color='black')
    plt.plot(data_cam['timestamp'], [-std for std in data_cam['std_z']], linestyle='-.', linewidth=0.8, color='black')
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Vertical Error(m)')
    plt.ylim(-dz, dz)
    plt.legend()
    plt.title('Vertical Error and STD over Time')
    plt.show()





    sample_rate = 3
    errors_x_gt = np.array(errors['x_gt'])
    errors_x = np.array(errors['x'])
    z_gt = np.array(errors['z_gt'])
    z = np.array(data_cam['z'])


    plt.figure(figsize=(3, 4))
    plt.plot(errors_x_gt / 1000, - z_gt, label='Ground Truth', linewidth=2)
    plt.scatter(errors_x_gt[::sample_rate] / 1000,  -z[::sample_rate], label='CAM', s=3,color='orange')
    plt.plot([0, 3.9], [0, 0], color='black', alpha=0.7, linestyle='-',label='Runway')
    plt.plot([-1, -0.3], [60.96, 60.96], color='black', alpha=0.7, linestyle='--', label='Decision Height')
    plt.ylabel('-Vertical Displacement(m)')
    plt.xlabel(r'Reference distance to runway $t_x$(km)')
    plt.xlim(-2.7,0.6)
    plt.ylim(-1, 180)
    plt.grid(color='gray', linewidth=0.5, alpha=0.7)
    plt.legend()
    plt.title('Vertical Distance over Reference Distance to Runway')
    plt.show()


    plt.rcParams['font.family'] = 'Times New Roman'
    plt.subplots(3, 1)
    plt.subplots_adjust(hspace=0.155)
    plt.subplot(3, 1, 1)
    plt.plot(errors_x_gt / 1000 , [0] * len(errors_x_gt), label='reference', color='#00FFFF', linewidth=2)
    plt.scatter(errors_x_gt[::sample_rate] / 1000, errors['y'][::sample_rate], label='CAM Error - y', s=3, color='orange')
    plt.axvline(x=-1, color='red',alpha = 0.3,linestyle='--')
    plt.ylabel(r'$\Delta t_y$, m')
    plt.xlim(-2.5,0.6)
    plt.ylim(-6, 5)
    plt.grid(color='gray', linewidth=0.5, alpha=0.7) 
    plt.tick_params(labelbottom=False) 
    plt.subplot(3, 1, 2)
    plt.plot(errors_x_gt / 1000, [0] * len(errors_x_gt), label='reference', color='#00FFFF', linewidth=2)
    plt.scatter(errors_x_gt[::sample_rate] / 1000, errors['z'][::sample_rate], label='CAM Error - z', s=3, color='orange')
    plt.axvline(x=-1, color='red',alpha = 0.3,linestyle='--')
    plt.ylabel(r'$\Delta t_z$, m')
    plt.xlim(-2.5,0.6)
    plt.ylim(-10, 11)
    plt.grid(color='gray', linewidth=0.5, alpha=0.7) 
    plt.tick_params(labelbottom=False) 
    plt.subplot(3, 1, 3)
    plt.plot(errors_x_gt / 1000, [0] * len(errors_x_gt), label='reference', color='#00FFFF', linewidth=2)
    plt.scatter(errors_x_gt[::sample_rate] / 1000,  errors_x[::sample_rate], label='CAM Error - x', s=3, color='orange')
    plt.axvline(x=-1, color='red',alpha = 0.3,linestyle='--')
    plt.ylabel(r'$\Delta t_x$, m')
    plt.xlim(-2.5,0.6)
    plt.ylim(-230, 230)
    plt.grid(color='gray', linewidth=0.5, alpha=0.7) 
    plt.xlabel(r'Reference distance to runway $t_x$, km')
    plt.legend()
    plt.show()