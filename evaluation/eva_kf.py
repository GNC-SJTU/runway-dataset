"""
eva_kf.py

This script processes kalman filter(CAM+INS) position estimation data and ground truth data, 
and generates various plots to analyze the position estimation errors over time.

Usage:
    python eva_cam.py <kf_file> <gt_file>
Arguments:
    <kf_file> : Path to the input file containing KF-based position estimation data.
    <gt_file>  : Path to the input file containing ground truth data.
    No arguments: The script will use the default file paths.
Input File Format:
    The <kf_file> is the output of the "main.exe" program -> res_kf.txt
    The input files should contain lines of data with the following format:
    For kf_file:
        timestamp x y z
    For gt_file:
        timestamp x y z
Output:
    The script generates the following plots:
    1. KF Estimation Position and Ground Truth over Time
    2. KF Estimation Error over Time
    3. KF Estimation Roll, Pitch, Yaw and Ground Truth over Time
Example:
    python eva_kf.py D:/Code/618/mav0_zspd/res_kf.txt D:/Code/618/mav0_zspd/data.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import math
import sys
import quaternion


def parse_kf_gt_data(file_path, initial_time, is_gt=False):
    data = {
        'timestamp': [],
        'x': [],
        'y': [],
        'z': [],
        'roll': [],
        'pitch': [],
        'yaw': []
    }
    R2D = 180 / np.pi
    def quaternion_to_euler(q):
        r = quaternion.as_rotation_matrix(q)
        r = r # because in gt, the rotation matrix(runway->body) is the transpose of the rotation matrix in the result

        sy = np.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
        singular = sy < 1e-6

        if not singular:
            roll = np.arctan2(r[2, 1], r[2, 2])
            pitch = np.arctan2(-r[2, 0], sy)
            yaw = np.arctan2(r[1, 0], r[0, 0])
        else:
            roll = np.arctan2(-r[1, 2], r[1, 1])
            pitch = np.arctan2(-r[2, 0], sy)
            yaw = 0

        return roll, pitch, yaw
    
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
            if is_gt:
                q_run = np.quaternion(float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7]))
                euler = quaternion_to_euler(q_run)
                data['roll'].append(euler[0] * R2D)
                data['pitch'].append(euler[1] * R2D)
                data['yaw'].append(euler[2] * R2D)
            else:
                data['roll'].append(float(parts[4]) * R2D)
                data['pitch'].append(float(parts[5]) * R2D)
                data['yaw'].append(float(parts[6]) * R2D)
    return data

def calculate_errors(kf_data, gt_data):
    def find_nearest_index(array, value):
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return idx
    errors = {
        'timestamp': kf_data['timestamp'],
        'x_gt': [],
        'z_gt': [],
        'x': [],
        'y': [],
        'z': []
    }

    for i, timestamp in enumerate(kf_data['timestamp']):
        idx = find_nearest_index(gt_data['timestamp'], timestamp)
        errors['x_gt'].append(gt_data['x'][idx])
        errors['z_gt'].append(gt_data['z'][idx])
        errors['x'].append(kf_data['x'][i] - gt_data['x'][idx])
        errors['y'].append(kf_data['y'][i] - gt_data['y'][idx])
        errors['z'].append(kf_data['z'][i] - gt_data['z'][idx])
    
    return errors













if __name__ == '__main__':

    # Input and parameters setting:
    if len(sys.argv) > 2:
        kf_file = sys.argv[1]
        gt_file = sys.argv[2]
    else:
        print("Usage: python eva_kf.py <kf_file> <gt_file>")
        import cv2
        config_path = '../config/config.yaml'
        config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
        data_folder_path = config.getNode('data_folder_path').string()
        result_folder_path = config.getNode('result_folder_path').string()
        kf_file = result_folder_path + '/res_kf.txt'
        gt_file = data_folder_path + '/mav0/state_groundtruth_estimate0/data_runway.csv'
    print("KF file path to process:", kf_file)
    print("GT file path to process:", gt_file)

    with open(kf_file, 'r') as file:
        line = file.readline()
        line = file.readline()
        parts = line.split( )
        initial_time = float(parts[0])

    print("initial_time: ", initial_time)

    data_gt = parse_kf_gt_data(gt_file, initial_time, is_gt=True)
    data_kf = parse_kf_gt_data(kf_file, initial_time)
    errors = calculate_errors(data_kf, data_gt)


    plt.subplots(1, 3, figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.scatter(data_gt['timestamp'], data_gt['x'], label='Ground Truth - x', s=3)
    plt.scatter(data_kf['timestamp'], data_kf['x'], label='CAM+IMU - x', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Longitudinal Position(m)')
    plt.ylim(-2500, 500)
    plt.legend()
    plt.title('Longitudinal Position over Time')

    plt.subplot(1, 3, 2)
    plt.scatter(data_gt['timestamp'], data_gt['y'], label='Ground Truth - y', s=3)
    plt.scatter(data_kf['timestamp'], data_kf['y'], label='CAM+IMU - y', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Lateral Position(m)')
    plt.ylim(-10, 10)
    plt.legend()
    plt.title('Lateral Position over Time')

    plt.subplot(1, 3, 3)
    plt.scatter(data_gt['timestamp'], data_gt['z'], label='Ground Truth - z', s=3)
    plt.scatter(data_kf['timestamp'], data_kf['z'], label='CAM+IMU - z', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Vertical Position(m)')
    plt.ylim(-180, 10)
    plt.legend()
    plt.title('Vertical Position over Time')
    plt.show()

    # Plot the results
    plt.subplots(1, 3, figsize=(12, 4))
    dx = 5
    dy = 5
    dz = 5
    plt.subplot(1, 3, 1)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Groud Truth - x', s=1)
    plt.scatter(data_kf['timestamp'], errors['x'], label='CAM+IMU Error - x', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Longitudinal Error(m)')
    plt.ylim(-dx, dx)
    plt.legend()
    plt.title('Longitudinal Error and STD over Time')
    plt.subplot(1, 3, 2)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Groud Truth - y', s=1)
    plt.scatter(data_kf['timestamp'], errors['y'], label='CAM+IMU Error - y', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Lateral Error(m)')
    plt.ylim(-dy, dy)
    plt.legend()
    plt.title('Lateral Error and STD over Time')
    plt.subplot(1, 3, 3)
    plt.scatter(data_gt['timestamp'], [0] * len(data_gt['timestamp']), label='Groud Truth - z', s=1)
    plt.scatter(data_kf['timestamp'], errors['z'], label='CAM+IMU Error - z', s=1)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Vertical Error(m)')
    plt.ylim(-dz, dz)
    plt.legend()
    plt.title('Vertical Error and STD over Time')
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