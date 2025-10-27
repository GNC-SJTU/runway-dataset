"""
eva_im.py

This script processes integrity monitoring (IM) data from file and generates various plots to analyze the fault detection performance and protection levels.

Usage:
    python eva_im.py <file1> <file2> ...
Arguments:
    <file1> <file2> ... : Paths to the input files containing IM data.
    No arguments: The script will use the default file paths.
Input File Format:
    The input files is the output of the "main.exe" program -> res_im.txt
    Each input file should contain lines of data with the following format:
    timestamp fault_detect HPL VPL HFOM VFOM PL[3] test_statistic[3] threshold[3] PL0[3] PL1[3] PL2[3]
Output:
    The script generates the following plots:
    1. PL > AL or FOM > threshold: A table showing the bad situation protection levels when the protection levels exceed the alert limits or the figure of merits exceed the thresholds.
    2. Fault existence situation: A scatter plot showing the fault detection status over time.
       Protection Levels: A scatter plot showing the Horizontal Protection Level (HPL) and Vertical Protection Level (VPL) over time, along with their respective alert limits (HAL and VAL).
       Accuracy Levels: A scatter plot showing the Horizontal Figure of Merit (HFOM) and Vertical Figure of Merit (VFOM) over time, along with their respective thresholds.
    3. Protection Levels vs. Alert Limit(xPL, yPL, zPL): A scatter plot showing the protection levels in the x, y, and z directions over time.
    4. Test statistics vs. thresholds: A semilogarithmic plot showing the test statistics and their corresponding thresholds over time.
       Fault existence situation (detailed): A scatter plot showing the detailed fault detection status over time.
    5. Protection Levels (LoPL, LaPL, VPL): Semilogarithmic plots with different H0 H1 H2, showing the longitudinal, lateral, and vertical protection levels over time.
Example:
    python eva_im.py D:/Code/618/mav0_zspd/res_im.txt
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
from tabulate import tabulate
import cv2
import matplotlib


def parse_im_data(gt_file, initial_time, VAL=5.3, HAL=15.5, HFOM_threshold=6.2, VFOM_threshold=2):
    data = {
        'timestamp': [],
        'fault': [],
        'HPLs': [],
        'VPLs': [],
        'HFOMs': [],
        'VFOMs': [],
        'PLs': [],
        'test_statistics': [],
        'thresholds': [],
        'PL0s': [],
        'PL1s': [],
        'PL2s': [],
        'violations': []
    }
    with open(gt_file, 'r') as file:
        next(file)
        for line in file:
            parts = line.split()
            timestamp = float(parts[0]) - initial_time
            fault = int(parts[1])
            HPL = float(parts[2])
            VPL = float(parts[3])
            HFOM = float(parts[4])
            VFOM = float(parts[5])
            xPL = float(parts[6])
            yPL = float(parts[7])
            zPL = float(parts[8])
            if fault == 0: 
                data['timestamp'].append(timestamp)
                data['fault'].append(fault)
                data['HPLs'].append(HPL)
                data['VPLs'].append(VPL)
                data['HFOMs'].append(HFOM)
                data['VFOMs'].append(VFOM)
                data['PLs'].append(np.array([xPL, yPL, zPL]))
                data['test_statistics'].append(np.array([float(parts[9]), float(parts[10]), float(parts[11])]))
                data['thresholds'].append(np.array([float(parts[12]), float(parts[13]), float(parts[14])]))
                data['PL0s'].append(np.array([float(parts[15]), float(parts[16]), float(parts[17])]))
                data['PL1s'].append(np.array([float(parts[18]), float(parts[19]), float(parts[20])]))
                data['PL2s'].append(np.array([float(parts[21]), float(parts[22]), float(parts[23])]))
                if VPL > VAL or HPL > HAL or HFOM > HFOM_threshold or VFOM > VFOM_threshold:
                    data['violations'].append([timestamp, fault, HPL, VPL, HFOM, VFOM])
            else:
                data['timestamp'].append(timestamp)
                data['fault'].append(fault)
                data['HPLs'].append(np.nan)
                data['VPLs'].append(np.nan)
                data['HFOMs'].append(np.nan)
                data['VFOMs'].append(np.nan)
                data['PLs'].append(np.array([np.nan, np.nan, np.nan]))
                data['test_statistics'].append(np.array([float(parts[9]), float(parts[10]), float(parts[11])]))
                data['thresholds'].append(np.array([float(parts[12]), float(parts[13]), float(parts[14])]))
                data['PL0s'].append(np.array([np.nan, np.nan, np.nan]))
                data['PL1s'].append(np.array([np.nan, np.nan, np.nan]))
                data['PL2s'].append(np.array([np.nan, np.nan, np.nan]))
                if VPL > VAL or HPL > HAL or HFOM > HFOM_threshold or VFOM > VFOM_threshold:
                    data['violations'].append([timestamp, fault, np.nan, np.nan, np.nan, np.nan])                

    return data



if __name__ == '__main__':

    # Input and parameters setting: 
    im_file = sys.argv[1:]
    print("Usage: python eva_im.py <file1> <file2> ...")
    if not im_file:
        import cv2
        config_path = '../config/config.yaml'
        config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
        result_folder_path = config.getNode('result_folder_path').string()
        im_file = result_folder_path + '/res_im.txt'

    print("File paths to process:", im_file)

    VAL = 5.3
    HAL = 15.5
    HFOM_threshold = 6.2
    VFOM_threshold = 2

    with open(im_file, 'r') as file:
        line = file.readline()
        line = file.readline()
        line = file.readline()
        parts = line.split()
        initial_time = float(parts[0])

    print("Initial time:", initial_time)
    data = parse_im_data(im_file, initial_time)


    df_violations = pd.DataFrame(data['violations'], columns=['Timestamp', 'Fault', 'HPL', 'VPL', 'HFOM', 'VFOM'])

    table = tabulate(df_violations, headers='keys', tablefmt='grid')
    print(table)
    print("Initial time: ", initial_time)

    if len(data['timestamp']) > 1:
        time_intervals = np.diff(data['timestamp'])
        average_interval = np.mean(time_intervals)
        output_rate = 1 / average_interval
        print(f"Output Rate: {output_rate:.2f} Hz")
    else:
        print("Not enough data to process")

    # Plot the results
    plt.figure(figsize=(12, 15))
    plt.subplots_adjust(hspace=0.5)
    marker_size = 1

    plt.subplot(3, 1, 1)
    plt.scatter(data['timestamp'], data['fault'], color="red", label='Fault Detected', s=marker_size)
    plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
    plt.ylabel('Fault Existence')
    plt.yticks([0, 1], ['0', 'alert'])
    plt.ylim(-0.1, 1.5)
    plt.legend()
    plt.title('Fault existence situation')

    plt.subplot(3, 1, 2)
    plt.scatter(data['timestamp'], data['VPLs'], color="green", label='VPL', s=marker_size)
    plt.scatter(data['timestamp'], data['HPLs'], color="red", label='HPL', s=marker_size)
    plt.plot(data['timestamp'], [VAL]*len(data['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
    plt.plot(data['timestamp'], [HAL]*len(data['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
    plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
    plt.ylabel('Protection Level(m)')
    plt.ylim(0, 20)
    plt.legend()
    plt.title('Protection Levels')

    plt.subplot(3, 1, 3)
    plt.scatter(data['timestamp'], data['VFOMs'], color="green", label='VFOM', s=marker_size)
    plt.scatter(data['timestamp'], data['HFOMs'], color="red", label='HFOM', s=marker_size)
    plt.plot(data['timestamp'], [HFOM_threshold]*len(data['timestamp']), color="red", label='HFOM Threshold', linestyle='--', linewidth=0.5)
    plt.plot(data['timestamp'], [VFOM_threshold]*len(data['timestamp']), color="green", label='VFOM Threshold', linestyle='--', linewidth=0.5)
    plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
    plt.ylabel('Accuracy(m)')
    plt.ylim(0, 10)
    plt.legend()
    plt.title('Accuracy Levels')

    plt.show()

    plt.figure()
    plt.scatter(data['timestamp'], np.array(data['PLs'])[:,0], color="red", label='xPL', s=marker_size)
    plt.scatter(data['timestamp'], np.array(data['PLs'])[:,1], color="blue", label='yPL', s=marker_size)
    plt.scatter(data['timestamp'], np.array(data['PLs'])[:,2], color="green", label='zPL', s=marker_size)
    plt.plot(data['timestamp'], [VAL]*len(data['timestamp']), color="green", label='VAL', linestyle='--', linewidth=0.5)
    plt.plot(data['timestamp'], [HAL]*len(data['timestamp']), color="red", label='HAL', linestyle='--', linewidth=0.5)
    plt.xlabel('Timestamp(s) from ' + str(initial_time) + 's')
    plt.ylabel('Protection Level(m)')
    plt.ylim(0, 20)
    plt.legend()
    plt.title('Protection Levels')
    plt.show()

    marker = 1
    plt.subplot(2, 1, 1)
    plt.subplots_adjust(hspace=0.6)
    plt.semilogy(data['timestamp'], np.array(data['test_statistics'])[:, 0], 'x', color="blue", label='$S_{lon}^2$', markersize=marker)
    plt.semilogy(data['timestamp'], np.array(data['test_statistics'])[:, 1], 'o', color="red", label='$S_{lat}^2$', markersize=marker)
    plt.semilogy(data['timestamp'], np.array(data['test_statistics'])[:, 2], '+', color="green", label='$S_{ver}^2$', markersize=marker)   
    plt.semilogy(data['timestamp'], np.array(data['thresholds'])[:, 0], color="blue", label='$D_{lon}$')
    plt.semilogy(data['timestamp'], np.array(data['thresholds'])[:, 1], color="red", label='$D_{lat}$')
    plt.semilogy(data['timestamp'], np.array(data['thresholds'])[:, 2], color="green", label='$D_{ver}$')      
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Test statistics $s^2$ ($m^2$)')
    plt.ylim(1e-4, 2e3)
    plt.legend()
    plt.title('Actual and required Fault Detection performance')
    faults_zero = np.array(data['fault'], dtype=float)
    faults_zero[faults_zero != 0] = np.nan
    faults_one = np.array(data['fault'], dtype=float)
    faults_one[faults_one != 1] = np.nan

    plt.subplot(2, 1, 2)
    plt.scatter(data['timestamp'], faults_zero, color="blue", label='No Fault', s=marker)
    plt.scatter(data['timestamp'], faults_one, color="red", label='Fault Detected', s=marker)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Fault Existence')
    plt.yticks([0, 1], ['0', 'alert'])
    plt.ylim(-0.1, 1.1)
    plt.legend()
    plt.title('Fault existence situation')
    plt.show()

    marker = 4
    sample_rate = 5
    plt.subplots(1, 3, figsize=(12, 4))
    plt.subplot(1, 3, 1)
    colors = matplotlib.colormaps.get_cmap('Reds')
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PLs'])[::sample_rate, 0], color=colors(0.9), label='LoPL', markersize=2)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL0s'])[::sample_rate, 0], 'o', fillstyle='none', color=colors(0.1), label='LoPL0', markersize=marker)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL1s'])[::sample_rate, 0], '+', color=colors(0.5), label='LoPL1', markersize=marker)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL2s'])[::sample_rate, 0], 'x', color=colors(0.7), label='LoPL2', markersize=marker)         
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Protection Level(m)')
    plt.ylim(1e-4, 3e2)
    plt.legend()
    plt.title('Longitudinal Protection Levels')

    plt.subplot(1, 3, 2)
    colors = matplotlib.colormaps.get_cmap('Blues')
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PLs'])[::sample_rate, 1], color=colors(0.9), label='LaPL', markersize=2)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL0s'])[::sample_rate, 1], 'o', fillstyle='none', color=colors(0.1), label='LaPL0', markersize=marker)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL1s'])[::sample_rate, 1], '+', color=colors(0.5), label='LaPL1', markersize=marker)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL2s'])[::sample_rate, 1], 'x', color=colors(0.7), label='LaPL2', markersize=marker)
    plt.xlabel('Timestamp(s)')
    plt.ylabel('Protection Level(m)')
    plt.ylim(1e-4, 3e2)
    plt.legend()
    plt.title('Lateral Protection Levels')

    plt.subplot(1, 3, 3)
    colors = matplotlib.colormaps.get_cmap('Greens')
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PLs'])[::sample_rate, 2], color=colors(0.9), label='VPL', markersize=2)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL0s'])[::sample_rate, 2], 'o', fillstyle='none', color=colors(0.1), label='VPL0', markersize=marker)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL1s'])[::sample_rate, 2], '+', color=colors(0.5), label='VPL1', markersize=marker)
    plt.semilogy(data['timestamp'][::sample_rate], np.array(data['PL2s'])[::sample_rate, 2], 'x', color=colors(0.7), label='VPL2', markersize=marker)

    plt.xlabel('Timestamp(s)')
    plt.ylabel('Protection Level(m)')
    plt.ylim(1e-4, 3e2)
    plt.legend()
    plt.title('Vertical Protection Levels')
    plt.show()
