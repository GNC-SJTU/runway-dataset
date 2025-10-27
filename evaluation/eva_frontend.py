"""
eva_frontend.py

This script processes detection and ground truth data from multiple(single) files and 
generates various plots to compare the detected lines hough coordination with the ground truth lines. 

Usage:
    python eva_frontend.py <file1> <file2> ...
Arguments:
    <file1> <file2> ... : Paths to the input files containing detection and ground truth data.
    No arguments: The script will use the default file paths.
Input File Format:
    The input files is the output of the "main_detect_gt.exe" program -> detect_and_truth.txt
    Each input file should contain lines of data with the following format:
    timestamp lineL_rho lineL_theta lineR_rho lineR_theta lineL_rho_gt lineL_theta_gt lineR_rho_gt lineR_theta_gt error_y error_z GT_position Cam_Estimated_position label
Output:
    The script generates the following plots:
    1. Detected vs Total Image Counts: A stacked bar chart showing the number of YOLOX detected runway and total images for each category. 
    2. Comparison of detected lines with ground truth lines for rho and theta values.
    3. Difference between detected and ground truth rho and theta values.
Example:
    python eva_frontend.py D:/Code/618/typical_result/detect_and_truth.txt
"""
import matplotlib.pyplot as plt
import numpy as np
import math
import sys

file_paths = sys.argv[1:]

print("Usage: python eva_frontend.py <file1> <file2> ...")

import cv2
config_path = '../config/config.yaml'
config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
data_folder_path = config.getNode('data_folder_path').string()
result_folder_path = config.getNode('result_folder_path').string()

if not file_paths:
    file_paths = [
        result_folder_path + '/res_cam.txt',
        # 'D:/Code/618/zqn/sunsky/mav0_solartime_9_sunsky_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/sunsky/mav0_solartime_10_sunsky_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/sunsky/mav0_solartime_14_sunsky_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/sunsky/mav0_solartime_18_sunsky_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/snow/mav0_solartime_9_snow_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/snow/mav0_solartime_14_snow_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/snow/mav0_solartime_18_snow_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/rain/mav0_solartime_14_rain_zqn_standard/detect_and_truth.txt',
        # 'D:/Code/618/zqn/rain/mav0_solartime_18_rain_zqn_standard/detect_and_truth.txt',
    ]

print("File paths to process:", file_paths)

#timestamp	lineL_rho	lineL_theta	lineR_rho	lineR_theta	lineL_rho_gt	lineL_theta_gt	lineR_rho_gt	lineR_theta_gt	error_y	error_z	GT_position	Cam_Estimated_position label	
GT_timestamp = []
L_rhos = []
L_thetas = []
R_rhos = []
R_thetas = []
gt_L_rhos = []
gt_L_thetas = []
gt_R_rhos = []
gt_R_thetas = []
U_rhos = []
U_thetas = []
gt_U_rhos = []
gt_U_thetas = []
pos_est = []
detect_nums = []
image_nums = []


for res_file in file_paths:
    detect_num = 0
    image_num = 0
    with open(res_file, 'r') as file:
        next(file)
        next(file)
        line = next(file)
        parts = line.split()
        initial_time = float(parts[0])

    with open(res_file, 'r') as file:
        next(file)  # Skip the header line
        for line in file:
            parts = line.split()
            gt_timestamp = float(parts[0]) - initial_time
            GT_timestamp.append(gt_timestamp)

            L_rhos.append(float(parts[1]))
            L_thetas.append(float(parts[2]))
            gt_L_rho = float(parts[3])
            gt_L_theta = float(parts[4])
            if gt_L_rho < 0:
                gt_L_rho = -gt_L_rho
            if gt_L_theta < - math.pi/2:
                gt_L_theta += math.pi
            gt_L_rhos.append(gt_L_rho)
            gt_L_thetas.append(gt_L_theta)

            R_rhos.append(float(parts[5]))
            R_thetas.append(float(parts[6]))
            gt_R_rho = float(parts[7])
            gt_x = float(parts[13])
            gt_R_theta = float(parts[8])
            if (gt_R_rho < 0) & (gt_x < 0):
                gt_R_rho = -gt_R_rho
            if gt_R_theta > math.pi/2:
                gt_R_theta -= math.pi
            gt_R_rhos.append(gt_R_rho)
            gt_R_thetas.append(gt_R_theta)

            if(gt_x < -228):
                U_rhos.append(abs(float(parts[9])))
                U_thetas.append(abs(float(parts[10])))
                gt_U_rho = float(parts[11])
                gt_U_theta = float(parts[12])
                if gt_U_rho < 0:
                    gt_U_rho = -gt_U_rho
                if gt_U_theta < - math.pi / 2:
                    gt_U_theta += math.pi
                gt_U_rhos.append(gt_U_rho)
                gt_U_thetas.append(gt_U_theta)

            pos_est.append(np.array([float(parts[13]), float(parts[14]), float(parts[15])]))
            if float(parts[16]) == 0 and float(parts[13]) < 50:
                detect_num  = detect_num + 1
            if(float(parts[13]) < 50):
                image_num  = image_num + 1
    detect_nums.append(detect_num)
    image_nums.append(image_num)
print("Detect nums:", detect_nums)
print("Image nums:", image_nums)

categories = ['Runway']
detect_values = np.array(detect_nums)
total_values = np.array(image_nums)
undetected_values = total_values - detect_values
plt.figure(figsize=(8, 6))
plt.bar(categories, detect_values, color='#1f77b4', edgecolor='black', label='Detected')  # Blue color for detected
plt.bar(categories, undetected_values, bottom=detect_values, color='#d3d3d3', edgecolor='black', label='Total Images')  # Light gray color for total
plt.title('Detected vs Total Image Counts', fontsize=16)
plt.xlabel('Category', fontsize=14)
plt.ylabel('Count', fontsize=14)

# Display value labels
for i in range(len(categories)):
    plt.text(i, detect_values[i] / 2, str(detect_values[i]), ha='center', va='center', color='white', fontsize=12)
    plt.text(i, detect_values[i] + undetected_values[i] +0.5, str(total_values[i]), ha='center', va='center', color='black', fontsize=12)

plt.legend()
plt.tight_layout()
plt.show()




maker = 0.5; 
plt.subplots_adjust(hspace=0.6)
plt.subplot(2, 1, 1)
plt.plot(GT_timestamp, L_rhos, 'x', color="red" ,label='$\\rho_L$', markersize=maker)
plt.plot(GT_timestamp, gt_L_rhos, '-', color="red",alpha = 0.3, label='$\\rho_L$ truth', markersize=maker)
plt.plot(GT_timestamp, R_rhos, 'o', color="blue", label='$\\rho_R$', markersize=maker)
plt.plot(GT_timestamp, gt_R_rhos, '-', color="blue",alpha =0.3, label='$\\rho_R$ truth', markersize=maker)
plt.plot(GT_timestamp[0:len(U_rhos)], U_rhos, 'x', color="green", label='$\\rho_U$', markersize=maker)
plt.plot(GT_timestamp[0:len(gt_U_rhos)], gt_U_rhos, '-', color="green",alpha = 0.3, label='$\\rho_U$ truth', markersize=maker)
plt.xlabel('Timestamp(s)')
plt.ylabel('$\\rho$ of lines($m$)')
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
plt.title(f'$\\rho$ of lines comparison with start time: {initial_time}')
plt.subplot(2, 1, 2)
plt.plot(GT_timestamp, L_thetas, 'x', color="red", label='$\\theta_L$', markersize=maker)
plt.plot(GT_timestamp, gt_L_thetas, '-', color="red",alpha = 0.3, label='$\\theta_L$ truth', markersize=maker)
plt.plot(GT_timestamp, R_thetas, 'o', color="blue", label='$\\theta_R$', markersize=maker)
plt.plot(GT_timestamp, gt_R_thetas, '-', color="blue",alpha = 0.3, label='$\\theta_R$ truth', markersize=maker)
plt.plot(GT_timestamp[0:len(U_thetas)], U_thetas, 'x', color="green", label='$\\theta_U$', markersize=maker)
plt.plot(GT_timestamp[0:len(gt_U_thetas)], gt_U_thetas, '-', color="green",alpha = 0.3, label='$\\theta_U$ truth', markersize=maker)
plt.xlabel('Timestamp(s)')
plt.ylabel('$\\theta$ of lines($rad$)')
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
plt.title('$\\theta$ of lines comparison')
plt.show()



plt.subplots_adjust(hspace=0.6)
plt.subplot(2, 1, 1)
plt.plot(np.array(GT_timestamp), np.array(L_rhos) - np.array(gt_L_rhos), 'x', color="red" ,label='$\Delta\\rho_L$', markersize=maker)
plt.plot(np.array(GT_timestamp), np.array(R_rhos) - np.array(gt_R_rhos), 'o', color="blue", label='$\Delta\\rho_R$', markersize=maker)
plt.plot(np.array(GT_timestamp[0:len(U_rhos)]), np.array(U_rhos) - np.array(gt_U_rhos), 'x', color="green", label='$\Delta\\rho_U$', markersize=maker)
plt.xlabel('Timestamp(s)')
plt.ylabel('$\Delta\\rho$ of lines($m$)')
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
plt.title(f'$\Delta\\rho$ of lines comparison with start time: {initial_time}')
plt.subplot(2, 1, 2)
plt.plot(np.array(GT_timestamp), np.array(L_thetas) - np.array(gt_L_thetas), 'x', color="red", label='$\Delta\\theta_L$', markersize=maker)
plt.plot(np.array(GT_timestamp), np.array(R_thetas) - np.array(gt_R_thetas), 'o', color="blue", label='$\Delta\\theta_R$', markersize=maker)
plt.plot(np.array(GT_timestamp[0:len(U_thetas)]), np.array(U_thetas) - np.array(gt_U_thetas), 'x', color="green", label='$\Delta\\theta_U$', markersize=maker)
plt.xlabel('Timestamp(s)')
plt.ylabel('$\Delta\\theta$ of lines($rad$)')
plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
plt.title('$\Delta\\theta$ of lines comparison')
plt.show()

