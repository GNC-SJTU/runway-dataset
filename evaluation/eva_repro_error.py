"""
eva_repro_error_real.py

This script processes reprojection error data and ground truth data, 
and generates various plots to analyze the reprojection errors over time.

Usage:
    python eva_repro_error_real.py <error_file>
Arguments:
    <error_file> : Path to the input file containing reprojection error data.
    No arguments: The script will use the default file paths.
Input File Format:
    The <error_file> is the output of the "main_error_gen.exe" program -> generated_error.txt
    The <error_file> should contain lines of data with the following format:
        timestamp line1_s line1_e line2_s line2_e line3_s line3_e pos_gt_x pos_gt_y pos_gt_z pos_est_x pos_est_y pos_est_z lambda pos_error_est_x pos_error_est_y pos_error_est_z pos_error_x pos_error_y pos_error_z delta_epsilon_est_1 delta_epsilon_est_2 delta_epsilon_est_3 delta_epsilon_est_4 delta_epsilon_est_5 delta_epsilon_est_6 epsilon_truth_1 epsilon_truth_2 epsilon_truth_3 epsilon_truth_4 epsilon_truth_5 epsilon_truth_6 pos_error_est_nolambda_x pos_error_est_nolambda_y pos_error_est_nolambda_z
Output:
    The script generates the following content:
    1. Detected vs Total Image Counts: A stacked bar chart showing the number of YOLOX detected runway and total images for each category. 
    2. STD of position error in X, Y, Z and reprojection error of lines over time
    3. Position Error (x, y, z) over Time
    4. Reprojection Error of Lines over Time
    5. Reprojection Error of Lines, Ground Truth z, position error over Time
    6. Relative Frequency Distribution of Reprojection Errors
    7. Lambda from Levenberg-Marquardt over Time
    8. Verify the delta X = -(J^T * J)^-1 * J^T * fvec
    9. Verify delta epsilon = fvec - J * (J^T * J)^-1 * J^T * fvec
    10. Gaussian Bound Analysis

Example:
    python eva_repro_error_real.py D:/Code/618/mav0_zspd/generated_error.txt
"""
import matplotlib.pyplot as plt
import numpy as np
import math
import sys

TIME_LINE_INVIALID = 30
REPROJECTION_ERROR_THRESHOLD = 10
force_zero_flag = True
plot_flag = True
num_lines = 3
gaussian_bound = True
file_paths = sys.argv[1:]

import cv2
config_path = '../config/config.yaml'
config = cv2.FileStorage(config_path, cv2.FILE_STORAGE_READ)
data_folder_path = config.getNode('data_folder_path').string()
result_folder_path = config.getNode('result_folder_path').string()

if not file_paths:
    file_paths = [
        result_folder_path + '/generated_error.txt',
        # 'G:/618/zspd-overbounding/mav0_zspd_cloudy_noon/generated_error.txt',
        # 'G:/618/zspd-overbounding/mav0_zspd_rainy_noon/generated_error.txt',
        # 'G:/618/zspd-overbounding/mav0_zspd_snow_noon/generated_error.txt',
        # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_dusk/generated_error.txt',
        # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_dusk_birds/generated_error.txt',
        # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_morning/generated_error.txt',
        # 'G:/618/zspd-overbounding/mav0_zspd_sunsky_noon/generated_error.txt',

    ]

print("File paths to process:", file_paths)


#timestamp	reprojection error of lines	GT_position	cam_position
timestamp = []
line1_s = []
line1_e = []
line2_s = []
line2_e = []
line3_s = []
line3_e = []
pos_gt = []
pos_est = []
lambda_est = []
pos_error = []
pos_error_est = []
delta_epsilon_est = []
epsilon_truth = []
pos_error_est_nolambda = []
detect_nums = []
image_nums = []
for res_file in file_paths:
    print("Processing file:", res_file)
    detect_num = 0
    image_num = 0
    with open(res_file, 'r') as file:
        line = file.readline()
        line = file.readline()
        parts = line.split()
        initial_time = float(parts[0])
    print("Initial time:", initial_time)
    with open(res_file, 'r') as file:
        next(file)  # Skip the header line
        for line in file:
            parts = line.split() 
            gt_timestamp = float(parts[0]) - initial_time
            timestamp.append(gt_timestamp)
            line1_s.append(float(parts[1]))
            line1_e.append(float(parts[2]))
            line2_s.append(float(parts[3]))
            line2_e.append(float(parts[4]))
            line3_s.append(float(parts[5]))
            line3_e.append(float(parts[6]))
            pos_gt.append([float(parts[7]), float(parts[8]), float(parts[9])])
            pos_est.append([float(parts[10]), float(parts[11]), float(parts[12])])
            lambda_est.append(float(parts[14]))
            pos_error_est.append([abs(float(parts[15])), abs(float(parts[16])), abs(float(parts[17]))])
            pos_error.append([(float(parts[18])), (float(parts[19])), (float(parts[20]))])
            delta_epsilon_est.append([abs(float(parts[21])), abs(float(parts[22])), abs(float(parts[23])), abs(float(parts[24])), abs(float(parts[25])), abs(float(parts[26]))])
            epsilon_truth.append([abs(float(parts[27])), abs(float(parts[28])), abs(float(parts[29])), abs(float(parts[30])), abs(float(parts[31])), abs(float(parts[32]))])
            pos_error_est_nolambda.append([abs(float(parts[33])), abs(float(parts[34])), abs(float(parts[35]))])
            if float(parts[13]) == 0 and float(parts[7]) < 50:
                detect_num  = detect_num + 1   
            if(float(parts[7]) < 50):
                image_num  = image_num + 1  


filtered_indices = [i for i, t in enumerate(timestamp) if t <= TIME_LINE_INVIALID]
filtered_timestamps = [timestamp[i] for i in filtered_indices]
line3_s= [line3_s[i] for i in filtered_indices]
line3_e = [line3_e[i] for i in filtered_indices]

## Part 1: Detected vs Total Image Counts
# categories = ['sunsky\ndusk', 'sunsky\nafternoon', 'sunsky\nnoon', 'sunsky\nmorning', 'snow\ndusk', 'snow\nnoon', 'snow\nmoring', 'rain\nnoon', 'rain\nmorning']
# detect_values = np.array(detect_nums)
# total_values = np.array(image_nums)

# # Calculate undetected values
# undetected_values = total_values - detect_values


# # Define colors for different weather conditions
# colors = ['#4c72b0', '#4c72b0', '#4c72b0', '#4c72b0',  # Soft blue for sunsky
#           '#dd8452', '#dd8452', '#dd8452',             # Soft orange for snow
#           '#55a868', '#55a868']                        # Soft green for rain

# # Create stacked bar chart
# plt.figure(figsize=(8, 6))
# bars1 = plt.bar(categories, detect_values, color=colors, edgecolor='black', label='Detected')
# bars2 = plt.bar(categories, undetected_values, bottom=detect_values, color='#d3d3d3', edgecolor='black', label='Total Images')

# # Add title and labels
# plt.title('Runway detected counts vs total image counts with $𝒙_{𝒕𝒓𝒖𝒕𝒉}$ < 50', fontsize=14)
# plt.xlabel('Dataset types', fontsize=14)
# plt.ylabel('Counts', fontsize=14)

# # Display value labels
# for i in range(len(categories)):
#     plt.text(i, detect_values[i] / 2, str(detect_values[i]), ha='center', va='center', color='white', fontsize=12)
#     plt.text(i, detect_values[i] + undetected_values[i] + 20, str(total_values[i]), ha='center', va='center', color='black', fontsize=12)

# # Add legend
# plt.legend()
# plt.ylim(0, 1700)

# # Show plot
# plt.tight_layout()
# plt.show()


## Part 2: STD of position error in X, Y, Z and reprojection error of lines over time
# The plot of the position error
interval = 2
std_x = []
std_y = []
std_z = []
intervals = []
start_time = timestamp[0]
end_time = timestamp[-1]
timestamp = np.array(timestamp)
pos_error = np.array(pos_error)
current_time = start_time
threshold_x = 15
threshold_y = 3
threshold_z = 1.5 #we find when the z position is bigger than 1.5, the measurement is not reliable


line1_s = np.array(line1_s)
line1_e = np.array(line1_e)
line2_s = np.array(line2_s)
line2_e = np.array(line2_e)
line3_s = np.array(line3_s)
line3_e = np.array(line3_e)
filtered_errors_1s = line1_s[np.abs(line1_s) <= REPROJECTION_ERROR_THRESHOLD]
filtered_errors_1e = line1_e[np.abs(line1_e) <= REPROJECTION_ERROR_THRESHOLD]
filtered_errors_2s = line2_s[np.abs(line2_s) <= REPROJECTION_ERROR_THRESHOLD]
filtered_errors_2e = line2_e[np.abs(line2_e) <= REPROJECTION_ERROR_THRESHOLD]
filtered_errors_3s = line3_s[np.abs(line3_s) <= REPROJECTION_ERROR_THRESHOLD]
filtered_errors_3e = line3_e[np.abs(line3_e) <= REPROJECTION_ERROR_THRESHOLD]

height_threshold = 1000
mask = (np.abs(np.array(pos_gt)[:,2]) <= height_threshold)
mask3 = mask[filtered_indices] 
std_1s = np.std(line1_s[(np.abs(line1_s) <= REPROJECTION_ERROR_THRESHOLD)])
std_1e = np.std(line1_e[(np.abs(line1_e) <= REPROJECTION_ERROR_THRESHOLD)])
std_2s = np.std(line2_s[(np.abs(line2_s) <= REPROJECTION_ERROR_THRESHOLD)])
std_2e = np.std(line2_e[(np.abs(line2_e) <= REPROJECTION_ERROR_THRESHOLD)])
std_3s = np.std(line3_s[(np.abs(line3_s) <= REPROJECTION_ERROR_THRESHOLD)])
std_3e = np.std(line3_e[(np.abs(line3_e) <= REPROJECTION_ERROR_THRESHOLD)])

print("Reprojection error threshold:", REPROJECTION_ERROR_THRESHOLD)
print("Error below height:", height_threshold)
print("Standard Deviation of reprojection error, simga_ure:")
print(std_1s, std_1e, std_2s, std_2e, std_3s, std_3e, sep=', ')

fault_prob_line1_s = (len(line1_s) - len(filtered_errors_1s) + 1/2) / len(line1_s) /30
fault_prob_line1_e = (len(line1_e) - len(filtered_errors_1e) + 1/2) / len(line1_e) /30
fault_prob_line2_s = (len(line2_s) - len(filtered_errors_2s) + 1/2) / len(line2_s) /30
fault_prob_line2_e = (len(line2_e) - len(filtered_errors_2e) + 1/2) / len(line2_e) /30
fault_prob_line3_s = (len(line3_s) - len(filtered_errors_3s) + 1/2) / len(line3_s) /30
fault_prob_line3_e = (len(line3_e) - len(filtered_errors_3e) + 1/2) / len(line3_e) /30
print("Fault probability of reprojection error:")
print(fault_prob_line1_s, fault_prob_line1_e, fault_prob_line2_s, fault_prob_line2_e, fault_prob_line3_s, fault_prob_line3_e, sep=', ')


# Part 3: Position Error (x, y, z) over Time
maker = 2;
plt.subplot(1,2,1)
plt.plot(timestamp, [x[0] for x in pos_error], 'x', color="#D55E00", label='$Error-x^R$', markersize=maker)
plt.plot(timestamp, [x[1] for x in pos_error], 'o', color="#0072B2", label='$Error-y^R$', markersize=maker)
plt.plot(timestamp, [x[2] for x in pos_error], 'x', color="#009E73", label='$Error-z^R$', markersize=maker)
plt.xlabel('Timestamp (s)', fontsize=12)
plt.ylabel('Position Error(m)', fontsize=12)
plt.ylim(-10, 10)
plt.title('Position error', fontsize=14)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()

plt.subplot(1,2,2)
plt.plot([x[0] for x in pos_gt], [x[0] for x in pos_error], 'x', color="#D55E00", label='$Error-x^R$', markersize=maker)
plt.plot([x[0] for x in pos_gt], [x[1] for x in pos_error], 'o', color="#0072B2", label='$Error-y^R$', markersize=maker)
plt.plot([x[0] for x in pos_gt], [x[2] for x in pos_error], 'x', color="#009E73", label='$Error-z^R$', markersize=maker)
plt.xlabel('Reference distance to runway(m)', fontsize=12)
plt.ylabel('Position Error(m)', fontsize=12)
plt.ylim(-10, 10)
plt.title('Position error over Reference Distance to Runway', fontsize=14)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()
plt.show()



## Part 4: Reprojection Error of Lines over Time
plt.figure()
maker = 2; 
plt.plot(timestamp, line1_s, 'x', color="#D55E00", label='$d^I_{(s,l_1)}$', markersize=maker)
plt.plot(timestamp, line1_e, 'o', color="#0072B2", label='$d^I_{(e,l_1)}$', markersize=maker)
plt.plot(timestamp, line2_s, 'x', color="#009E73", label='$d^I_{(s,l_2)}$', markersize=maker)
plt.plot(timestamp, line2_e, 'o', color="#000000", label='$d^I_{(e,l_2)}$', markersize=maker)
plt.plot(filtered_timestamps, line3_s, 'x', color="#E69F00", label='$d^I_{(s,l_3)}$', markersize=maker)
plt.plot(filtered_timestamps, line3_e, 'o', color="#CC79A7", label='$d^I_{(e,l_3)}$', markersize=maker)
plt.xlabel('Timestamp (s)', fontsize=12)
plt.ylabel('Reprojection error of lines', fontsize=12)
plt.ylim(-50, 50)
plt.title(f'$d^I_{{(s,l)}}$ and $d^I_{{(e,l)}}$ with start time: {initial_time}', fontsize=14)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()
plt.show()

## Part 5: Reprojection Error of Lines, Ground Truth z, position error over Time
maker = 2; 
plt.subplots_adjust(hspace=0.6)
plt.subplot(3, 1, 1)
plt.plot(timestamp, line1_s, 'x', color="#D55E00", label='$d^I_{(s,l_1)}$', markersize=maker)
plt.plot(timestamp, line1_e, 'o', color="#0072B2", label='$d^I_{(e,l_1)}$', markersize=maker)
plt.plot(timestamp, line2_s, 'x', color="#009E73", label='$d^I_{(s,l_2)}$', markersize=maker)
plt.plot(timestamp, line2_e, 'o', color="#000000", label='$d^I_{(e,l_2)}$', markersize=maker)
plt.plot(filtered_timestamps, line3_s, 'x', color="#E69F00", label='$d^I_{(s,l_3)}$', markersize=maker-1)
plt.plot(filtered_timestamps, line3_e, 'o', color="#CC79A7", label='$d^I_{(e,l_3)}$', markersize=maker-1)
plt.xlabel('Timestamp (s)', fontsize=12)
plt.ylabel('Reprojection error of lines', fontsize=12)
plt.ylim(-20, 20)
plt.title(f'$d^I_{{(s,l)}}$ and $d^I_{{(e,l)}}$ with start time: {initial_time}', fontsize=14)
plt.legend(bbox_to_anchor=(1.0001, 1), loc='upper left', fontsize=10)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.subplot(3, 1, 2)
plt.plot(timestamp, [x[2] for x in pos_gt], 'x', color="#009E73", label='$z^R$', markersize=maker)
plt.xlabel('Timestamp (s)', fontsize=12)
plt.ylabel('Position(m)', fontsize=12)
plt.ylim(-180, 0)
plt.title('Ground truth position', fontsize=14)
plt.legend(bbox_to_anchor=(1.0001, 1), loc='upper left', fontsize=10)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.subplot(3, 1, 3)
plt.plot(timestamp, [x[0] for x in pos_error], 'x', color="#D55E00", label='$\Delta x^R$', markersize=maker)
plt.plot(timestamp, [x[1] for x in pos_error], 'o', color="#0072B2", label='$\Delta y^R$', markersize=maker)
plt.plot(timestamp, [x[2] for x in pos_error], 'x', color="#009E73", label='$\Delta z^R$', markersize=maker)
plt.xlabel('Timestamp (s)', fontsize=12)
plt.ylabel('Position Error(m)', fontsize=12)
plt.ylim(-0.1, 60)
plt.title('Position error', fontsize=14)
plt.legend(bbox_to_anchor=(1.0001, 1), loc='upper left', fontsize=10)
plt.grid(True, linestyle='-', linewidth=0.5)
plt.show()

## Part 6: Relative Frequency Distribution of Reprojection Errors
def plot_relative_frequency(data, bins, label, color, alpha=0.5):
    counts, bin_edges = np.histogram(data, bins=bins)
    relative_freq = counts / len(data)
    plt.bar(bin_edges[:-1], relative_freq, width=np.diff(bin_edges), edgecolor=color, color=color, alpha=alpha, label=label)

binss = 80
plt.subplots(1, 3, figsize=(12, 4))
plt.subplot(1, 3, 1)
plot_relative_frequency(filtered_errors_1s, bins=binss, label='$d^I_{(s,l_1)}$', color='#8b5ab0')
plot_relative_frequency(filtered_errors_1e, bins=binss, label='$d^I_{(e,l_1)}$', color='#4e6fc3')
plt.xlabel('Reprojection error')
plt.ylabel('Relative frequency')
plt.yscale('log')  
plt.title('Relative frequency distribution\n of reprojection error of line 1')
plt.legend()
plt.grid(True, linestyle='--', linewidth=0.5)
plt.subplot(1, 3, 2)
plot_relative_frequency(filtered_errors_2s, bins=binss, label='$d^I_{(s,l_2)}$', color='#009e73')
plot_relative_frequency(filtered_errors_2e, bins=binss, label='$d^I_{(e,l_2)}$', color='#e2b659')
plt.xlabel('Reprojection error')
plt.ylabel('Relative frequency')
plt.yscale('log')
plt.title('Relative frequency distribution\n of reprojection error of line 2')
plt.legend()
plt.grid(True, linestyle='--', linewidth=0.5)
plt.subplot(1, 3, 3)
plot_relative_frequency(filtered_errors_3s, bins=binss, label='$d^I_{(s,l_3)}$', color='#c34a36')
plot_relative_frequency(filtered_errors_3e, bins=binss, label='$d^I_{(e,l_3)}$', color='#b0a8b9')
plt.xlabel('Reprojection error')
plt.ylabel('Relative frequency')
plt.yscale('log')
plt.title('Relative frequency distribution\n of reprojection error of line 3')
plt.legend()
plt.grid(True, linestyle='--', linewidth=0.5)
plt.show()



# ## Part 7: Lambda from Levenberg-Marquardt over Time
# plt.figure()
# plt.plot(timestamp, lambda_est, 'x', color="#009E73", label='$\\lambda$', markersize=maker)
# plt.yscale('log')
# plt.xlabel('Timestamp (s)', fontsize=12)
# plt.ylabel('$\\lambda$', fontsize=12)
# plt.title('$\\lambda$ from Levenberg-Marquardt', fontsize=14)
# plt.grid(True, linestyle='--', linewidth=0.5)
# plt.legend()
# plt.show()

# ## Part 8: Verify the delta X = -(J^T * J)^-1 * J^T * fvec
# # verify the delta X = -(J^T * J)^-1 * J^T * fvec
# fig, axs = plt.subplots(3, 1, figsize=(10, 15))
# sample_interval = 5
# axs[0].plot(timestamp[::sample_interval], np.abs([x[0] for x in pos_error])[::sample_interval], 'x', color="#D55E00", linestyle='-', label='$\\delta X_{x^R,truth}$', markersize=maker)
# axs[0].plot(timestamp[::sample_interval], np.abs( [x[0] for x in pos_error_est_nolambda])[::sample_interval], 'o', color="#0072B2", linestyle='--', label='$\\delta X_{x^R,est}$', markersize=maker)
# axs[0].set_xlabel('Timestamp (s)', fontsize=12)
# axs[0].set_ylabel('Position Error (m)', fontsize=12)
# axs[0].set_ylim(0.1, 1e5)
# axs[0].set_yscale('log')
# axs[0].set_title('Position Error in X', fontsize=14)
# axs[0].grid(True, linestyle='--', linewidth=0.5)
# axs[0].legend()
# axs[1].plot(timestamp[::sample_interval], np.abs([x[1] for x in pos_error])[::sample_interval], 'x', color="#009E73", linestyle='-', label='$\\delta X_{y^R,truth}$', markersize=maker)
# axs[1].plot(timestamp[::sample_interval], np.abs([x[1] for x in pos_error_est_nolambda])[::sample_interval], 'o', color="#000000", linestyle='--', label='$\\delta X_{y^R,est}$', markersize=maker)
# axs[1].set_xlabel('Timestamp (s)', fontsize=12)
# axs[1].set_ylabel('Position Error (m)', fontsize=12)
# axs[1].set_ylim(0.01, 50)
# axs[1].set_yscale('log')
# axs[1].set_title('Position Error in Y', fontsize=14)
# axs[1].grid(True, linestyle='--', linewidth=0.5)
# axs[1].legend()
# axs[2].plot(timestamp[::sample_interval], np.abs([x[2] for x in pos_error])[::sample_interval], 'x', color="#E69F00", linestyle='-', label='$\\delta X_{z^R,truth}$', markersize=maker)
# axs[2].plot(timestamp[::sample_interval], np.abs([x[2] for x in pos_error_est_nolambda])[::sample_interval], 'o', color="#CC79A7", linestyle='--', label='$\\delta X_{z^R,est}$', markersize=maker)
# axs[2].set_xlabel('Timestamp (s)', fontsize=12)
# axs[2].set_ylabel('Position Error (m)', fontsize=12)
# axs[2].set_ylim(0.01, 50)
# axs[2].set_yscale('log')
# axs[2].set_title('Position Error in Z', fontsize=14)
# axs[2].grid(True, linestyle='--', linewidth=0.5)
# axs[2].legend()
# plt.tight_layout()
# plt.show()

# ## Part 9: Verify delta epsilon = fvec - J * (J^T * J)^-1 * J^T * fvec
# # delta epsilon = fvec - J * (J^T * J)^-1 * J^T * fvec
# fig, axs = plt.subplots(3, 2, figsize=(15, 15))
# sample_interval = 5
# axs[0, 0].plot(timestamp[::sample_interval], [x[0] for x in epsilon_truth][::sample_interval], 'x', color="#D55E00", linestyle='-', label='$\\varepsilon_{s,l_{1},truth}$', markersize=maker)
# axs[0, 0].plot(timestamp[::sample_interval], [x[0] for x in delta_epsilon_est][::sample_interval], 'o', color="#0072B2", linestyle='--', label='$\\delta \\varepsilon_{s,l_{1},est}$', markersize=maker)
# axs[0, 0].set_xlabel('Timestamp (s)', fontsize=12)
# axs[0, 0].set_ylabel('Reprojection Error', fontsize=12)
# axs[0, 0].set_ylim(1e-3, 50)
# axs[0, 0].set_yscale('log')
# axs[0, 0].set_title('Reprojection error of start point and line 1', fontsize=14)
# axs[0, 0].grid(True, linestyle='--', linewidth=0.5)
# axs[0, 0].legend()
# axs[0, 1].plot(timestamp[::sample_interval], [x[1] for x in epsilon_truth][::sample_interval], 'x', color="#D55E00", linestyle='-', label='$\\varepsilon_{e,l_{1},truth}$', markersize=maker)
# axs[0, 1].plot(timestamp[::sample_interval], [x[1] for x in delta_epsilon_est][::sample_interval], 'o', color="#0072B2", linestyle='--', label='$\\delta \\varepsilon_{e,l_{1},est}$', markersize=maker)
# axs[0, 1].set_xlabel('Timestamp (s)', fontsize=12)
# axs[0, 1].set_ylabel('Reprojection Error', fontsize=12)
# axs[0, 1].set_ylim(1e-3, 50)
# axs[0, 1].set_yscale('log')
# axs[0, 1].set_title('Reprojection error of end point and line 1', fontsize=14)
# axs[0, 1].grid(True, linestyle='--', linewidth=0.5)
# axs[0, 1].legend()
# axs[1, 0].plot(timestamp[::sample_interval], [x[2] for x in epsilon_truth][::sample_interval], 'x', color="#009E73", linestyle='-', label='$\\varepsilon_{s,l_{2},truth}$', markersize=maker)
# axs[1, 0].plot(timestamp[::sample_interval], [x[2] for x in delta_epsilon_est][::sample_interval], 'o', color="#000000", linestyle='--', label='$\\delta \\varepsilon_{s,l_{2},est}$', markersize=maker)
# axs[1, 0].set_xlabel('Timestamp (s)', fontsize=12)
# axs[1, 0].set_ylabel('Reprojection Error', fontsize=12)
# axs[1, 0].set_ylim(1e-3, 50)
# axs[1, 0].set_yscale('log')
# axs[1, 0].set_title('Reprojection error of start point and line 2', fontsize=14)
# axs[1, 0].grid(True, linestyle='--', linewidth=0.5)
# axs[1, 0].legend()
# axs[1, 1].plot(timestamp[::sample_interval], [x[3] for x in epsilon_truth][::sample_interval], 'x', color="#009E73", linestyle='-', label='$\\varepsilon_{e,l_{2},truth}$', markersize=maker)
# axs[1, 1].plot(timestamp[::sample_interval], [x[3] for x in delta_epsilon_est][::sample_interval], 'o', color="#000000", linestyle='--', label='$\\delta \\varepsilon_{e,l_{2},est}$', markersize=maker)
# axs[1, 1].set_xlabel('Timestamp (s)', fontsize=12)
# axs[1, 1].set_ylabel('Reprojection Error', fontsize=12)
# axs[1, 1].set_ylim(1e-3, 50)
# axs[1, 1].set_yscale('log')
# axs[1, 1].set_title('Reprojection error of end point and line 2', fontsize=14)
# axs[1, 1].grid(True, linestyle='--', linewidth=0.5)
# axs[1, 1].legend()
# axs[2, 0].plot(timestamp[::sample_interval], [x[4] for x in epsilon_truth][::sample_interval], 'x', color="#E69F00", linestyle='-', label='$\\varepsilon_{s,l_{3},truth}$', markersize=maker)
# axs[2, 0].plot(timestamp[::sample_interval], [x[4] for x in delta_epsilon_est][::sample_interval], 'o', color="#CC79A7", linestyle='--', label='$\\delta \\varepsilon_{s,l_{3},est}$', markersize=maker)
# axs[2, 0].set_xlabel('Timestamp (s)', fontsize=12)
# axs[2, 0].set_ylabel('Reprojection Error', fontsize=12)
# axs[2, 0].set_ylim(1e-3, 50)
# axs[2, 0].set_yscale('log')
# axs[2, 0].set_title('Reprojection error of start point and line 3', fontsize=14)
# axs[2, 0].grid(True, linestyle='--', linewidth=0.5)
# axs[2, 0].legend()
# axs[2, 1].plot(timestamp[::sample_interval], [x[5] for x in epsilon_truth][::sample_interval], 'x', color="#E69F00", linestyle='-', label='$\\varepsilon_{e,l_{3},truth}$', markersize=maker)
# axs[2, 1].plot(timestamp[::sample_interval], [x[5] for x in delta_epsilon_est][::sample_interval], 'o', color="#CC79A7", linestyle='--', label='$\\delta \\varepsilon_{e,l_{3},est}$', markersize=maker)
# axs[2, 1].set_xlabel('Timestamp (s)', fontsize=12)
# axs[2, 1].set_ylabel('Reprojection Error', fontsize=12)
# axs[2, 1].set_ylim(1e-3, 50)
# axs[2, 1].set_yscale('log')
# axs[2, 1].set_title('Reprojection error of end point and line 3', fontsize=14)
# axs[2, 1].grid(True, linestyle='--', linewidth=0.5)
# axs[2, 1].legend()

# plt.tight_layout()
# plt.show()


filtered_errors_1s = np.where(line1_s > REPROJECTION_ERROR_THRESHOLD, np.inf, 
                   np.where(line1_s < -REPROJECTION_ERROR_THRESHOLD, -np.inf, line1_s))
filtered_errors_1e = np.where(line1_e > REPROJECTION_ERROR_THRESHOLD, np.inf, 
                     np.where(line1_e < -REPROJECTION_ERROR_THRESHOLD, -np.inf, line1_e))
filtered_errors_2s = np.where(line2_s > REPROJECTION_ERROR_THRESHOLD, np.inf,
                     np.where(line2_s < -REPROJECTION_ERROR_THRESHOLD, -np.inf, line2_s))
filtered_errors_2e = np.where(line2_e > REPROJECTION_ERROR_THRESHOLD, np.inf,
                        np.where(line2_e < -REPROJECTION_ERROR_THRESHOLD, -np.inf, line2_e))
filtered_errors_3s = np.where(line3_s > REPROJECTION_ERROR_THRESHOLD, np.inf,
                        np.where(line3_s < -REPROJECTION_ERROR_THRESHOLD, -np.inf, line3_s))
filtered_errors_3e = np.where(line3_e > REPROJECTION_ERROR_THRESHOLD, np.inf,
                        np.where(line3_e < -REPROJECTION_ERROR_THRESHOLD, -np.inf, line3_e))


## Part 10: Gaussian Bound Analysis
if(gaussian_bound):
    import importlib
    import fcdf_overbounding as fcdf_overbounding
    importlib.reload(fcdf_overbounding)
    from fcdf_overbounding import fcdf_overbounding

    # import paired_overbounding as paired_overbounding
    # importlib.reload(paired_overbounding)
    # from paired_overbounding import paired_overbounding


    data =  filtered_errors_1s
    dataname = '$d^I_{(s,l_1)}$ error'
    # output = paired_overbounding(data, dataname, 0, 0, 0, 1, 0, 0, 0)
    output_1s = fcdf_overbounding(data, dataname, force_zero_flag, plot_flag)
    data =  filtered_errors_1e
    dataname = '$d^I_{(e,l_1)}$ error'
    output_1e = fcdf_overbounding(data, dataname, force_zero_flag, plot_flag)
    data =  filtered_errors_2s
    dataname = '$d^I_{(s,l_2)}$ error'
    output_2s = fcdf_overbounding(data, dataname, force_zero_flag, plot_flag)
    data =  filtered_errors_2e
    dataname = '$d^I_{(e,l_2)}$ error'
    output_2e = fcdf_overbounding(data, dataname, force_zero_flag, plot_flag)
    data =  filtered_errors_3s
    dataname = '$d^I_{(s,l_3)}$ error'
    output_3s = fcdf_overbounding(data, dataname, force_zero_flag, plot_flag)
    data =  filtered_errors_3e
    dataname = '$d^I_{(e,l_3)}$ error'
    output_3e = fcdf_overbounding(data, dataname, force_zero_flag, plot_flag)
    print("Sigma URA:")
    print("%.3f, %.3f, %.3f, %.3f, %.3f, %.3f" % (output_1s[0], output_1e[0], output_2s[0], output_2e[0], output_3s[0], output_3e[0]))
    print("bnom:")
    print("%.3f, %.3f, %.3f, %.3f, %.3f, %.3f" % (output_1s[1], output_1e[1], output_2s[1], output_2e[1], output_3s[1], output_3e[1]))