import matplotlib.pyplot as plt
import numpy as np
import math
import sys
import cv2

fault_threshold =10
gaussian_bound = True

file_paths = sys.argv[1:]
if not file_paths:
    file_paths = [
        'G:/ASL-Datasets/618_real_20240410-1/detect.txt',
        'G:/ASL-Datasets/618_real_20240410-3/detect.txt',
        'G:/ASL-Datasets/618_real_20240410-4/detect.txt',
        'G:/ASL-Datasets/618_real_20240410-5/detect.txt',
        'G:/ASL-Datasets/618_real_20240410-7/detect.txt',
    ]

points_prior_dict = {
    'G:/ASL-Datasets/618_real_20240410-1/detect.txt': {
        'L': np.array([[904, 406, 1], [818, 734, 1]]),
        'R': np.array([[1002, 732, 1], [933, 406, 1]]),
        'B': np.array([[831, 674, 1], [992, 674, 1]])
    },
    'G:/ASL-Datasets/618_real_20240410-3/detect.txt': {
        'L': np.array([[933, 300, 1], [810, 764, 1]]),
        'R': np.array([[1072, 762, 1], [979, 300, 1]]),
        'B': np.array([[828, 682, 1], [1058, 682, 1]])
    },
    'G:/ASL-Datasets/618_real_20240410-4/detect.txt': {
        'L': np.array([[759, 251, 1], [543, 1013, 1]]),
        'R': np.array([[985, 1004, 1], [831, 253, 1]]),
        'B': np.array([[574, 876, 1], [960, 871, 1]])
    },
    'G:/ASL-Datasets/618_real_20240410-5/detect.txt': {
        'L': np.array([[1163, 51, 1], [913, 1011, 1]]),
        'R': np.array([[1485, 1008, 1], [1285, 52, 1]]),
        'B': np.array([[0, 0, 1], [0, 0, 1]])
    },
    'G:/ASL-Datasets/618_real_20240410-7/detect.txt': {
        'L': np.array([[915, 363, 1], [826, 714, 1]]),
        'R': np.array([[1023, 709, 1], [947, 364, 1]]),
        'B': np.array([[839, 651, 1], [1012, 649, 1]])
    }
}

print("File paths to process:", file_paths)


# image = cv2.imread('g:/ASL-Datasets/618_real_20240410-5/mav0/cam0/data/253.png')
# for point in L_points_prior:
#     cv2.circle(image, (point[0], point[1]), 5, (0, 0, 255), -1)  # 红色点
# for point in R_points_prior:
#     cv2.circle(image, (point[0], point[1]), 5, (0, 255, 0), -1)  # 绿色点
# for point in B_points_prior:
#     cv2.circle(image, (point[0], point[1]), 5, (255, 0, 0), -1)  # 蓝色点
# cv2.imshow('Image with Points', image)
# cv2.waitKey(0)

# timestamp	lineL_rho	lineL_theta	lineR_rho	lineR_theta	lineL_rho_gt	lineL_theta_gt	lineR_rho_gt	lineR_theta_gt	error_y	error_z	GT_position	Cam_Estimated_position label	
timestamp = []
L_rhos = []
L_thetas = []
R_rhos = []
R_thetas = []
B_rhos = []
B_thetas = []
line1_s = []
line1_e = []
line2_s = []
line2_e = []
line3_s = []
line3_e = []

for res_file in file_paths:
    detect_num = 0
    image_num = 0
    L_lines_detect = []
    R_lines_detect = []
    B_lines_detect = []
    points_prior = points_prior_dict[res_file]
    L_points_prior = points_prior['L']
    R_points_prior = points_prior['R']
    B_points_prior = points_prior['B']
    with open(res_file, 'r') as file:
        line = file.readline()
        line = file.readline()
        parts = line.split()
        initial_time = float(parts[0])

        next(file)  # Skip the header line
        for line in file:
            parts = line.split()
            timestamp.append(float(parts[0]) - initial_time)
            L_rhos.append(float(parts[1]))
            L_thetas.append(float(parts[2]))
            R_rhos.append(float(parts[3]))
            R_thetas.append(float(parts[4]))
            B_rhos.append(abs(float(parts[5])))
            B_thetas.append(abs(float(parts[6])))
            L_lines_detect = ([math.cos(float(parts[2])), math.sin(float(parts[2])), -float(parts[1])])
            R_lines_detect = ([math.cos(float(parts[4])), math.sin(float(parts[4])), -float(parts[3])])
            B_lines_detect = ([math.cos(float(parts[6])), math.sin(float(parts[6])), -float(parts[5])])

            L_lines_detect = np.array(L_lines_detect)
            R_lines_detect = np.array(R_lines_detect)
            B_lines_detect = np.array(B_lines_detect)

            line1_s.append(L_lines_detect.dot(L_points_prior[0]))
            line1_e.append(L_lines_detect.dot(L_points_prior[1]))
            line2_s.append(R_lines_detect.dot(R_points_prior[0]))
            line2_e.append(R_lines_detect.dot(R_points_prior[1]))
            line3_s.append(B_lines_detect.dot(B_points_prior[0]))
            line3_e.append(B_lines_detect.dot(B_points_prior[1]))



maker = 0.5
plt.subplots_adjust(hspace=0.6)
plt.subplot(2, 1, 1)
plt.plot(timestamp, L_rhos, 'x', color="red", label='$\\rho_L$', markersize=maker)
plt.plot(timestamp, R_rhos, 'o', color="blue", label='$\\rho_R$', markersize=maker)
plt.plot(timestamp, B_rhos, '+', color="green", label='$\\rho_B$', markersize=maker)
plt.xlabel('Count')
plt.ylabel('$\\rho$ of lines')
plt.legend()
plt.title(f'$\\rho$ of detected lines in virtual experiment')
plt.subplot(2, 1, 2)
plt.plot(timestamp, L_thetas, 'x', color="red", label='$\\theta_L$', markersize=maker)
plt.plot(timestamp, R_thetas, 'o', color="blue", label='$\\theta_R$', markersize=maker)
plt.plot(timestamp, B_thetas, '+', color="green", label='$\\theta_B$', markersize=maker)
plt.xlabel('Count')
plt.ylabel('$\\theta$ of lines')
plt.legend()
plt.title(f'$\\theta$ of detected lines in virtual experiment')
# plt.show()



plt.figure()
maker = 2; 
plt.plot(timestamp, line1_s, 'x', color="#D55E00", label='$d^I_{(s,l_1)}$', markersize=maker)
plt.plot(timestamp, line1_e, 'o', color="#0072B2", label='$d^I_{(e,l_1)}$', markersize=maker)
plt.plot(timestamp, line2_s, 'x', color="#009E73", label='$d^I_{(s,l_2)}$', markersize=maker)
plt.plot(timestamp, line2_e, 'o', color="#000000", label='$d^I_{(e,l_2)}$', markersize=maker)
# plt.plot(timestamp, line3_s, 'x', color="#E69F00", label='$d^I_{(s,l_3)}$', markersize=maker)
# plt.plot(timestamp, line3_e, 'o', color="#CC79A7", label='$d^I_{(e,l_3)}$', markersize=maker)
plt.xlabel('Count', fontsize=12)
plt.ylabel('Reprojection error of lines', fontsize=12)
plt.ylim(-40, 40)
plt.title(f'$d^I_{{(s,l)}}$ and $d^I_{{(e,l)}}$ in virtual experiment', fontsize=14)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()
# plt.show()





line1_s_raw = line1_s
line1_e_raw = line1_e
line2_s_raw = line2_s
line2_e_raw = line2_e
line3_s_raw = line3_s
line3_e_raw = line3_e

line1_s = np.array(line1_s_raw)
line1_e = np.array(line1_e_raw)
line2_s = np.array(line2_s_raw)
line2_e = np.array(line2_e_raw)
line3_s = np.array(line3_s_raw)
line3_e = np.array(line3_e_raw)

fault_count_line1_s = np.sum(abs(line1_s) >= fault_threshold)
fault_count_line1_e = np.sum(abs(line1_e) >= fault_threshold)
fault_count_line2_s = np.sum(abs(line2_s) >= fault_threshold)
fault_count_line2_e = np.sum(abs(line2_e) >= fault_threshold)
fault_count_line3_s = np.sum(abs(line3_s) >= fault_threshold)
fault_count_line3_e = np.sum(abs(line3_e) >= fault_threshold)


print("Fault probabilities:")
print(f"line1_s: {fault_count_line1_s/len(timestamp):.2%}")
print(f"line1_e: {fault_count_line1_e/len(timestamp):.2%}")
print(f"line2_s: {fault_count_line2_s/len(timestamp):.2%}")
print(f"line2_e: {fault_count_line2_e/len(timestamp):.2%}")
print(f"line3_s: {fault_count_line3_s/len(timestamp):.2%}")
print(f"line3_e: {fault_count_line3_e/len(timestamp):.2%}")
all_fault_count = fault_count_line1_s + fault_count_line1_e + fault_count_line2_s + fault_count_line2_e + fault_count_line3_s + fault_count_line3_e
print(f"P_pr: {fault_count_line1_s / all_fault_count:.4f}, "
      f"{fault_count_line1_e / all_fault_count:.4f}, "
      f"{fault_count_line2_s / all_fault_count:.4f}, "
      f"{fault_count_line2_e / all_fault_count:.4f}, "
      f"{fault_count_line3_s / all_fault_count:.4f}, "
      f"{fault_count_line3_e / all_fault_count:.4f}")




mask = (abs(line1_s) < fault_threshold) & (abs(line1_e) < fault_threshold) & (abs(line2_s) < fault_threshold) & (abs(line2_e) < fault_threshold)
line1_s = line1_s[mask]
line1_e = line1_e[mask]
line2_s = line2_s[mask]
line2_e = line2_e[mask]
mask2 = (abs(line3_s) < fault_threshold) & (abs(line3_e) < fault_threshold)
line3_s = line3_s[mask2]
line3_e = line3_e[mask2]


# Calculate the standard deviation for the reprojection errors
line1_s_std = np.std(line1_s)
line1_e_std = np.std(line1_e)
line2_s_std = np.std(line2_s)
line2_e_std = np.std(line2_e)
line3_s_std = np.std(line3_s)
line3_e_std = np.std(line3_e)

print("Standard deviation of the reprojection errors:")
print(f"line1_s: {line1_s_std}")
print(f"line1_e: {line1_e_std}")
print(f"line2_s: {line2_s_std}")
print(f"line2_e: {line2_e_std}")
print(f"line3_s: {line3_s_std}")
print(f"line3_e: {line3_e_std}")


# def plot_relative_frequency(data, bins, label, color, alpha=0.5):
#     counts, bin_edges = np.histogram(data, bins=bins)
#     relative_freq = counts / len(data)
#     plt.bar(bin_edges[:-1], relative_freq, width=np.diff(bin_edges), edgecolor=color, color=color, alpha=alpha, label=label)
#     # plt.step(bin_centers, relative_freq, where='mid', color=color, label=label)

# delta_bin = 60
# plt.figure()
# plot_relative_frequency(line1_s, bins=delta_bin, label='$d^I_{(s,l_1)}$', color='red')
# plot_relative_frequency(line1_e, bins=delta_bin, label='$d^I_{(e,l_1)}$', color='blue')
# plot_relative_frequency(line2_s, bins=delta_bin, label='$d^I_{(s,l_2)}$', color='green')
# plot_relative_frequency(line2_e, bins=delta_bin, label='$d^I_{(e,l_2)}$', color='black')
# # plot_relative_frequency(line3_s, bins=delta_bin, label='$d^I_{(s,l_3)}$', color='orange')
# # plot_relative_frequency(line3_e, bins=delta_bin, label='$d^I_{(e,l_3)}$', color='purple')
# plt.xlabel('Reprojection error')
# plt.ylabel('Relative frequency')
# plt.yscale('log')  
# plt.title('Relative frequency distribution of reprojection errors')
# plt.legend(bbox_to_anchor=(1.0001, 1), loc='upper left')
# plt.show()



if(gaussian_bound):
    threshold = np.arange(fault_threshold + 0, fault_threshold + 40, 0.1)
    bias_vec_1_s, bias_vec_1_e = [], []
    bias_vec_2_s, bias_vec_2_e = [], []
    bias_vec_3_s, bias_vec_3_e = [], []
    ob_sigma_vec_1_s, ob_sigma_vec_1_e = [], []
    ob_sigma_vec_2_s, ob_sigma_vec_2_e = [], []
    ob_sigma_vec_3_s, ob_sigma_vec_3_e = [], []
    line1_s_raw = np.array(line1_s_raw)
    line1_e_raw = np.array(line1_e_raw)
    line2_s_raw = np.array(line2_s_raw)
    line2_e_raw = np.array(line2_e_raw)
    line3_s_raw = np.array(line3_s_raw)
    line3_e_raw = np.array(line3_e_raw)
    sys.path.append('..')
    import importlib
    import evaluation.paired_overbounding as paired_overbounding
    importlib.reload(paired_overbounding)
    from evaluation.paired_overbounding import paired_overbounding
    import csv

    output_file = './output.csv'

  
    with open(output_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Threshold', 'bias_1_s', 'sigma_1_s', 'bias_1_e', 'sigma_1_e', 'bias_2_s', 'sigma_2_s', 'bias_2_e', 'sigma_2_e', 'bias_3_s', 'sigma_3_s', 'bias_3_e', 'sigma_3_e'])
        for t in threshold:
            print("Threshold = ", t)
            # mask = (abs(line1_s_raw) < t) & (abs(line1_e_raw) < t) & (abs(line2_s_raw) < t) & (abs(line2_e_raw) < t)
            # line1_s = line1_s_raw[mask]
            # line1_e = line1_e_raw[mask]
            # line2_s = line2_s_raw[mask]
            # line2_e = line2_e_raw[mask]
            # mask2 = (abs(line3_s_raw) < t) & (abs(line3_e_raw) < t)
            # line3_s = line3_s_raw[mask2]
            # line3_e = line3_e_raw[mask2]

            line1_s = np.where(np.abs(line1_s_raw) >= t, np.sign(line1_s_raw) * 999, line1_s_raw)
            line1_e = np.where(np.abs(line1_e_raw) >= t, np.sign(line1_e_raw) * 999, line1_e_raw)
            line2_s = np.where(np.abs(line2_s_raw) >= t, np.sign(line2_s_raw) * 999, line2_s_raw)
            line2_e = np.where(np.abs(line2_e_raw) >= t, np.sign(line2_e_raw) * 999, line2_e_raw)
            line3_s = np.where(np.abs(line3_s_raw) >= t, np.sign(line3_s_raw) * 999, line3_s_raw)
            line3_e = np.where(np.abs(line3_e_raw) >= t, np.sign(line3_e_raw) * 999, line3_e_raw)

            
            data =  line1_s
            dataname = '$d^I_{(s,l_1)}$ error'
            output = paired_overbounding(data, dataname, 0, 0, 0, 1, 0, 0, 0)
            bias_vec_1_s.append(output[0])
            ob_sigma_vec_1_s.append(output[1])

            data =  line1_e
            dataname = '$d^I_{(e,l_1)}$ error'
            output = paired_overbounding(data, dataname, 0, 0, 0, 1, 0, 0, 0)
            bias_vec_1_e.append(output[0])
            ob_sigma_vec_1_e.append(output[1])
            data =  line2_s
            dataname = '$d^I_{(s,l_2)}$ error'
            output = paired_overbounding(data, dataname, 0, 0, 0, 1, 0, 0, 0)
            bias_vec_2_s.append(output[0])
            ob_sigma_vec_2_s.append(output[1])
            data =  line2_e
            dataname = '$d^I_{(e,l_2)}$ error'
            output = paired_overbounding(data, dataname, 0, 0, 0, 1, 0, 0, 0)
            bias_vec_2_e.append(output[0])
            ob_sigma_vec_2_e.append(output[1])
            data =  line3_s
            dataname = '$d^I_{(s,l_3)}$ error'
            output = paired_overbounding(data, dataname, 0, 0, 0, 1, 0, 0, 0)
            bias_vec_3_s.append(output[0])
            ob_sigma_vec_3_s.append(output[1])
            data =  line3_e
            dataname = '$d^I_{(e,l_3)}$ error'
            output = paired_overbounding(data, dataname, 0, 0, 0, 1, 0, 0, 0)
            ob_sigma_vec_3_e.append(output[1])

            writer.writerow([t, bias_vec_1_s[-1], ob_sigma_vec_1_s[-1], bias_vec_1_e[-1], ob_sigma_vec_1_e[-1], bias_vec_2_s[-1], ob_sigma_vec_2_s[-1], bias_vec_2_e[-1], ob_sigma_vec_2_e[-1], bias_vec_3_s[-1], ob_sigma_vec_3_s[-1], bias_vec_3_e[-1], ob_sigma_vec_3_e[-1]])


import pandas as pd

# 读取 CSV 文件
data = pd.read_csv('./threshold_sigma_bias.csv')

# 提取阈值列
thresholds = data['Threshold']

# 初始化故障概率列表
fault_probabilities = {
    'fault_prob_line1_s': [],
    'fault_prob_line1_e': [],
    'fault_prob_line2_s': [],
    'fault_prob_line2_e': [],
    'fault_prob_line3_s': [],
    'fault_prob_line3_e': []
}
line1_s_raw = np.array(line1_s_raw)
line1_e_raw = np.array(line1_e_raw)
line2_s_raw = np.array(line2_s_raw)
line2_e_raw = np.array(line2_e_raw)
line3_s_raw = np.array(line3_s_raw)
line3_e_raw = np.array(line3_e_raw)
# 遍历每个阈值 t
for t in thresholds:
    mask = (abs(line1_s_raw) < t) & (abs(line1_e_raw) < t) & (abs(line2_s_raw) < t) & (abs(line2_e_raw) < t)
    line1_s = line1_s_raw[mask]
    line1_e = line1_e_raw[mask]
    line2_s = line2_s_raw[mask]
    line2_e = line2_e_raw[mask]
    mask2 = (abs(line3_s_raw) < t) & (abs(line3_e_raw) < t)
    line3_s = line3_s_raw[mask2]
    line3_e = line3_e_raw[mask2]

    # 计算故障概率
    fault_prob_line1_s = ( len(timestamp) - len(line1_s)) / len(timestamp)
    fault_prob_line1_e = ( len(timestamp) - len(line1_e)) / len(timestamp)
    fault_prob_line2_s = ( len(timestamp) - len(line2_s)) / len(timestamp)
    fault_prob_line2_e = ( len(timestamp) - len(line2_e)) / len(timestamp)
    fault_prob_line3_s = ( len(timestamp) - len(line3_s)) / len(timestamp)
    fault_prob_line3_e = ( len(timestamp) - len(line3_e)) / len(timestamp)

    # 添加到故障概率列表
    fault_probabilities['fault_prob_line1_s'].append(fault_prob_line1_s)
    fault_probabilities['fault_prob_line1_e'].append(fault_prob_line1_e)
    fault_probabilities['fault_prob_line2_s'].append(fault_prob_line2_s)
    fault_probabilities['fault_prob_line2_e'].append(fault_prob_line2_e)
    fault_probabilities['fault_prob_line3_s'].append(fault_prob_line3_s)
    fault_probabilities['fault_prob_line3_e'].append(fault_prob_line3_e)

# 将故障概率添加到 DataFrame
for key, values in fault_probabilities.items():
    data[key] = values

# 将更新后的 DataFrame 写回到 CSV 文件
data.to_csv('threshold_sigma_bias_updated.csv', index=False)

print("故障概率已计算并保存到 threshold_sigma_bias_updated.csv 文件中。")