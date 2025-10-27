import matplotlib.pyplot as plt
import numpy as np
import math
import json
import os
import sys
import ast

file_paths = sys.argv[1:]
gaussian_bound = True
if not file_paths:
    file_paths = [
        'D:/Code/618Data/detect.txt',
    ]

pr_times = []
LB_points_prior = []
LU_points_prior = []
RB_points_prior = []
RU_points_prior = []

# 读取文件内容
point_pr_file = 'D:/Code/618Data/mav0/cam0/pr_points.txt'
points_detect = 'D:/Code/618Data/mav0/cam0/yolov7.txt'
with open(point_pr_file, 'r', encoding='utf-8') as file:
    for line in file:
        parts = line.strip().split(' ', 1)
        timestamp = int(parts[0])
        pr_times.append(timestamp)
        points = parts[1].split('] [')

        LU = ast.literal_eval(points[0] + ']')
        LB = ast.literal_eval('[' + points[1] + ']')
        RB = ast.literal_eval('[' + points[2] + ']')
        RU = ast.literal_eval('[' + points[3])
        # RB[0] = RB[0] + 4
        # RB[1] = RB[1] + 0
        # RU[0] = RU[0] + 4
        # RU[1] = RU[1] + 0

        # 存储数据
        LU_points_prior.append([LU, 1])
        LB_points_prior.append([LB, 1])
        RB_points_prior.append([RB, 1])
        RU_points_prior.append([RU, 1])


detect_time = []
LB_points_detect = []
LU_points_detect = []
RB_points_detect = []
RU_points_detect = []
with open(points_detect, 'r', encoding='utf-8') as file:
    for line in file:
        parts = line.strip().split()
        time = float(parts[0])
        detect_time.append(time)
        LB_points_detect.append((float(parts[1].strip('[')), float(parts[2].strip('],'))))
        LU_points_detect.append((float(parts[3].strip('[')), float(parts[4].strip('],'))))
        RU_points_detect.append((float(parts[5].strip('[')), float(parts[6].strip('],'))))
        RB_points_detect.append((float(parts[7].strip('[')), float(parts[8].strip('],'))))



# timestamp	lineL_rho	lineL_theta	lineR_rho	lineR_theta	lineL_rho_gt	lineL_theta_gt	lineR_rho_gt	lineR_theta_gt	error_y	error_z	GT_position	Cam_Estimated_position label	
timestamp = []
L_rhos = []
L_thetas = []
R_rhos = []
R_thetas = []
B_rhos = []
B_thetas = []
L_lines_detect = []
R_lines_detect = []
B_lines_detect = []

for res_file in file_paths:
    detect_num = 0
    image_num = 0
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
            L_lines_detect.append([math.cos(float(parts[2])), math.sin(float(parts[2])), -float(parts[1])])
            R_lines_detect.append([math.cos(float(parts[4])), math.sin(float(parts[4])), -float(parts[3])])
            B_lines_detect.append([math.cos(float(parts[6])), math.sin(float(parts[6])), -float(parts[5])])

L_lines_detect = np.array(L_lines_detect)
R_lines_detect = np.array(R_lines_detect)
B_lines_detect = np.array(B_lines_detect)
LB_points_detect = np.array(LB_points_detect)
LU_points_detect = np.array(LU_points_detect)
RB_points_detect = np.array(RB_points_detect)
RU_points_detect = np.array(RU_points_detect)

LB_error = []
LU_error = []
RB_error = []
RU_error = []
LU_error_p = []
LB_error_p = []
RB_error_p = []
RU_error_p = []
time1 = []
time2 = []

for i in range(len(timestamp)):
    if timestamp[i] == pr_times[i]:
        time1.append(timestamp[i])
        LB_error.append(np.dot(L_lines_detect[i], LB_points_prior[i][0] + [1]))
        LU_error.append(np.dot(L_lines_detect[i], LU_points_prior[i][0] + [1]))
        RB_error.append(np.dot(R_lines_detect[i], RB_points_prior[i][0] + [1]))
        RU_error.append(np.dot(R_lines_detect[i], RU_points_prior[i][0] + [1]))
    

    if i < len(detect_time):
        if detect_time[i] == pr_times[i]:
            time2.append(detect_time[i])
            LB_err = math.sqrt((LB_points_detect[i][0] - LB_points_prior[i][0][0])**2 + (LB_points_detect[i][1] - LB_points_prior[i][0][1])**2)
            LU_err = math.sqrt((LU_points_detect[i][0] - LU_points_prior[i][0][0])**2 + (LU_points_detect[i][1] - LU_points_prior[i][0][1])**2)
            RB_err = math.sqrt((RB_points_detect[i][0] - RB_points_prior[i][0][0])**2 + (RB_points_detect[i][1] - RB_points_prior[i][0][1])**2)
            RU_err = math.sqrt((RU_points_detect[i][0] - RU_points_prior[i][0][0])**2 + (RU_points_detect[i][1] - RU_points_prior[i][0][1])**2)
            
            LB_error_p.append(float(LB_err))
            LU_error_p.append(float(LU_err))
            RB_error_p.append(float(RB_err))
            RU_error_p.append(float(RU_err))

plt.figure()
maker = 2; 
plt.plot(time1, LU_error, 'x', color="#D55E00", label='$d^I_{(s,l_1)}$', markersize=maker)
plt.plot(time1, LB_error, 'o', color="#0072B2", label='$d^I_{(e,l_1)}$', markersize=maker)
plt.plot(time1, RB_error, 'x', color="#009E73", label='$d^I_{(s,l_2)}$', markersize=maker)
plt.plot(time1, RU_error, 'o', color="#000000", label='$d^I_{(e,l_2)}$', markersize=maker)
plt.xlabel('Count', fontsize=12)
plt.ylabel('Reprojection error of lines', fontsize=12)
plt.ylim(-40, 40)
plt.title(f'$d^I_{{(s,l)}}$ and $d^I_{{(e,l)}}$ in virtual experiment of key lines detection', fontsize=14)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()
plt.show()


plt.figure()
maker = 2; 
plt.plot(time2, LU_error_p, 'x', color="#D55E00", label='$e^I_{(s,l_1)}$', markersize=maker)
plt.plot(time2, LB_error_p, 'o', color="#0072B2", label='$e^I_{(e,l_1)}$', markersize=maker)
plt.plot(time2, RB_error_p, 'x', color="#009E73", label='$e^I_{(s,l_2)}$', markersize=maker)
plt.plot(time2, RU_error_p, 'o', color="#000000", label='$e^I_{(e,l_2)}$', markersize=maker)
plt.xlabel('Count', fontsize=12)
plt.ylabel('Detection error of points', fontsize=12)
plt.ylim(-40, 40)
plt.title(f'$e^I_{{(s,l)}}$ and $e^I_{{(e,l)}}$ in virtual experiment of key points detection', fontsize=14)
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend()
plt.show()
