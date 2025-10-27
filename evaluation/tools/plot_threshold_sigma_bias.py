import pandas as pd
import matplotlib.pyplot as plt

# 读取 CSV 文件
data = pd.read_csv('threshold_sigma_bias.csv')

# 提取数据列
threshold = data['Threshold']
bias_1_s = data['bias_1_s']
sigma_1_s = data['sigma_1_s']
bias_1_e = data['bias_1_e']
sigma_1_e = data['sigma_1_e']
bias_2_s = data['bias_2_s']
sigma_2_s = data['sigma_2_s']
bias_2_e = data['bias_2_e']
sigma_2_e = data['sigma_2_e']
bias_3_s = data['bias_3_s']
sigma_3_s = data['sigma_3_s']
bias_3_e = data['bias_3_e']
sigma_3_e = data['sigma_3_e']
fault_prob_line1_s = data['fault_prob_line1_s']
fault_prob_line1_e = data['fault_prob_line1_e']
fault_prob_line2_s = data['fault_prob_line2_s']
fault_prob_line2_e = data['fault_prob_line2_e']
fault_prob_line3_s = data['fault_prob_line3_s']
fault_prob_line3_e = data['fault_prob_line3_e']

# 创建 6x2 个子图
fig, axs = plt.subplots(6, 2, figsize=(15, 20))
plt.subplots_adjust(hspace=0.5)

# 设置点的大小
point_size = 1

# 绘制每个子图
# bias_1_s 和 sigma_1_s
axs[0, 0].scatter(threshold, bias_1_s, color='tab:blue', label='bias_1_s', s=point_size)
axs[0, 0].scatter(threshold, sigma_1_s, color='tab:red', label='sigma_1_s', s=point_size)
axs[0, 0].set_xlabel('Threshold')
axs[0, 0].set_ylabel('Value')
axs[0, 0].set_title('bias_1_s and sigma_1_s vs Threshold')
axs[0, 0].legend()
axs[0, 0].grid(True, linestyle='--', linewidth=0.5)

# fault_prob_line1_s
axs[0, 1].semilogy(threshold, fault_prob_line1_s, 'o-', color='tab:green', label='fault_prob_line1_s', markersize=point_size)
axs[0, 1].set_xlabel('Threshold')
axs[0, 1].set_ylabel('Fault Probability')
axs[0, 1].set_title('fault_prob_line1_s vs Threshold (Log Scale)')
axs[0, 1].legend()
axs[0, 1].grid(True, linestyle='--', linewidth=0.5)

# bias_1_e 和 sigma_1_e
axs[1, 0].scatter(threshold, bias_1_e, color='tab:cyan', label='bias_1_e', s=point_size)
axs[1, 0].scatter(threshold, sigma_1_e, color='tab:orange', label='sigma_1_e', s=point_size)
axs[1, 0].set_xlabel('Threshold')
axs[1, 0].set_ylabel('Value')
axs[1, 0].set_title('bias_1_e and sigma_1_e vs Threshold')
axs[1, 0].legend()
axs[1, 0].grid(True, linestyle='--', linewidth=0.5)

# fault_prob_line1_e
axs[1, 1].semilogy(threshold, fault_prob_line1_e, 'o-', color='tab:purple', label='fault_prob_line1_e', markersize=point_size)
axs[1, 1].set_xlabel('Threshold')
axs[1, 1].set_ylabel('Fault Probability')
axs[1, 1].set_title('fault_prob_line1_e vs Threshold (Log Scale)')
axs[1, 1].legend()
axs[1, 1].grid(True, linestyle='--', linewidth=0.5)

# bias_2_s 和 sigma_2_s
axs[2, 0].scatter(threshold, bias_2_s, color='tab:green', label='bias_2_s', s=point_size)
axs[2, 0].scatter(threshold, sigma_2_s, color='tab:purple', label='sigma_2_s', s=point_size)
axs[2, 0].set_xlabel('Threshold')
axs[2, 0].set_ylabel('Value')
axs[2, 0].set_title('bias_2_s and sigma_2_s vs Threshold')
axs[2, 0].legend()
axs[2, 0].grid(True, linestyle='--', linewidth=0.5)

# fault_prob_line2_s
axs[2, 1].semilogy(threshold, fault_prob_line2_s, 'o-', color='tab:brown', label='fault_prob_line2_s', markersize=point_size)
axs[2, 1].set_xlabel('Threshold')
axs[2, 1].set_ylabel('Fault Probability')
axs[2, 1].set_title('fault_prob_line2_s vs Threshold (Log Scale)')
axs[2, 1].legend()
axs[2, 1].grid(True, linestyle='--', linewidth=0.5)

# bias_2_e 和 sigma_2_e
axs[3, 0].scatter(threshold, bias_2_e, color='tab:orange', label='bias_2_e', s=point_size)
axs[3, 0].scatter(threshold, sigma_2_e, color='tab:brown', label='sigma_2_e', s=point_size)
axs[3, 0].set_xlabel('Threshold')
axs[3, 0].set_ylabel('Value')
axs[3, 0].set_title('bias_2_e and sigma_2_e vs Threshold')
axs[3, 0].legend()
axs[3, 0].grid(True, linestyle='--', linewidth=0.5)

# fault_prob_line2_e
axs[3, 1].semilogy(threshold, fault_prob_line2_e, 'o-', color='tab:pink', label='fault_prob_line2_e', markersize=point_size)
axs[3, 1].set_xlabel('Threshold')
axs[3, 1].set_ylabel('Fault Probability')
axs[3, 1].set_title('fault_prob_line2_e vs Threshold (Log Scale)')
axs[3, 1].legend()
axs[3, 1].grid(True, linestyle='--', linewidth=0.5)

# bias_3_s 和 sigma_3_s
axs[4, 0].scatter(threshold, bias_3_s, color='tab:purple', label='bias_3_s', s=point_size)
axs[4, 0].scatter(threshold, sigma_3_s, color='tab:pink', label='sigma_3_s', s=point_size)
axs[4, 0].set_xlabel('Threshold')
axs[4, 0].set_ylabel('Value')
axs[4, 0].set_title('bias_3_s and sigma_3_s vs Threshold')
axs[4, 0].legend()
axs[4, 0].grid(True, linestyle='--', linewidth=0.5)

# fault_prob_line3_s
axs[4, 1].semilogy(threshold, fault_prob_line3_s, 'o-', color='tab:gray', label='fault_prob_line3_s', markersize=point_size)
axs[4, 1].set_xlabel('Threshold')
axs[4, 1].set_ylabel('Fault Probability')
axs[4, 1].set_title('fault_prob_line3_s vs Threshold (Log Scale)')
axs[4, 1].legend()
axs[4, 1].grid(True, linestyle='--', linewidth=0.5)

# bias_3_e 和 sigma_3_e
axs[5, 0].scatter(threshold, bias_3_e, color='tab:red', label='bias_3_e', s=point_size)
axs[5, 0].scatter(threshold, sigma_3_e, color='tab:gray', label='sigma_3_e', s=point_size)
axs[5, 0].set_xlabel('Threshold')
axs[5, 0].set_ylabel('Value')
axs[5, 0].set_title('bias_3_e and sigma_3_e vs Threshold')
axs[5, 0].legend()
axs[5, 0].grid(True, linestyle='--', linewidth=0.5)

# fault_prob_line3_e
axs[5, 1].semilogy(threshold, fault_prob_line3_e, 'o-', color='tab:blue', label='fault_prob_line3_e', markersize=point_size)
axs[5, 1].set_xlabel('Threshold')
axs[5, 1].set_ylabel('Fault Probability')
axs[5, 1].set_title('fault_prob_line3_e vs Threshold (Log Scale)')
axs[5, 1].legend()
axs[5, 1].grid(True, linestyle='--', linewidth=0.5)

# 显示图形
plt.show()