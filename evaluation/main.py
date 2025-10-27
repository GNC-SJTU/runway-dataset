import numpy as np
import matplotlib.pyplot as plt
import importlib
import standford_plot
importlib.reload(standford_plot)
from standford_plot import standford_plot




np.random.seed(42)
VPES = np.random.uniform(0, 20, 200)  # 200个位置误差，范围0~20米
VPLS = np.random.uniform(0, 20, 200)  # 200个保护水平，范围0~20米
VAL = 15  # Alert Limit，设为15米

# 直接调用绘图函数
standford_plot(VPES, VPLS, VAL, x_max=25, y_max=25, plotname='Stanford Plot 示例')

# PE = np.array(VPEs)
# PL = np.array(VPLs)
# AL = VAL
# plt.figure()
# hist_PE, bins_PE = np.histogram(PE, bins=50, density=True)
# hist_PL, bins_PL = np.histogram(PL, bins=50, density=True)
# hist_PE = hist_PE / hist_PE.max()
# hist_PL = hist_PL / hist_PL.max()
# plt.hist(bins_PE[:-1], bins_PE, weights=hist_PE, alpha=0.5, label='VPE', color='#00933f')
# plt.hist(bins_PL[:-1], bins_PL, weights=hist_PL, alpha=0.5, label='VPL', color='#6a6fec')
# plt.plot([AL, AL], [0, 1], label='VAL', color='red')
# plt.xlabel('PE/PL Value(m)')
# plt.ylabel('Frequency')
# plt.title('Histogram of Vertical Protection Errors (PE) and Limits (PL)')
# plt.ylim(0, 1.1) 
# plt.legend()
# plt.show()
# standford_plot(PE,PL,AL,int(1.6*AL),int(1.6*AL),f'Vertical Performance: {im_timestamp[-1]-im_timestamp[0]:.1f}s at {len(timestamp60)} epochs'),