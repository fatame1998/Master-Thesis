import numpy as np
import matplotlib.pyplot as plt

# upload y_true و y_pred 
y_true = np.load('y_true.npy')
y_pred = np.load('y_pred_svr.npy')  # اگر از MLP یا RF استفاده می‌کنی، اسمشو عوض کن

# calculation of absolute
abs_error_val = np.abs(y_true[:, 0] - y_pred[:, 0])  # Valence
abs_error_aro = np.abs(y_true[:, 1] - y_pred[:, 1])  # Arousal

# draw the histogram
plt.figure(figsize=(8, 6))
plt.hist(abs_error_val, bins=30, alpha=0.6, label='Valence', color='orange')
plt.hist(abs_error_aro, bins=30, alpha=0.6, label='Arousal', color='green')
plt.title("Distribution of Absolute Errors (Valence & Arousal)")
plt.xlabel("Absolute Error")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("error_distribution.png", dpi=300)
print(" error_distribution.png saved.")