import numpy as np
import matplotlib.pyplot as plt

# upload the data
y_pred_svr = np.load("y_pred_svr.npy")
y_true = np.load("y_true.npy")

# draw scatter diagram
plt.figure(figsize=(6,6))
plt.scatter(y_true[:, 0], y_pred_svr[:, 0], alpha=0.5, color='orange', label='Valence')
plt.scatter(y_true[:, 1], y_pred_svr[:, 1], alpha=0.5, color='green', label='Arousal')
plt.plot([0,1], [0,1], 'r--')
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual (Valence & Arousal) - SVR")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("svr_scatter.png", dpi=300)

print("Plot saved as svr_scatter.png")