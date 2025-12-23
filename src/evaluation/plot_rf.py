import numpy as np
import matplotlib.pyplot as plt

# upload the data
y_true = np.load('y_true.npy')
y_pred_rf = np.load('y_pred_rf.npy')



# --- Valence vs. Predicted ---
plt.figure(figsize=(6,6))
plt.scatter(y_true[:,0], y_pred_rf[:,0], alpha=0.5, color='orange', label='Valence')
plt.plot([0,1], [0,1], 'r--')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Random Forest - Valence')
plt.grid(True)
plt.tight_layout()
plt.savefig('rf_valence_scatter.png', dpi=300)

# --- Arousal vs. Predicted ---
plt.figure(figsize=(6,6))
plt.scatter(y_true[:,1], y_pred_rf[:,1], alpha=0.5, color='green', label='Arousal')
plt.plot([0,1], [0,1], 'r--')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Random Forest - Arousal')
plt.grid(True)
plt.tight_layout()
plt.savefig('rf_arousal_scatter.png', dpi=300)


plt.figure(figsize=(6,6))
plt.scatter(y_true[:,0], y_pred_rf[:,0], alpha=0.5, color='orange', label='Valence')
plt.scatter(y_true[:,1], y_pred_rf[:,1], alpha=0.5, color='green', label='Arousal')
plt.plot([0,1], [0,1], 'r--')
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual (Valence & Arousal) - Random Forest")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("rf_scatter.png", dpi=300)