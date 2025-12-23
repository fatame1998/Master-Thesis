import numpy as np

X = np.load("vit_features.npy")
print("Shape:", X.shape)
print("Min:", np.min(X))
print("Max:", np.max(X))
print("Mean:", np.mean(X))
print("Std:", np.std(X))