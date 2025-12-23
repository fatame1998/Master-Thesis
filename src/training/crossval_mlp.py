import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

# Load ViT features
X_raw = np.load("vit_features.npy", allow_pickle=True)
X = np.stack(X_raw)

# Load labels
df = pd.read_csv("image_labels_normalized.csv")
y_valence = df['valence'].values
y_arousal = df['arousal'].values

# Normalize
scaler = StandardScaler()
X = scaler.fit_transform(X)



# 3) make MLP model

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),         # جلوگیری از overfitting

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.net(x)
    
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def evaluate_mlp_pytorch(X, y, input_dim, label_name="MLP", num_epochs=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mae_scores, mse_scores, r2_scores = [], [], []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        # Split data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Convert to PyTorch tensors
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)

        # Define model
        model = MLP(input_dim, 1).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

        # Training loop
        for epoch in range(num_epochs):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()

        # Evaluation
        model.eval()
        with torch.no_grad():
            y_pred_tensor = model(X_test_tensor).cpu()
            y_pred = y_pred_tensor.numpy().flatten()

        mae_scores.append(mean_absolute_error(y_test, y_pred))
        mse_scores.append(mean_squared_error(y_test, y_pred))
        r2_scores.append(r2_score(y_test, y_pred))

    print(f"\n {label_name}")
    print(f"MAE: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
    print(f"MSE: {np.mean(mse_scores):.4f} ± {np.std(mse_scores):.4f}")
    print(f"R² : {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")


evaluate_mlp_pytorch(X, y_valence, input_dim=X.shape[1], label_name="MLP - Valence")
evaluate_mlp_pytorch(X, y_arousal, input_dim=X.shape[1], label_name="MLP - Arousal")