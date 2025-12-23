import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error



# 1) read the data
df = pd.read_csv("final_dataset.csv")


#take the data between [0,1]
df['valence_norm'] = (df['valence'] - df['valence'].min()) / (df['valence'].max() - df['valence'].min())
df['arousal_norm'] = (df['arousal'] - df['arousal'].min()) / (df['arousal'].max() - df['arousal'].min())

labels = df[['valence_norm', 'arousal_norm']].values

# from the third column onwards
features = df.iloc[:, 2:].values

print(" Features shape:", features.shape)
print(" Labels shape:", labels.shape)


# 2) normalize the data

scaler = StandardScaler()
features = scaler.fit_transform(features)

# devided the data to the test and train
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

#change to the Pytorch tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


# 3) making MLP model:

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
""""
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    def forward(self, x):
        return self.net(x)
"""
model = MLP(input_dim=X_train.shape[1], output_dim=y_train.shape[1])
print(model)


# 4) training setting 

criterion = nn.MSELoss()  # چون valence و arousal مقادیر پیوسته‌اند
optimizer = optim.Adam(model.parameters(), lr=0.0005)
epochs = 100


# 5) training
train_losses = []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    train_losses.append(loss.item())

    if (epoch+1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")






import matplotlib.pyplot as plt
import torch
device = torch.device("cpu")
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1).to(device)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)

# evaluation mood for model
model.eval()

# output prediction for test data
with torch.no_grad():
    predictions = model(X_test_tensor).cpu().numpy()
    targets = y_test_tensor.cpu().numpy()

#draw a diagram of Predicted vs Actual
plt.figure(figsize=(6, 6))
plt.scatter(targets, predictions, alpha=0.6, edgecolors='k')
plt.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--')  # خط y=x
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Predicted vs Actual - MLP")
plt.grid(True)
plt.tight_layout()
plt.savefig("mlp_prediction_plot.png")  
plt.show()
import matplotlib.pyplot as plt

plt.plot(train_losses)
plt.title("Training Loss Curve - MLP Baseline")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("mlp_baseline_loss.png")  
plt.show()


# 6) evaluation

model.eval()
with torch.no_grad():
    preds = model(X_test)
    test_loss = mean_squared_error(y_test.numpy(), preds.numpy())
    print(f"Test MSE: {test_loss:.4f}")


from sklearn.metrics import mean_absolute_error, r2_score

#use preds y_test
y_true = y_test.numpy()
y_pred = preds.numpy()

# calculation MAE و R2
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print(f"Test MAE: {mae:.4f}")
print(f"Test R²: {r2:.4f}")




#plot
import matplotlib.pyplot as plt

# y_true و y_pred رو که در کد قبلی ساختی اینجا استفاده کن
# فرض بر اینه که y_true و y_pred هر کدوم دو ستون دارن: [valence, arousal]

# valence diagram
plt.figure(figsize=(6,6))
plt.scatter(y_true[:,0], y_pred[:,0], alpha=0.5, color='blue')
plt.xlabel("Actual Valence")
plt.ylabel("Predicted Valence")
plt.title("Predicted vs Actual Valence")
plt.plot([0,1],[0,1],'r--')  # خط ایده‌آل
plt.grid(True)
#plt.show()
plt.savefig("valence_plot.png")
plt.close()

# Arousal diagram
plt.figure(figsize=(6,6))
plt.scatter(y_true[:,1], y_pred[:,1], alpha=0.5, color='green')
plt.xlabel("Actual Arousal")
plt.ylabel("Predicted Arousal")
plt.title("Predicted vs Actual Arousal")
plt.plot([0,1],[0,1],'r--')  # خط ایده‌آل
plt.grid(True)
#plt.show()
plt.savefig("arousal_plt.png")
plt.close()


plt.figure(figsize=(6,6))
plt.scatter(y_true[:,0], y_pred[:,0], alpha=0.5, color='blue', label='Valence')
plt.scatter(y_true[:,1], y_pred[:,1], alpha=0.5, color='green', label='Arousal')
plt.plot([0,1], [0,1], 'r--')
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual (Valence and Arousal)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("comparison_mlp.png", dpi=300)