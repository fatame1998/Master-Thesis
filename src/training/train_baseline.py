import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR



import numpy as np

#ViT features
X_raw = np.load("vit_features.npy", allow_pickle=True)
X = np.stack(X_raw)

# 1) read the data
df = pd.read_csv("image_labels_normalized.csv")  # مسیر رو چک کن

# target columns(valence و arousal)
y_valence = df['valence'].values
y_arousal = df['arousal'].values


# 2) normalized the features
scaler = StandardScaler()
X = scaler.fit_transform(X)








"""
# ======================
# 3) تقسیم به آموزش و تست
# ======================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ======================
# 4) مدل Random Forest
# ======================
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

rf_mse = mean_squared_error(y_test, rf_preds)
rf_mae = mean_absolute_error(y_test, rf_preds)
rf_r2 = r2_score(y_test, rf_preds)

print("===== Random Forest =====")
print(f"Test MSE: {rf_mse:.4f}")
print(f"Test MAE: {rf_mae:.4f}")
print(f"Test R²: {rf_r2:.4f}")

# ======================
# 5) مدل SVR (به صورت چند خروجی با دو تا مدل جدا)
# ======================
# چون SVR فقط تک‌خروجی هست، برای هر خروجی جداگانه آموزش می‌دهیم
svr_valence = SVR()
svr_arousal = SVR()

svr_valence.fit(X_train, y_train[:, 0])  # آموزش برای valence
svr_arousal.fit(X_train, y_train[:, 1])  # آموزش برای arousal

valence_pred = svr_valence.predict(X_test)
arousal_pred = svr_arousal.predict(X_test)

svr_preds = list(zip(valence_pred, arousal_pred))
svr_preds = pd.DataFrame(svr_preds).values

svr_mse = mean_squared_error(y_test, svr_preds)
svr_mae = mean_absolute_error(y_test, svr_preds)
svr_r2 = r2_score(y_test, svr_preds)

print("===== Support Vector Regression =====")
print(f"Test MSE: {svr_mse:.4f}")
print(f"Test MAE: {svr_mae:.4f}")
print(f"Test R²: {svr_r2:.4f}")



print("x:", type(X), X.shape)
print("y:", type(y), y.shape)

"""