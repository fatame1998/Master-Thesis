from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
import numpy as np




import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load ViT features
X_raw = np.load("vit_features.npy", allow_pickle=True)
X = np.stack(X_raw)

# Load labels
df = pd.read_csv("image_labels_normalized.csv")
y_valence = df['valence'].values
y_arousal = df['arousal'].values

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

def evaluate_model(model, X, y, model_name="Model"):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mae_scores = []
    mse_scores = []
    r2_scores = []

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae_scores.append(mean_absolute_error(y_test, y_pred))
        mse_scores.append(mean_squared_error(y_test, y_pred))
        r2_scores.append(r2_score(y_test, y_pred))

    print(f"\n {model_name}")
    print(f"MAE: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
    print(f"MSE: {np.mean(mse_scores):.4f} ± {np.std(mse_scores):.4f}")
    print(f"R² : {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")



#before loading and normalizing

evaluate_model(SVR(), X, y_valence, "SVR - Valence")
evaluate_model(SVR(), X, y_arousal, "SVR - Arousal")

evaluate_model(RandomForestRegressor(), X, y_valence, "Random Forest - Valence")
evaluate_model(RandomForestRegressor(), X, y_arousal, "Random Forest - Arousal")