import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split

# upload the data
df = pd.read_csv("final_dataset.csv")

# extraction the features
X = df.drop(columns=["filename", "valence", "arousal"]).values
y = df[["valence", "arousal"]].values

# devided the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#  separate models for valence and arousal
model_valence = SVR()
model_arousal = SVR()

# train the model
model_valence.fit(X_train, y_train[:, 0])
model_arousal.fit(X_train, y_train[:, 1])

# prediction on test
y_pred_valence = model_valence.predict(X_test)
y_pred_arousal = model_arousal.predict(X_test)

# combinig prediction
y_pred_svr = np.stack((y_pred_valence, y_pred_arousal), axis=1)
y_true = y_test

# save the output
np.save("y_pred_svr.npy", y_pred_svr)
np.save("y_true.npy", y_true)

print("Done: y_pred_svr and y_true saved.")



from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mse = mean_squared_error(y_true, y_pred_svr)
mae = mean_absolute_error(y_true, y_pred_svr)
r2 = r2_score(y_true, y_pred_svr)

print("Test MSE:", round(mse, 4))
print("Test MAE:", round(mae, 4))
print("Test R²:", round(r2, 4))