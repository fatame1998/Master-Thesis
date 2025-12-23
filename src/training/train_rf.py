import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

#upload labales and features
X = np.load('vit_features.npy')
#y = pd.read_csv('image_labels_normalized.csv').to_numpy()

import pandas as pd

df = pd.read_csv('image_labels_normalized.csv')
print(df.columns)  

#draw the column that includes numbers
y = df[['valence', 'arousal']].to_numpy()


#devded the data to the test and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train the model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Prediction on test set
y_pred_rf = model.predict(X_test)

# save results for use in plots
np.save('y_true.npy', y_test)
np.save('y_pred_rf.npy', y_pred_rf)

print("Done: y_pred_rf and y_true saved.")

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mse = mean_squared_error(y_test, y_pred_rf)
mae = mean_absolute_error(y_test, y_pred_rf)
r2 = r2_score(y_test, y_pred_rf)

print("Test MSE:", round(mse, 4))
print("Test MAE:", round(mae, 4))
print("Test R²:", round(r2, 4))