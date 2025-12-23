import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv('final_dataset.csv')
print(df.columns)


from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

# upload the data
df = pd.read_csv('final_dataset.csv')  # تغییر بده به فایل خودت
X = df.drop(['filename','valence', 'arousal'], axis=1)
y = df[['valence', 'arousal']]

x_train, x_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# make the mlp model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X.shape[1],)),
    Dense(64, activation='relu'),
    Dense(2)  # خروجی ۲ مقدار (valence و arousal)
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# train the model
history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=50,
    batch_size=32
)

# draw the diagram
plt.figure(figsize=(8,6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('train_test_loss_curve.png', dpi=300)
print(" train_test_loss_curve.png saved.")