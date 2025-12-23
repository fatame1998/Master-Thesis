import numpy as np
import pandas as pd

# upload the feature
features = np.load("vit_features.npy")

# upload the labels
labels_df = pd.read_csv("image_labels_normalized.csv")

# be sure of the number is same
print("number of features:", features.shape[0])
print("number of labels:", len(labels_df))

#make the final dataframe
features_df = pd.DataFrame(features)
final_df = pd.concat([labels_df, features_df], axis=1)

# finale save
final_df.to_csv("final_dataset.csv", index=False, encoding="utf-8")
print(" final_dataset.csv is made")