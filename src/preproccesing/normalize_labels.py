import pandas as pd
# read the image_labels.csv 
labels_df = pd.read_csv("image_labels.csv")

#checking beforenormalizing
print(" before normaliz")
print(labels_df[['valence', 'arousal']].describe())

#normalized between the [0,1]
labels_df['valence'] = (labels_df['valence'] - labels_df['valence'].min()) / (labels_df['valence'].max() - labels_df['valence'].min())
labels_df['arousal'] = (labels_df['arousal'] - labels_df['arousal'].min()) / (labels_df['arousal'].max() - labels_df['arousal'].min())

#check after normalize
print(" after normalize:")
print(labels_df[['valence', 'arousal']].describe())

#save in new file
labels_df.to_csv("image_labels_normalized.csv", index=False, encoding="utf-8")
print(" new file is made :image_labels_normalized.csv")