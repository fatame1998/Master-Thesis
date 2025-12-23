import pandas as pd

# execel path
excel_path = r"C:\Users\Fatemeh\Desktop\test1-thesis\images\food.pics.extended.database (Stand 2022).xlsx"


df = pd.read_excel(excel_path, sheet_name=0, header=1)


#columns that are averaged
valence_cols = [
    "Valence_omnivore_Male",
    "Valence_omnivore_Female",
    "Valence_Vegetarian_Male",
    "Valence_Vegetarian_Female"
]

arousal_cols = [
    "Arousal_omnivore_Male",
    "Arousal_omnivore_Female",
    "Arousal_Vegetarian_Male",
    "Arousal_Vegetarian_Female"
]

# calculating the average
df["valence"] = df[valence_cols].mean(axis=1)
df["arousal"] = df[arousal_cols].mean(axis=1)


#fixing the image name
df = df.dropna(subset=["Image_No"])
df["filename"] = df["Image_No"].apply(lambda x: f"{int(x):04d}.jpg")


#save in CSV
df[["filename", "valence", "arousal"]].to_csv("image_labels.csv", index=False, encoding="utf-8")

print("is made")