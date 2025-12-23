import torch
from torchvision import transforms 
from PIL import Image
import numpy as np
import os
from tqdm import tqdm
from transformers import ViTModel, ViTImageProcessor  # از HuggingFace

# image folder path
image_folder = r"C:\Users\Fatemeh\Desktop\test1-thesis\images"

#  ViT model
model_name = "google/vit-base-patch16-224-in21k"
processor = ViTImageProcessor.from_pretrained(model_name)
model = ViTModel.from_pretrained(model_name)
model.eval()

# conversions
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

features = []
filenames = []

for img_name in tqdm(os.listdir(image_folder)):
    if img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(image_folder, img_name)
        image = Image.open(img_path).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt")['pixel_values']

        with torch.no_grad():
            outputs = model(pixel_values)
            cls_features = outputs.last_hidden_state[:, 0].squeeze().numpy()
        
        features.append(cls_features)
        filenames.append(img_name)

features_array = np.array(features)
np.save('vit_features.npy', features_array)
print("vit_features.npy is made", features_array.shape)

#save the image name
import pandas as pd
pd.DataFrame({'filename': filenames}).to_csv('filenames.csv', index=False)