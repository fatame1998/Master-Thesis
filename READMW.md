# 🍽️ Emotion Prediction from Food Images using Vision Transformer (ViT)

## 🧠 Overview
This project investigates **visual emotion prediction** using food images.  
Feature extraction is performed with a pretrained **Vision Transformer (ViT)**, and regression models (**MLP**, **SVR**, and **Random Forest**) are trained to predict **valence** and **arousal** scores.  
The work explores how visual attributes such as color, brightness, and texture influence emotional responses.

---

## 🧰 Requirements
Make sure you have Python 3.10+ installed, then install the required libraries:
pip install torch torchvision torchaudio
pip install transformers scikit-learn numpy pandas matplotlib
Or simply:
pip install -r requirements.txt
---

## 📂 Project Structure
project/
│
├── data/                     # FoodPics Extended dataset (images + labels)
├── features/                 # Extracted ViT embeddings
├── models/                   # Trained model files (.pt, .pkl)
├── notebooks/                # Jupyter notebooks for experiments
├── src/                      # Python scripts
│   ├── preprocess.py         # Image resizing and normalization
│   ├── extract_features.py   # ViT feature extraction
│   ├── train_mlp.py          # MLP training
│   ├── train_baselines.py    # SVR and RF baselines
│   └── evaluate.py           # Evaluation metrics
├── results/                  # Plots, scatter diagrams, loss curves
├── README.md
└── requirements.txt
---

## ⚙️ How to Run
Follow these steps to reproduce the experiments:

### 1️⃣ Create and activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate   # For Mac/Linux
venv\Scripts\activate      # For Windows
2️⃣ Install dependencies
pip install -r requirements.txt
3️⃣ Extract ViT features
python src/extract_features.py --input data/ --output features/
4️⃣ Train the MLP model
python src/train_mlp.py --features features/ --labels data/labels.csv
5️⃣ Evaluate model performance
python src/evaluate.py --model models/mlp_best.pt

🧩 Key Components
	•	Feature Extraction: Vision Transformer (ViT-Base, pretrained on ImageNet-21k)
	•	Regression Models: MLP, Random Forest, and Support Vector Regression (SVR)
	•	Evaluation Metrics: MSE, MAE, R²
	•	Dataset: FoodPics Extended dataset annotated with valence–arousal ratings


📈 Visual Outputs

The following plots are generated automatically:
	•	Training and validation loss curves
	•	Scatter plots of predicted vs. actual values
	•	Error distribution histograms

All visual results are saved in the results/ directory.

🧩 Reproducibility
	•	All experiments use a fixed random seed (42).
	•	Dataset splits: 80% training, 20% testing.
	•	All intermediate results (embeddings, weights, metrics) are version-controlled.