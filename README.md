# Fitness Readiness & Workout Prediction

This repository contains code, models, and data pipelines for predicting workout readiness and estimating training duration based on users’ fitness data.

---

## 📂 Project Structure

| Folder / File | Description |
|---------------|-------------|
| **atafacts/** | Model evaluation outputs (metrics & plots). |
| **datasets/** | Cleaned datasets used for training & evaluation. |
| **models/** | Serialized models saved as `joblib` files. |
| **py_files/** | Python scripts for data prep, training, and imputation. |
| `Seneca_hackathon.ipynb` | Main notebook for experimentation and documentation. |

---

## 🚀 Features

- Predict **readiness score** from user activity & physiological data.  
- Estimate **workout duration** and classify if a user is likely to train.  
- Handle missing data with custom **user-wise imputation**.  
- Visualize classification metrics (PR, ROC) and store results.

---

## 🛠️ Setup

1️⃣ **Clone the repo**  
```bash
git clone <repo-url>
cd <project-folder>
```

2️⃣ **Create & activate virtual environment**  
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

3️⃣ **Install dependencies**  
```bash
pip install -r requirements.txt
```

---

## 📌 Usage

### 1. Data Preparation
- Place raw fitness data inside `datasets/`.
- Run:
```bash
python py_files/Features_engineering.py
```

### 2. Handle Missing Values
```bash
python py_files/impute_workout_userwise.py
```

### 3. Train Models
```bash
python py_files/SMOTE_train_two_stage_with_oversample.py
```

### 4. Evaluate
- Check results inside `atafacts/` (metrics, PR & ROC plots).

---

## 🧠 Models

| Model File | Purpose |
|------------|---------|
| `cond_regressor_binupsample.joblib` | Regression model (balanced). |
| `cond_regressor_sampleweight.joblib` | Regression with sample weights. |
| `readiness_baseline_clean.joblib` | Baseline readiness predictor (clean). |
| `readiness_baseline.joblib` | Readiness predictor (raw). |
| `will_workout_clf.joblib` | Classifier: Will the user work out? |

---

## 📊 Dataset

- `fitness_features_vfinal.csv`: Final feature set after preprocessing.

> Each row = user/day, including activity metrics, readiness labels, and workout info.

---

## 🤝 Contributing

1. Fork the repo  
2. Create a feature branch (`git checkout -b feature/xyz`)  
3. Commit changes & open a PR

---

## 📜 License
MIT License — feel free to use & adapt.