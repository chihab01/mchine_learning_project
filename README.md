# Expected Goals (xG) Prediction Model

A comprehensive machine learning project for predicting Expected Goals (xG) in football using StatsBomb data from the 2015/2016 season across four major European leagues.

## 📊 Project Overview

This project builds predictive models to estimate the probability of a shot resulting in a goal based on various contextual features. The xG metric is fundamental in modern football analytics for evaluating player and team performance.

### Data Sources

- **Leagues**: Premier League, La Liga, Serie A, Ligue 1
- **Season**: 2015/2016
- **Data Provider**: StatsBomb (via `statsbombpy`)
- **Total Shots**: ~15,000+ (excluding penalties)

## 🎯 Features

The model incorporates **60+ features** including:

### Basic Shot Features
- Shot location coordinates (x, y)
- Distance to goal center
- Shooting angle
- Shot outcome, type, and technique
- Body part used (foot, head, other)
- Match context (minute, period, play pattern)

### Advanced Freeze Frame Features
- Number of defenders and attackers
- Goalkeeper position and distance
- Defenders in shooting line/cone
- Closest defender distance
- Perpendicular distance to shot-goal line
- Defender proximity zones (1, 3, 6, 10 yards)
- Defenders in front/behind shooter

### Contextual Features
- First-time shot indicator
- Under pressure flag
- Play pattern (open play, corner, free kick, etc.)
- Goalkeeper positioning relative to goal

### Interaction Features
- Distance × Angle product
- Distance squared
- Goalkeeper distance from goal line
- Goalkeeper distance from center

## 📁 Project Structure

```
machine_learning/
├── data/
│   ├── all_leagues_2015_16_matches.csv
│   ├── all_leagues_2015_16_shots.csv
│   ├── all_leagues_2015_16_shots_complete.pkl
│   ├── xg_features.csv
│   └── xg_features.pkl
├── data_preparation.ipynb    # Data extraction and feature engineering
├── xG.ipynb                   # Model training, tuning, and evaluation
└── README.md                  # This file
```

## 🚀 Getting Started

### Prerequisites

Install required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsbombpy xgboost scipy
```

### Running the Project

1. **Data Preparation** (`data_preparation.ipynb`):
   - Fetches match and shot data from StatsBomb API
   - Extracts and engineers 60+ features
   - Processes freeze frame data
   - Exports clean datasets to `data/` directory

2. **Model Training** (`xG.ipynb`):
   - Trains multiple ML models
   - Performs hyperparameter tuning
   - Evaluates and compares model performance
   - Generates visualizations and calibration plots

## 🤖 Models Implemented

The project evaluates several machine learning algorithms:

1. **Logistic Regression** (Baseline & Feature Engineered)
2. **XGBoost Classifier** (Primary Model)
3. **Support Vector Machine (SVM)**
4. **AdaBoost Classifier**
5. **Gradient Boosting Classifier**
6. **Multi-Layer Perceptron (MLP)**

### Best Performing Model

**XGBoost with Feature Engineering** achieves:
- Excellent probability calibration
- Superior discrimination (ROC-AUC)
- Low Brier Score
- Robust performance across all metrics

## 📈 Evaluation Metrics

Models are evaluated using:

- **Brier Score**: Measures prediction accuracy (lower is better)
- **Log Loss**: Penalizes confident wrong predictions
- **ROC-AUC**: Discrimination between goals and non-goals
- **PR-AUC**: Precision-Recall curve area (handles class imbalance)
- **ECE**: Expected Calibration Error (calibration quality)

## 🔍 Key Insights

1. **Distance and Angle**: Most critical basic features
2. **Defensive Pressure**: Nearby defenders significantly reduce xG
3. **Goalkeeper Position**: Out-of-position GKs increase xG
4. **Shot Technique**: Volleys and headers have different xG patterns
5. **First-Time Shots**: Often higher quality chances
6. **Model Calibration**: Properly calibrated models better reflect true probabilities

## 📊 Visualizations

The project includes:
- Feature distribution plots
- Distance vs. Angle boxplots by outcome
- Model comparison bar charts
- Calibration curves
- ROC and Precision-Recall curves
- Shot minute distributions

## 🛠️ Technical Details

### Data Pipeline
1. API data extraction
2. Feature engineering
3. Missing value handling
4. Duplicate removal
5. One-hot encoding for categorical features
6. Standard scaling for numerical features

### Model Pipeline
```python
Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('classifier', XGBClassifier(...))
])
```

### Hyperparameter Tuning
- **Method**: Randomized Search CV
- **Cross-Validation**: 5-fold
- **Iterations**: 50-100 per model
- **Scoring**: Brier Score (primary), Log Loss, ROC-AUC

## 📝 Usage Example

```python
import pandas as pd
from xgboost import XGBClassifier
import joblib

# Load processed features
features = pd.read_pickle('data/xg_features.pkl')

# Load trained model (after running xG.ipynb)
model = joblib.load('models/xgb_tuned.pkl')

# Predict xG for new shots
X_new = features[model.feature_names_in_]
xg_predictions = model.predict_proba(X_new)[:, 1]
```

## 🎓 Learning Outcomes

This project demonstrates:
- Working with real-world sports analytics data
- Feature engineering from spatial and contextual data
- Handling imbalanced classification problems
- Model selection and hyperparameter tuning
- Probability calibration importance
- Comprehensive model evaluation

## 📚 References

- [StatsBomb Open Data](https://github.com/statsbomb/open-data)
- [Expected Goals Philosophy](https://www.statsperform.com/resource/introducing-expected-goals-xg/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

## 🤝 Contributing

This is a learning project. Suggestions for improvements:
- Additional feature engineering ideas
- Alternative model architectures
- Model interpretation techniques (SHAP, feature importance)
- Real-time prediction pipeline
- Web application for xG visualization

## 📄 License

This project uses StatsBomb's open data, which is available for non-commercial use. Please refer to [StatsBomb's data license](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf) for details.

## 👤 Author

Chihab Chouai
---

**Last Updated**: November 2025
