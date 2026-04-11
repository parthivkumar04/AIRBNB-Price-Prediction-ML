A ML project to predict prices of AIRBNB 

**Project Overview**

This project predicts Airbnb listing prices using data from New York City, Paris, and Berlin.
The model analyzes multiple features — including numeric, categorical, and text data — to learn pricing patterns and assist hosts in estimating competitive nightly rates.

**🎯 Objectives**

Predict Airbnb listing price using machine learning.

Compare performance across linear, ensemble, and deep learning models.

Evaluate model generalization across cities.

**⚙️ Approach**

Data Preprocessing

Cleaned price column and handled missing values.

Dropped leakage/uninformative fields.

Engineered numeric, categorical, date, and text-based features (TF-IDF + SVD).

Model Training

Baseline: Ridge, KNN, Random Forest (continuous features only).

Advanced: XGBoost (gradient boosting with label transforms).

Deep Learning: 4-layer Neural Network (128 → 512 → 64 → 1, ReLU, Adam lr=0.005, EarlyStopping) trained on combined features.

Evaluation

Metrics: R² and RMSE on train/test splits.

Applied inverse log-transform for interpretability.

Compared across datasets — NYC, Paris, Combined, and Berlin (for generalization).

**🧩 Results Summary**
Dataset	Model	Train R²	Test R²
NYC	Neural Network	0.76911	-256.897
Paris	Neural Network	0.65964	32.487583
NYC + Paris	Neural Network	0.668303	+0.38991
| Dataset | Model | Train R² | Test R² |
|----------|--------|-----------|----------|
| NYC | Neural Network | 0.76911 |	-256.897 |
| Paris | Neural Network | 0.6596 | 32.487583|
| NYC + Paris | Neural Network | 0.6683 |+0.38991|



**🚀 Conclusion**

XGBoost and Random Forest outperform simpler models, achieving R² > 0.7 on test data.

Neural Network trained on combined datasets generalized better across cities.

Single-city models failed on unseen data (Berlin), confirming the importance of multi-city training for robust prediction.

**📂 Repository Structure**
├── data/
│   ├── listings_nyc.csv
│   ├── listings_paris.csv
│   ├── listings_berlin.csv
├── notebooks/
│   ├── airbnb_preprocessing.ipynb
│   ├── model_training.ipynb
│   └── neural_network_experiment.ipynb
├── models/
│   ├── ridge_nyc.joblib
│   ├── rf_nyc.joblib
│   ├── xgb_nyc.model
│   └── nn_nyc.keras
├── Airbnb_Price_Prediction_Full_Pipeline.py
├── requirements.txt
├── README.md
└── one_page_writeup.pdf


---
**👥 Team**
N PARTHIV KUMAR, PES1UG23CS373
C JANVEETHA REDDY,PES1UG23CS925

**🏁 Acknowledgment**

PES University — Machine Learning Assignment 2 (October 2025)

**💻 How to Run**
```bash
# Clone repository
https://github.com/janveetha/Predicting-Airbnb-Listing-Price-Across-Different-Cities.git
cd Predicting-Airbnb-Listing-Price-Across-Different-Cities

# Install dependencies
pip install -r requirements.txt

# Run main script
python Airbnb_Price_Prediction_Full_Pipeline.py --city nyc







