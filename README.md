#  Customer Churn Prediction

> Predicting telecom customer churn using machine learning to enable targeted retention strategies and reduce revenue loss.

---

## Project Overview

Customer churn is one of the most costly problems in subscription-based businesses. This project analyzes **7,032 telecom customer records** to identify behavioral patterns that lead to churn and builds predictive models to estimate churn probability — helping businesses act before customers leave.

**Key finding:** Churned customers had **53% lower tenure** (18 vs 38 months) while paying **23% higher monthly charges** ($75 vs $61), identifying high-price early-tenure customers as the primary churn risk segment.

---

##  Objectives

- Identify key factors driving customer churn across demographics, contract types, and service usage
- Build and compare machine learning models to predict churn probability
- Isolate high-risk customers and generate a ranked retention target list
- Deliver an interactive Power BI dashboard for business stakeholders

---

##  Project Structure

```
churn-prediction/
├── data/
│   ├── raw/                        # Original Kaggle dataset
│   ├── processed/                  # Cleaned & feature-engineered data
│   └── external/                   # SQL exports (if applicable)
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory Data Analysis
│   ├── 02_features.ipynb           # Feature Engineering
│   └── 03_modeling.ipynb           # Model Training & Evaluation
├── outputs/
│   ├── plots/                      # All saved visualizations
│   ├── models/                     # Saved model objects
│   ├── high_risk_customers.csv     # Flagged high-risk customers
│   └── powerbi_metrics.csv         # Model metrics for dashboard
├── requirements.txt
└── README.md
```

---

##  Dataset

| Property | Detail |
|---|---|
| Source | [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Rows | 7,032 (after cleaning) |
| Columns | 29 (after encoding) |
| Target | `Churn` (1 = churned, 0 = retained) |
| Class Balance | 26.5% churn, 73.5% retained |

**Key features:** tenure, MonthlyCharges, TotalCharges, Contract type, InternetService, PaymentMethod, SeniorCitizen, and 15+ service adoption flags.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.12 |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Class Imbalance | Imbalanced-learn (SMOTE) |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Power BI |
| Database | SQL (SQLAlchemy) |
| Environment | Google Colab |

---

##  Methodology

### 1. Data Cleaning
- Converted `TotalCharges` from string to float (common data quality issue)
- Removed 11 rows with missing values (0.15% of data — negligible)
- Dropped `customerID` (non-predictive identifier)
- Encoded binary columns (Yes/No → 1/0) and applied one-hot encoding to multi-class columns

### 2. Exploratory Data Analysis
- Analyzed churn rate distribution — 26.5% churn confirmed class imbalance
- Identified contract type as a strong churn driver (month-to-month customers churn most)
- Discovered tenure and monthly charges as the two strongest predictors
- Built correlation heatmap revealing high collinearity between `TotalCharges` and `tenure`

### 3. Feature Engineering
Three domain-specific features were created:

| Feature | Formula | Business Meaning |
|---|---|---|
| `tenure_group` | pd.cut(tenure, bins=[0,12,24,48,72]) | Customer lifecycle stage |
| `spend_per_service` | MonthlyCharges / (services_count + 1) | Cost efficiency per service |
| `charge_ratio` | MonthlyCharges / avg_monthly_charge | Current vs historical spend trend |

### 4. Model Training
- Applied **SMOTE** on training data only to address 26.5% / 73.5% class imbalance
- Scaled features using `StandardScaler`
- Trained three models: Logistic Regression (baseline), Random Forest, XGBoost
- 80/20 train-test split with stratification to preserve class ratio

---

##  Results

### Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.72 | 0.48 | **0.73** | 0.58 | **0.8080** |
| Random Forest | 0.72 | 0.48 | 0.70 | 0.57 | 0.8035 |
| XGBoost | 0.72 | 0.48 | 0.72 | 0.58 | 0.8077 |

> **Recall is the primary metric** for churn prediction — missing a real churner (false negative) is more costly than a false alarm. All three models achieved ~0.80 ROC-AUC, which is strong performance for this dataset size.

### Key Business Insights

- **High-price, early-tenure customers are highest risk:** Churned customers averaged only 18 months tenure vs 38 months for retained customers, while paying $14/month more
- **281 high-risk customers** (churn probability > 70%) isolated from the 1,409-customer test set
- **Month-to-month contracts** have significantly higher churn rates than 1-year or 2-year contracts
- **Fiber optic internet** customers churn more than DSL customers despite higher charges

---

##  How to Run

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. On Google Colab
```python
from google.colab import drive
drive.mount('/content/drive')

# Install additional libraries
!pip install xgboost imbalanced-learn --quiet
```

### 4. Download the dataset
```bash
# Option 1: Manual — download from Kaggle and place in data/raw/
# Option 2: Kaggle API
!pip install kaggle --quiet
!kaggle datasets download -d blastchar/telco-customer-churn
!unzip telco-customer-churn.zip -d data/raw/
```

### 5. Run notebooks in order
```
01_eda.ipynb       → EDA and visualizations
02_features.ipynb  → Feature engineering
03_modeling.ipynb  → Model training and evaluation
```

---

##  Requirements

```
pandas
numpy
scikit-learn
xgboost
imbalanced-learn
matplotlib
seaborn
jupyterlab
sqlalchemy
openpyxl
```

Install all with:
```bash
pip install -r requirements.txt
```

---

##  Power BI Dashboard

The interactive dashboard (`outputs/churn_dashboard.pbix`) includes:

- **5 KPI cards** — Total customers, churn rate, high-risk count, avg monthly charge, avg churn probability
- **Bar chart** — Churn rate by tenure group
- **Scatter chart** — Monthly charges vs tenure colored by churn status (shows $75 vs $61 insight visually)
- **Histogram** — Churn probability distribution across high-risk customers
- **High-risk table** — 281 customers ranked by churn probability with conditional formatting
- **Model metrics table** — Side-by-side comparison of all three models
- **Slicers** — Filter by tenure range, churn probability threshold, and senior citizen status

---

##  Business Recommendations

Based on model outputs and EDA findings:

1. **Target early-tenure, high-charge customers** — Customers in their first 12 months paying above $70/month have the highest churn probability. Offer loyalty discounts at the 6-month mark proactively.

2. **Incentivize longer contracts** — Month-to-month customers churn at significantly higher rates. Offer discounted annual plans during onboarding rather than waiting for churn signals.

3. **Prioritize the 281 flagged customers** — Run a targeted retention campaign on the high-risk list rather than broad outreach, reducing campaign cost while maximizing impact.

4. **Review fiber optic pricing** — Fiber customers show higher churn despite premium pricing, suggesting a perceived value gap that pricing or service quality adjustments could address.

---

## Output Files

| File | Description |
|---|---|
| `outputs/high_risk_customers.csv` | 281 customers with churn probability > 70%, sorted descending |
| `outputs/powerbi_customers.csv` | Full cleaned dataset for dashboard |
| `outputs/powerbi_metrics.csv` | Model performance metrics table |
| `outputs/plots/churn_dist.png` | Churn class distribution |
| `outputs/plots/eda_contract_tenure.png` | Churn by contract type and tenure |
| `outputs/plots/correlation.png` | Feature correlation heatmap |
| `outputs/plots/roc_importance.png` | ROC curves + XGBoost feature importance |

---


*Dataset source: IBM Sample Data — Telco Customer Churn via Kaggle*
