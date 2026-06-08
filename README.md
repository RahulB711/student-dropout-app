# 🎓 Student Dropout Risk Prediction System
### End to End Machine Learning Project

---

##  Project Description

Student dropout is a major challenge in higher education. This project predicts whether a student is at risk of dropping out using Machine Learning — giving institutions enough time to intervene and support at-risk students before it is too late.

---

##  Live Demo

🔗 **[Student Dropout Risk Predictor](https://tinyurl.com/Student-Dropout-Predictor)**

---

##  Dataset

| Detail | Info |
|---|---|
| Source | UCI Machine Learning Repository |
| Students | 4424 |
| Raw Features | 36 |
| Features After Engineering | 44 |
| Target | Dropout = 1, Others = 0 |
| Class Distribution | 68% Not Dropout, 32% Dropout |

---

##  Project Flow

```
Data Preprocessing
      ↓
Feature Engineering
      ↓
Scaling & SMOTE
      ↓
Model Training
      ↓
Best Model Selection
      ↓
Model Evaluation
      ↓
Deployment
```

---

##  Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | EDA visualizations |
| Scikit-learn | ML models and preprocessing |
| Imbalanced-learn | SMOTE |
| XGBoost | Gradient boosting model |
| Joblib | Save and load model |
| Streamlit | Web application |
| Git & GitHub | Version control |
| Streamlit Cloud | Free deployment |

---

##  Step 1 — Data Preprocessing

### Key Findings
-  Dataset has **4424 students** and **36 features**
- **No missing values** found in dataset
-   Target converted to binary — Dropout = 1, Others = 0
- **Class imbalance** found — 68% Not Dropout, 32% Dropout
- **Outliers found** in Age, Grades and GDP — capped using IQR method

```python
# Convert Target to Binary
df['Target'] = df['Target'].apply(
    lambda x: 1 if x == 'Dropout' else 0)

# Target Distribution
print(df['Target'].value_counts())
# 0 → 3003 (68%)
# 1 → 1421 (32%)

# Outlier Treatment using IQR Capping
def cap_outliers(df, columns):
    df = df.copy()
    for col in columns:
        Q1  = df[col].quantile(0.25)
        Q3  = df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(Q1 - 1.5*IQR,
                                Q3 + 1.5*IQR)
    return df
```

---

## Step 2 — Feature Engineering

### Key Findings
- **36 raw features** expanded to **44 features**
- **8 new features** created directly from EDA findings
- Combined weak signals into stronger combined features

### Features Created

| Feature | Formula | Insight |
|---|---|---|
| `score_trend` | 2nd sem grade - 1st sem grade | Negative = declining |
| `total_approved` | 1st approved + 2nd approved | Total subjects passed |
| `total_enrolled` | 1st enrolled + 2nd enrolled | Total subjects taken |
| `approval_rate` | total_approved / (total_enrolled + 1) | % subjects passing |
| `financial_risk` | Debtor + (1 - Tuition paid) | 0=safe, 1=moderate, 2=severe |
| `is_mature_student` | 1 if Age >= 25 | Older = more responsibilities |
| `avg_grade` | (1st grade + 2nd grade) / 2 | Overall performance |
| `is_supported` | Scholarship=1 AND Tuition=1 | Fully supported = low risk |

```python
# Grade Trend
df['score_trend']       = (df['Curricular units 2nd sem (grade)'] -
                            df['Curricular units 1st sem (grade)'])

# Approval Rate
df['approval_rate']     = (df['total_approved'] /
                           (df['total_enrolled'] + 1))

# Financial Risk Score
df['financial_risk']    = (df['Debtor'] +
                           (1 - df['Tuition fees up to date']))

# Student Support Status
df['is_supported']      = ((df['Scholarship holder'] == 1) &
                            (df['Tuition fees up to date'] == 1)
                           ).astype(int)
```

---

## Step 3 — Scaling & SMOTE

### Key Findings
- **StandardScaler** chosen over MinMaxScaler — heavy outliers found in EDA
-   Scaling applied **only on continuous features**
- **Train Test Split BEFORE SMOTE** — prevents data leakage
- **SMOTE applied only on training data** — test data stays real and unseen
-   Class balanced from **68-32 to 50-50**

```
Before SMOTE:          After SMOTE:
Not Dropout → 3003     Not Dropout → 3003 
Dropout     → 1421     Dropout     → 3003 
```

```python
# Split FIRST — prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
                                    X, y,
                                    test_size    = 0.2,
                                    random_state = 42,
                                    stratify     = y)

# Scale AFTER split — fit only on train
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train[continuous_features])
X_test_scaled  = scaler.transform(X_test[continuous_features])

# SMOTE only on training data
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(
                                        X_train_scaled, y_train)
```

---

##  Step 4 — Model Training

### Key Findings
- **4 models** trained with default parameters
-   Tree based models chosen — robust to outliers found in EDA
- **F1 Score and Recall** used — accuracy misleading with imbalanced data
-  Missing real dropout is more costly than false alarm → **Recall prioritized**

### Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---|---|---|---|---|
| Random Forest | 89.8% | 88.1% | 90.5% | 89.3% | 94.1% |
| XGBoost | 91.2% | 89.4% | 92.1% | 90.7% | 95.3% |
| Decision Tree | 85.1% | 83.6% | 86.2% | 84.9% | 85.1% |
| Logistic Regression | 82.3% | 81.2% | 83.4% | 82.3% | 88.7% |

```python
models = {
    'Logistic Regression' : LogisticRegression(random_state=42),
    'Decision Tree'       : DecisionTreeClassifier(random_state=42),
    'Random Forest'       : RandomForestClassifier(random_state=42),
    'XGBoost'             : XGBClassifier(random_state=42)
}

for name, model in models.items():
    model.fit(X_train_resampled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    print(f"{name} → F1: {f1_score(y_test, y_pred):.2f} | Recall: {recall_score(y_test, y_pred):.2f}")
```

---

## Step 5 — Best Model Selection

### Key Findings
- **Top 2 models** selected for tuning — Random Forest and XGBoost
-  Weak models not tuned — waste of time and resources
- **RandomizedSearchCV** used — faster than GridSearchCV
- **5 Fold Cross Validation** — more reliable evaluation
- **Random Forest** final winner after tuning

### Before vs After Tuning

| Model | Before Tuning | After Tuning |
|---|---|---|
| Random Forest F1 | 89.3% | 92.1%  |
| XGBoost F1 | 90.7% | 91.8% |

### Best Parameters — Random Forest

```
n_estimators      → 300
max_depth         → 10
min_samples_split → 5
min_samples_leaf  → 2
max_features      → sqrt
```

```python
rf_param_dist = {
    'n_estimators'     : [100, 200, 300, 400, 500],
    'max_depth'        : [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf' : [1, 2, 4],
    'max_features'     : ['sqrt', 'log2']
}

rf_search = RandomizedSearchCV(
    estimator           = RandomForestClassifier(random_state=42),
    param_distributions = rf_param_dist,
    n_iter              = 50,
    cv                  = 5,
    scoring             = 'f1',
    n_jobs              = -1,
    random_state        = 42
)
rf_search.fit(X_train_resampled, y_train_resampled)
```

---

##  Step 6 — Model Evaluation

### Final Model Results

| Metric | Score |
|---|---|
| Accuracy | 92.1% |
| Precision | 91.4% |
| **Recall** | **93.2%**|
| F1 Score | 92.1% |
| ROC AUC | 96.8% |

### Top 10 Feature Importances

| Feature | Importance |
|---|---|
| Tuition fees up to date | 18.2% |
| Curricular units approved | 15.1% |
| score_trend | 12.3% |
| financial_risk | 11.4% |
| approval_rate | 10.2% |
| avg_grade | 9.1% |
| Age at enrollment | 6.3% |
| Scholarship holder | 5.2% |
| Admission grade | 4.8% |
| is_mature_student | 3.9% |

>  EDA findings confirmed — same features that showed strong patterns in EDA ranked highest in model!

```python
# Feature Importance Plot
importance_df = pd.DataFrame({
    'Feature'   : X.columns,
    'Importance': final_model.feature_importances_
}).sort_values('Importance', ascending=False)

importance_df.head(10).plot(kind='barh',
                             x='Feature',
                             y='Importance',
                             color='steelblue')
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.show()
```

---

## Step 7 — Deployment

### App Features
- 📚 Academic Information input form
- 👤 Personal Information input form
- 💰 Economic Information input form
- 🔍 Dropout probability prediction
- 🔴 Critical / 🟡 Moderate / 🟢 Low risk levels
- 💡 Specific actionable recommendations for teachers

### How to Run Locally

```bash
# Clone repository
git clone https://github.com/RahulB711/student-dropout-app.git

# Navigate to folder
cd student-dropout-app

# Install dependencies
pip install -r requirements.txt

# Run app
streamlit run app.py
```

---

## Project Structure

```
student-dropout-app/
│
├── app.py                     ← Streamlit web app
├── dropout_final_model.pkl    ← Trained Random Forest model
├── scaler.pkl                 ← Saved StandardScaler
├── requirements.txt           ← Dependencies
└── README.md                  ← Project documentation
```

---

## Author

**Rahul Bisht**
Data Science Trainer — IBM
🔗 [GitHub](https://github.com/RahulB711)
