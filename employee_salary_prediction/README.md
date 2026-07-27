# 💼 Employee Salary Prediction
### Multiple Linear Regression · Python · scikit-learn

---

## 📁 Project Structure

```
employee_salary_prediction/
├── data/
│   ├── generate_data.py        # Synthetic dataset generator
│   └── employee_salary.csv     # Dataset (1000 records)
├── models/
│   ├── salary_model.pkl        # Trained MLR model
│   └── model_meta.pkl          # Encoders & scaler
├── notebooks/
│   └── salary_prediction.ipynb # Full EDA + training notebook
├── src/
│   ├── model.py                # Training, saving, prediction
│   └── eda.py                  # Exploratory Data Analysis
├── static/                     # EDA charts (PNG)
├── templates/
│   └── index.html              # Flask web UI
├── app.py                      # Flask web application
├── requirements.txt
└── README.md
```

---

## ⚙️ Features Used

| Feature            | Type        | Description                    |
|--------------------|-------------|--------------------------------|
| Age                | Numerical   | Employee age                   |
| Years_Experience   | Numerical   | Years of work experience       |
| Education_Level    | Categorical | High School / Bachelor / Master / PhD |
| Department         | Categorical | Engineering, Finance, etc.     |
| Job_Title          | Categorical | Junior → Director              |
| Performance_Score  | Numerical   | Rating 1–5                     |
| Certifications     | Numerical   | Number of certifications       |

**Target**: `Salary` (Annual, in ₹)

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python data/generate_data.py
```

### 3. Train the model
```bash
python src/model.py
```

### 4. Run EDA (generates charts)
```bash
python src/eda.py
```

### 5. Launch the web app
```bash
python app.py
# Visit http://127.0.0.1:5000
```

### 6. Jupyter notebook
```bash
jupyter notebook notebooks/salary_prediction.ipynb
```

---

## 📊 Model Performance

| Metric      | Value         |
|-------------|---------------|
| Algorithm   | Multiple Linear Regression |
| R² Score    | ~0.49         |
| MAE         | ₹10,074       |
| RMSE        | ₹13,125       |
| CV R² (5-fold) | 0.41 ± 0.07 |

---

## 📈 MLR Equation

```
Salary = β₀ + β₁·Age + β₂·Experience + β₃·Education
       + β₄·Department + β₅·JobTitle
       + β₆·Performance + β₇·Certifications
```

---

## 🛠️ Tech Stack

- **Python 3.11**
- **scikit-learn** — MLR model, preprocessing, metrics
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Visualization
- **Flask** — Web application
- **pickle** — Model persistence
