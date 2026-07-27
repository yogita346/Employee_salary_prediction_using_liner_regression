"""
Employee Salary Prediction - Multiple Linear Regression Model
src/model.py
"""
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data', 'employee_salary.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'salary_model.pkl')
META_PATH  = os.path.join(os.path.dirname(__file__), '..', 'models', 'model_meta.pkl')


def load_and_preprocess(path=DATA_PATH):
    df = pd.read_csv(path)

    # Encode categoricals
    le_edu   = LabelEncoder()
    le_dept  = LabelEncoder()
    le_title = LabelEncoder()

    df['Education_Enc'] = le_edu.fit_transform(df['Education_Level'])
    df['Department_Enc'] = le_dept.fit_transform(df['Department'])
    df['JobTitle_Enc']  = le_title.fit_transform(df['Job_Title'])

    features = ['Age', 'Years_Experience', 'Education_Enc',
                'Department_Enc', 'JobTitle_Enc',
                'Performance_Score', 'Certifications']

    X = df[features]
    y = df['Salary']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    encoders = {
        'education': le_edu,
        'department': le_dept,
        'job_title':  le_title,
        'scaler':     scaler,
        'feature_cols': features,
        'unique_edu':   list(le_edu.classes_),
        'unique_dept':  list(le_dept.classes_),
        'unique_title': list(le_title.classes_),
    }

    return X_scaled, y, encoders, df


def train_model():
    print("=" * 55)
    print("  Employee Salary Prediction — Multiple Linear Regression")
    print("=" * 55)

    X, y, encoders, df = load_and_preprocess()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)
    cv   = cross_val_score(model, X, y, cv=5, scoring='r2')

    print(f"\n📊 Model Evaluation Metrics")
    print(f"   MAE  : ₹{mae:,.2f}")
    print(f"   RMSE : ₹{rmse:,.2f}")
    print(f"   R²   : {r2:.4f}  ({r2*100:.2f}%)")
    print(f"   CV R²: {cv.mean():.4f} ± {cv.std():.4f}")

    print(f"\n📈 Feature Coefficients")
    cols = ['Age', 'Experience', 'Education', 'Department', 'Job Title',
            'Performance', 'Certifications']
    for c, coef in zip(cols, model.coef_):
        print(f"   {c:<18}: {coef:>10,.2f}")
    print(f"   {'Intercept':<18}: {model.intercept_:>10,.2f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(META_PATH, 'wb') as f:
        pickle.dump(encoders, f)

    print(f"\n✅ Model saved → {MODEL_PATH}")

    meta = {
        'mae': mae, 'rmse': rmse, 'r2': r2,
        'cv_mean': cv.mean(), 'cv_std': cv.std(),
        'n_samples': len(y),
        'coefficients': dict(zip(cols, model.coef_)),
        'intercept': model.intercept_
    }
    return model, encoders, meta


def load_model():
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(META_PATH, 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders


def predict_salary(age, experience, education, department, job_title,
                   performance, certifications):
    model, encoders = load_model()

    edu_enc   = encoders['education'].transform([education])[0]
    dept_enc  = encoders['department'].transform([department])[0]
    title_enc = encoders['job_title'].transform([job_title])[0]

    row = np.array([[age, experience, edu_enc, dept_enc,
                     title_enc, performance, certifications]])

    row_scaled = encoders['scaler'].transform(row)
    salary     = model.predict(row_scaled)[0]
    return max(0, salary)


if __name__ == '__main__':
    train_model()
