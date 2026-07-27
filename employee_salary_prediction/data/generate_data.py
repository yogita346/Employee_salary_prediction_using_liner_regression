"""
Generate synthetic employee salary dataset for training the ML model.
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

departments = ['Engineering', 'Marketing', 'Finance', 'HR', 'Sales', 'Operations']
dept_base = {'Engineering': 15000, 'Finance': 12000, 'Marketing': 10000,
             'Sales': 9000, 'Operations': 8000, 'HR': 8500}

education_levels = ['High School', 'Bachelor', 'Master', 'PhD']
edu_bonus = {'High School': 0, 'Bachelor': 5000, 'Master': 12000, 'PhD': 20000}

job_titles = ['Junior', 'Mid-Level', 'Senior', 'Lead', 'Manager', 'Director']
title_bonus = {'Junior': 0, 'Mid-Level': 8000, 'Senior': 18000,
               'Lead': 25000, 'Manager': 30000, 'Director': 50000}

dept_col       = np.random.choice(departments, n)
edu_col        = np.random.choice(education_levels, n, p=[0.1, 0.45, 0.35, 0.10])
title_col      = np.random.choice(job_titles, n, p=[0.20, 0.25, 0.25, 0.15, 0.10, 0.05])
experience     = np.random.randint(0, 30, n)
age            = 22 + experience + np.random.randint(0, 5, n)
performance    = np.random.randint(1, 6, n)        # 1–5
certifications = np.random.randint(0, 8, n)

base_salary = np.array([dept_base[d] for d in dept_col])
edu_add     = np.array([edu_bonus[e] for e in edu_col])
title_add   = np.array([title_bonus[t] for t in title_col])

salary = (base_salary + edu_add + title_add
          + experience * 1200
          + performance * 3000
          + certifications * 500
          + np.random.normal(0, 2000, n))

salary = np.clip(salary, 20000, 250000).astype(int)

df = pd.DataFrame({
    'Age': age,
    'Years_Experience': experience,
    'Education_Level': edu_col,
    'Department': dept_col,
    'Job_Title': title_col,
    'Performance_Score': performance,
    'Certifications': certifications,
    'Salary': salary
})

df.to_csv('employee_salary.csv', index=False)
print(f"Dataset created: {df.shape}")
print(df.describe())
