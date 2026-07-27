"""
Employee Salary Prediction - Exploratory Data Analysis
src/eda.py
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'employee_salary.csv')
OUT_DIR   = os.path.join(os.path.dirname(__file__), '..', 'static')
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style='darkgrid', palette='muted')
plt.rcParams.update({'figure.dpi': 120, 'font.family': 'DejaVu Sans'})


def run_eda():
    df = pd.read_csv(DATA_PATH)
    print("Shape:", df.shape)
    print(df.describe())
    print("\nMissing values:\n", df.isnull().sum())

    # 1. Salary distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(df['Salary'], bins=40, kde=True, color='steelblue', ax=ax)
    ax.set_title('Salary Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Salary (₹)')
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'salary_distribution.png'))
    plt.close()

    # 2. Salary by Department
    fig, ax = plt.subplots(figsize=(10, 5))
    dept_order = df.groupby('Department')['Salary'].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x='Department', y='Salary', order=dept_order,
                palette='Set2', ax=ax)
    ax.set_title('Salary by Department', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'salary_by_department.png'))
    plt.close()

    # 3. Salary vs Experience (scatter)
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(df['Years_Experience'], df['Salary'],
                    c=df['Performance_Score'], cmap='RdYlGn',
                    alpha=0.6, edgecolors='none', s=40)
    plt.colorbar(sc, ax=ax, label='Performance Score')
    m, b = np.polyfit(df['Years_Experience'], df['Salary'], 1)
    x_line = np.linspace(0, 30, 100)
    ax.plot(x_line, m * x_line + b, 'r--', linewidth=2, label='Trend')
    ax.set_xlabel('Years of Experience')
    ax.set_ylabel('Salary (₹)')
    ax.set_title('Salary vs Experience', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'salary_vs_experience.png'))
    plt.close()

    # 4. Salary by Education Level
    fig, ax = plt.subplots(figsize=(8, 5))
    edu_order = ['High School', 'Bachelor', 'Master', 'PhD']
    sns.violinplot(data=df, x='Education_Level', y='Salary',
                   order=edu_order, palette='coolwarm', ax=ax)
    ax.set_title('Salary by Education Level', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'salary_by_education.png'))
    plt.close()

    # 5. Correlation heatmap
    num_cols = ['Age', 'Years_Experience', 'Performance_Score', 'Certifications', 'Salary']
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, ax=ax)
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'correlation_heatmap.png'))
    plt.close()

    print("\n✅ EDA charts saved to static/")


if __name__ == '__main__':
    run_eda()
