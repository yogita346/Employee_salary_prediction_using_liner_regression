"""
Employee Salary Prediction - Flask Web App
app.py
"""

import os
import sys
import mysql.connector

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from flask import Flask, render_template, request, jsonify
from model import predict_salary, load_model

app = Flask(__name__)

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="newgen123",
    database="employee_salary_db"
)

cursor = conn.cursor()

_, META = load_model()

DEPARTMENTS = META['unique_dept']
EDUCATIONS = META['unique_edu']
JOB_TITLES = META['unique_title']


@app.route('/')
def index():
    return render_template(
        'index.html',
        departments=DEPARTMENTS,
        educations=EDUCATIONS,
        job_titles=JOB_TITLES
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        salary = predict_salary(
            age=int(data['age']),
            experience=int(data['experience']),
            education=data['education'],
            department=data['department'],
            job_title=data['job_title'],
            performance=int(data['performance']),
            certifications=int(data['certifications'])
        )

        cursor.execute(
            """
            INSERT INTO employee_salary
            (age, experience, education, department, job_title,
             performance, certifications, predicted_salary)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                int(data['age']),
                int(data['experience']),
                data['education'],
                data['department'],
                data['job_title'],
                int(data['performance']),
                int(data['certifications']),
                round(salary, 2)
            )
        )

        conn.commit()

        return jsonify({
            'salary': round(salary, 2),
            'status': 'ok'
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)
