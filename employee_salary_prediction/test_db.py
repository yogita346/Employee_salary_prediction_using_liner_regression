import mysql.connector

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="newgen123",  # Put your MySQL password here if you have one
    database="employee_salary_db"
)

print("Database Connected Successfully")

conn.close()