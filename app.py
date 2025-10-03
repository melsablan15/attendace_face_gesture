from flask import Flask, render_template
import pandas as pd

app = Flask(__name__)

@app.route('/')
def home():
    try:
        df = pd.read_csv('Attendance.csv')
        return df.to_html()
    except:
        return "<h2>No attendance records yet</h2>"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
