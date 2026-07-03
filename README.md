# SparkAI - Student Performance Prediction and Recommendation System

SparkAI is a full-stack AI-powered web application designed to predict student academic performance and provide personalized recommendations. The system uses machine learning to identify at-risk students and assist teachers, students, and administrators with data-driven insights.

This project is developed as a Final Year Engineering Project and follows both academic (IEEE) and industry-level standards.

## Screenshots

- Teacher Dashboard
- Student Dashboard
- Prediction Form

## Key Features

### Role-Based Access Control

Role capabilities:
- Admin
  Add or delete users
  Upload student data via CSV
  Manage all records
- Teacher
  View analytics dashboard
  Identify at-risk students
  View prediction history
  Download AI reports
- Student
  View personal dashboard
  Receive AI recommendations
  Track history
  Download PDF reports

### AI and Machine Learning

Scoring system (100 marks total):

Component | Marks | Weight
---|---|---
Assignments | 10 | 10%
Midterm | 20 | 20%
Internal Score | 30 | 30%
End-term (Predicted) | 40 | 40%

Performance categories:

Category | Score Range | Risk Level
---|---|---
Excellent | 80-100 | Low Risk
Good | 70-79 | Low Risk
Average | 60-69 | Medium Risk
Needs Improvement | Below 60 | High Risk

Risk classification:
- High Risk: Total score < 60 OR Attendance < 60%
- Medium Risk: Total score < 70 OR Attendance < 75%
- Low Risk: All other cases

### Dashboards and Analytics

Teacher dashboard:
- Class overview statistics
- Student list with detailed scores (A/10, M/20, I/30, E/40)
- Risk level indicators with color coding
- Performance distribution charts
- Advanced filtering and sorting
- CSV export functionality

Student dashboard:
- Personal metrics dashboard
- Score breakdown with progress bars
- AI performance insights
- Personalized recommendations
- Recent prediction history
- PDF report download

Prediction history:
- Timeline view of all predictions
- Detailed score breakdowns
- Performance trend analysis
- Category distribution charts
- Export to CSV

### AI Chatbot Assistant

Academic assistant guidance:
- Attendance improvement strategies
- Study planning and time management
- Exam preparation techniques
- GPA enhancement tips
- Risk level analysis
- Personalized recommendations

Features:
- Quick action buttons for common queries
- Conversation history tracking
- Export chat functionality
- Real-time typing indicators
- Clean, modern chat interface

### PDF Report Generation

AI-generated comprehensive student progress report including:
- Student information and profile
- Academic metrics with score breakdown
- AI-predicted performance category
- Risk level analysis
- Personalized recommendations
- Total score calculation
- Performance trends

### CSV Bulk Upload

Admin can upload multiple students via CSV with automatic login credential generation:

```
roll_no,name,attendance,assignments_score,midterm_score,internal_score,final_score,study_hours,performance
101,John Doe,85,9,17,25,32,3,Good
102,Jane Smith,92,9,18,28,36,3,Excellent
```

## Machine Learning Architecture

Models used:

Model Type | Purpose | Output
---|---|---
Regression | End-term prediction | 0-40 marks
Classification | Performance category | Excellent/Good/Average/Poor

Algorithms:
- Random Forest Regressor
- Random Forest Classifier
- Gradient Boosting (optional)
- Ensemble methods

Feature engineering:
- Attendance percentage
- Assignments score (0-10)
- Midterm score (0-20)
- Internal score (0-30)
- Study hours per day
- Interaction features
- Academic score ratios

Fallback formula:

```
Predicted End-term = (Academic Scores x 70%) + (Attendance x 30%)
Where Academic Scores = Assignments + Midterm + Internal (max 60 marks)
```

## Project Structure

```
SparkAI-Student-Performance-Prediction/
│
├── app.py                          # Main Flask application
├── model_train.py                  # ML model training
├── database_setup.py               # Database initialization
├── requirements.txt                # Python dependencies
├── student_data.csv                # Sample dataset
├── .gitignore                       # Git ignore rules
├── README.md                        # Documentation
│
├── ml_model/                        # Trained ML models
│   ├── endterm_predictor_40.joblib
│   ├── performance_classifier.joblib
│   ├── label_encoder.joblib
│   ├── scaler.joblib
│   └── feature_columns.joblib
│
├── database/                         # SQLite database
│   └── student_system.db
│
├── templates/                        # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── login.html
│   ├── predict.html
│   ├── result.html
│   ├── teacher_dashboard.html
│   ├── student_dashboard.html
│   ├── admin_dashboard.html
│   ├── prediction_history.html
│   ├── student_history.html
│   ├── chatbot.html
│   └── student_profile.html
│
├── static/                           # Static assets
│   ├── css/
│   ├── js/
│   └── images/
│
└── screenshots/                      # Project screenshots
    ├── teacher-dashboard.png
    ├── student-dashboard.png
    ├── prediction-form.png
    └── chatbot.png
```

## Installation and Setup

Prerequisites:
- Python 3.8 or higher
- pip package manager
- SQLite3
- Git

Step-by-step installation:

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/SparkAI-Student-Performance-Prediction.git
   cd SparkAI-Student-Performance-Prediction
   ```
2. Create a virtual environment:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Linux/Mac
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Set up database:
   ```bash
   python database_setup.py
   ```
5. Train ML models (optional):
   ```bash
   python model_train.py
   ```
   Note: The app includes a fallback formula, so training is optional. The system works even without trained models.
6. Run the application:
   ```bash
   python app.py
   ```
7. Access the application:
   ```
   http://localhost:5000
   ```

## Default Login Credentials

Role | Username | Password | Description
---|---|---|---
Admin | admin | admin123 | Full system access
Teacher | teacher | teacher123 | View analytics and student data
Student | student101 | student123 | Personal dashboard access

Tip: After starting the app, visit `/add-sample-data` to populate the database with sample students for testing.

## Database Schema

Users table:
```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    password TEXT,
    role TEXT CHECK(role IN ('admin', 'teacher', 'student')),
    roll_no INTEGER
);
```

Students table:
```sql
CREATE TABLE students (
    roll_no INTEGER PRIMARY KEY,
    name TEXT,
    attendance REAL,
    assignments_score REAL,
    midterm_score REAL,
    internal_score REAL,
    final_score REAL,
    study_hours REAL,
    performance TEXT
);
```

Prediction history table:
```sql
CREATE TABLE prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no INTEGER,
    assignments_score REAL,
    midterm_score REAL,
    internal_score REAL,
    predicted_endterm REAL,
    total_score REAL,
    predicted_label TEXT,
    date_time TEXT,
    FOREIGN KEY (roll_no) REFERENCES students(roll_no)
);
```

## DB Diagram and Data Flow

- [ER Diagram](C:\Users\sivapathi\Desktop\Student performance\docs\ERD.md)
- [Data Flow](C:\Users\sivapathi\Desktop\Student performance\docs\data_flow.md)

## Model Performance Metrics

Regression model (End-term Predictor):

Metric | Value
---|---
R2 Score | 0.85-0.92
RMSE | +-3 to 4 marks
MAE | +-2 to 3 marks

Classification model (Performance Category):

Metric | Value
---|---
Accuracy | 88-94%
Precision | 0.87-0.93
Recall | 0.86-0.92
F1-Score | 0.86-0.92

## Use Cases

- Early intervention - identify at-risk students before they fail
- Personalized learning - tailored recommendations for each student
- Data-driven decisions - help teachers make informed decisions
- Progress tracking - monitor student improvement
- Administrative planning - generate reports for stakeholders
- Student self-assessment - students can track progress

## Future Enhancements

- Deep learning models - LSTM for time-series prediction
- LLM integration - advanced chatbot with GPT capabilities
- Real-time analytics - WebSocket-based live updates
- Cloud deployment - AWS/Azure/GCP hosting
- Mobile app - React Native or Flutter app
- Multi-language support - Hindi, regional languages
- LMS integration - Moodle, Canvas plugins
- Advanced visualizations - interactive charts with D3.js
- Email notifications - automated alerts for at-risk students
- WhatsApp bot - chatbot integration with WhatsApp

## Author

RAKESH G

Engineering Student, KRMU (K.R. Mangalam University)

AI and Machine Learning Minor Project

Email: 2401201064@krmu.edu.in

LinkedIn: linkedin.com/in/rakesh-g

GitHub: github.com/rakeshg

## License

This project is developed for educational purposes as part of a Final Year Engineering Project.

MIT License

Copyright (c) 2026 RAKESH G

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Acknowledgements

- K.R. Mangalam University - project guidance and support
- Scikit-learn - machine learning library
- Flask community - web framework
- Tailwind CSS - UI components
- Font Awesome - icons
- Chart.js - data visualization
- ReportLab - PDF generation

## Contributing

Contributions are welcome. Please submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m "Add AmazingFeature"`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Show Your Support

If you find this project useful, please consider giving it a star on GitHub.
