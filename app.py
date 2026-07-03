from pathlib import Path
from typing import Dict

import joblib
import pandas as pd
from io import BytesIO
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, session, send_file, flash
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from werkzeug.security import generate_password_hash, check_password_hash

from model_train import FEATURES, train_and_save
from recommendations import generate_recommendations
from db import (
    init_db,
    create_user,
    get_user,
    upsert_students_from_csv,
    list_students,
    get_student,
    get_student_base,
    upsert_student,
    delete_student,
    add_prediction_history,
    get_prediction_history,
    update_student_performance,
    update_user_password,
    reset_all_performance,
    add_reflection,
    get_reflections,
    get_latest_reflections,
    update_reflection_status,
    update_teacher_note,
)


BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "xgb_model.joblib"
LABEL_ENCODER_PATH = BASE_DIR / "models" / "label_encoder.joblib"

app = Flask(__name__)
app.secret_key = "student-performance-secret"


def ensure_model():
    if MODEL_PATH.exists() and LABEL_ENCODER_PATH.exists():
        return
    # Train and save the model artifacts if they are missing
    train_and_save()


def ensure_db():
    init_db()


def risk_level(pass_probability: float) -> str:
    if pass_probability >= 0.7:
        return "Low"
    if pass_probability >= 0.4:
        return "Medium"
    return "High"


def grade_from_probability(pass_probability: float) -> str:
    if pass_probability >= 0.85:
        return "A"
    if pass_probability >= 0.7:
        return "B"
    if pass_probability >= 0.55:
        return "C"
    if pass_probability >= 0.4:
        return "D"
    return "F"


def performance_label_from_score(total_score: float) -> str:
    if total_score >= 50:
        return "Excellent"
    if total_score >= 40:
        return "Good"
    if total_score >= 30:
        return "Average"
    return "Needs Improvement"


def heuristic_pass_probability(inputs: dict, maxes: dict | None = None) -> float:
    # Simple weighted heuristic fallback (0-1 range) with normalization
    maxes = maxes or {}
    attendance_max = maxes.get("attendance", 100)
    internal_max = maxes.get("internal", 50)
    assignment_max = maxes.get("assignment", 50)
    study_hours_max = maxes.get("study_hours", 40)
    previous_max = maxes.get("previous", 100)

    attendance = inputs.get("attendance", 0) / max(attendance_max, 1)
    internal = inputs.get("internal_marks", 0) / max(internal_max, 1)
    assignment = inputs.get("assignment_scores", 0) / max(assignment_max, 1)
    study_hours = inputs.get("study_hours", 0) / max(study_hours_max, 1)
    previous = inputs.get("previous_semester_marks", 0) / max(previous_max, 1)

    raw_score = (
        0.25 * attendance
        + 0.2 * internal
        + 0.2 * assignment
        + 0.15 * study_hours
        + 0.2 * previous
    )
    return max(0.0, min(1.0, raw_score))


def safe_predict_probability(df: pd.DataFrame, inputs: dict, maxes: dict | None = None) -> float:
    try:
        if MODEL_PATH.exists() and LABEL_ENCODER_PATH.exists():
            model = joblib.load(MODEL_PATH)
            label_encoder = joblib.load(LABEL_ENCODER_PATH)
            proba = model.predict_proba(df)[0]
            pass_index = list(label_encoder.classes_).index("Pass")
            value = float(proba[pass_index])
            if 0 <= value <= 1:
                return value
    except Exception:
        pass
    return heuristic_pass_probability(inputs, maxes=maxes)


def student_inputs_from_row(student_row) -> dict:
    return {
        "attendance": float(student_row["attendance"] or 0),
        "internal_marks": float(student_row["internal_score"] or 0),
        "assignment_scores": float(student_row["assignments_score"] or 0),
        "study_hours": float(student_row["study_hours"] or 0),
        "previous_semester_marks": 0,
    }


def parse_form(form: Dict[str, str]) -> Dict[str, float]:
    # Convert form inputs to numeric values for prediction
    return {
        "attendance": float(form.get("attendance", 0)),
        "internal_marks": float(form.get("internal_marks", 0)),
        "assignment_scores": float(form.get("assignment_scores", 0)),
        "study_hours": float(form.get("study_hours", 0)),
        "previous_semester_marks": float(form.get("previous_semester_marks", 0)),
    }


@app.route("/")
def index():
    # Redirect to role-based dashboard; manual input page removed
    role = session.get("role")
    if role == "admin":
        return redirect(url_for("admin_dashboard"))
    if role == "teacher":
        return redirect(url_for("teacher_dashboard"))
    if role == "student":
        return redirect(url_for("student_dashboard"))
    return redirect(url_for("login"))


@app.route("/download")
def download():
    report_data = session.get("last_report")
    report_text = session.get("last_report_text")
    if not report_data and not report_text:
        return redirect(url_for("index"))

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    if report_data:
        draw_pdf_report(pdf, report_data, width, height)
    else:
        # Fallback to plain text if structured data is missing
        y = height - 50
        for line in report_text.splitlines():
            if y < 50:
                pdf.showPage()
                y = height - 50
            pdf.drawString(50, y, line)
            y -= 18
        pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name="recommendation_report.pdf",
        mimetype="application/pdf",
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    ensure_db()
    error = None
    if request.method == "POST":
        role = request.form.get("role", "").strip().lower()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        user = get_user(username)
        if user and user["role"] == role and check_password_hash(user["password_hash"], password):
            session["user"] = user["username"]
            session["role"] = user["role"]
            session["roll_no"] = user["roll_no"]
            if user["role"] == "admin":
                return redirect(url_for("admin_dashboard"))
            if user["role"] == "teacher":
                return redirect(url_for("teacher_dashboard"))
            return redirect(url_for("student_dashboard"))
        error = "Invalid username or password."

    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    ensure_db()
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if len(username) < 3 or len(password) < 4:
            error = "Username or password too short."
        else:
            created = create_user(username, generate_password_hash(password), "student", None)
            if created:
                session["user"] = username
                session["role"] = "student"
                return redirect(url_for("student_dashboard"))
            error = "Username already exists."

    return render_template("register.html", error=error)


@app.route("/logout")
def logout():
    session.pop("user", None)
    session.pop("role", None)
    session.pop("roll_no", None)
    session.pop("last_report_text", None)
    session.pop("last_report", None)
    session.pop("last_credentials_csv", None)
    session.pop("last_credentials_list", None)
    session.pop("last_history_ts", None)
    session.pop("last_history_roll_no", None)
    session.pop("last_prediction", None)
    session.pop("last_prediction_roll", None)
    session.pop("prediction_ready", None)
    return redirect(url_for("login"))


@app.before_request
def require_login():
    public_paths = {"/login", "/register"}
    if request.path.startswith("/static"):
        return None
    if request.path in public_paths:
        return None
    if "user" not in session:
        return redirect(url_for("login"))
    ensure_db()
    return None


def require_role(allowed: set[str]):
    role = session.get("role")
    if role not in allowed:
        return redirect(url_for("index"))
    return None


@app.route("/admin")
def admin_dashboard():
    guard = require_role({"admin"})
    if guard:
        return guard
    credentials = session.get("last_credentials_list", [])
    students = list_students()
    # Ensure all students have performance labels for admin view
    updated = False
    for s in students:
        if not s["performance"]:
            label = performance_label_from_score(
                s["assignments_score"]
                + s["midterm_score"]
                + s["internal_score"]
            )
            update_student_performance(s["roll_no"], label)
            updated = True
    if updated:
        students = list_students()
    return render_template(
        "admin_dashboard.html",
        user=session.get("user"),
        students=students,
        credentials=credentials,
    )


@app.route("/admin/reset-password", methods=["POST"])
def admin_reset_password():
    guard = require_role({"admin"})
    if guard:
        return guard
    username = request.form.get("username", "").strip()
    new_password = request.form.get("new_password", "").strip()
    if len(new_password) < 4:
        flash("Password too short.")
        return redirect(url_for("admin_dashboard"))
    updated = update_user_password(username, generate_password_hash(new_password))
    if updated:
        flash("Password reset successful.")
    else:
        flash("User not found.")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/reset-performance", methods=["POST"])
def admin_reset_performance():
    guard = require_role({"admin"})
    if guard:
        return guard
    reset_all_performance()
    flash("All performance labels reset to Pending.")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/export-csv")
def admin_export_csv():
    guard = require_role({"admin"})
    if guard:
        return guard
    students = list_students()
    csv_lines = [
        "roll_no,name,attendance,assignments_score,unit_test_score,internal_score,study_hours,performance"
    ]
    for s in students:
        csv_lines.append(
            f"{s['roll_no']},{s['name']},{s['attendance']},{s['assignments_score']},"
            f"{s['midterm_score']},{s['internal_score']},{s['study_hours']},{s['performance']}"
        )
    buffer = BytesIO("\n".join(csv_lines).encode("utf-8"))
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name="students_export.csv",
        mimetype="text/csv",
    )


@app.route("/admin/add-student", methods=["POST"])
def admin_add_student():
    guard = require_role({"admin"})
    if guard:
        return guard
    record = _parse_student_form(request.form)
    upsert_student(record)
    flash("Student record saved.")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/update-student/<int:roll_no>", methods=["POST"])
def admin_update_student(roll_no: int):
    guard = require_role({"admin"})
    if guard:
        return guard
    record = _parse_student_form(request.form)
    record["roll_no"] = roll_no
    upsert_student(record)
    flash("Student record updated.")
    return redirect(url_for("admin_dashboard"))


@app.route("/admin/delete-student/<int:roll_no>", methods=["POST"])
def admin_delete_student(roll_no: int):
    guard = require_role({"admin"})
    if guard:
        return guard
    delete_student(roll_no)
    flash("Student record deleted.")
    return redirect(url_for("admin_dashboard"))


def _parse_student_form(form) -> dict:
    return {
        "roll_no": int(form.get("roll_no", 0)),
        "name": form.get("name", "").strip(),
        "attendance": float(form.get("attendance", 0)),
        "assignments_score": float(form.get("assignments_score", 0)),
        "midterm_score": float(form.get("midterm_score", 0)),
        "internal_score": float(form.get("internal_score", 0)),
        "study_hours": float(form.get("study_hours", 0)),
        "performance": "",
    }


@app.route("/upload-csv", methods=["GET", "POST"])
def upload_csv():
    ensure_db()
    guard = require_role({"admin"})
    if guard:
        return guard
    if request.method == "POST":
        file = request.files.get("csv_file")
        if not file or file.filename == "":
            flash("Please select a CSV file.")
            return redirect(url_for("upload_csv"))
        try:
            created, updated, accounts = upsert_students_from_csv(file.stream)
            flash(f"Upload complete. Created: {created}, Updated: {updated}.")
            if accounts:
                csv_lines = ["username,password,roll_no"]
                for acc in accounts:
                    csv_lines.append(
                        f"{acc['username']},{acc['password']},{acc['roll_no']}"
                    )
                session["last_credentials_csv"] = "\n".join(csv_lines)
                session["last_credentials_list"] = accounts
                flash("Student login accounts created. Download credentials below.")
        except ValueError as exc:
            flash(str(exc))
        return redirect(url_for("upload_csv"))

    return render_template("upload_csv.html")


@app.route("/download-credentials")
def download_credentials():
    guard = require_role({"admin"})
    if guard:
        return guard
    creds = session.get("last_credentials_csv")
    if not creds:
        return redirect(url_for("upload_csv"))
    buffer = BytesIO(creds.encode("utf-8"))
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name="student_credentials.csv",
        mimetype="text/csv",
    )


@app.route("/teacher")
def teacher_dashboard():
    guard = require_role({"teacher", "admin"})
    if guard:
        return guard
    students = list_students()
    updated = False
    for s in students:
        if not s["performance"]:
            label = performance_label_from_score(
                s["assignments_score"]
                + s["midterm_score"]
                + s["internal_score"]
            )
            update_student_performance(s["roll_no"], label)
            updated = True
    if updated:
        students = list_students()
    reflections = get_latest_reflections(limit=15)
    completed_goals = sum(1 for r in reflections if r["status"] == "Completed")
    pending_goals = sum(1 for r in reflections if r["status"] != "Completed")
    high_risk_students = [s for s in students if (s["performance"] or "") == "Needs Improvement"]
    low_attendance_students = [s for s in students if float(s["attendance"] or 0) < 75]
    return render_template(
        "teacher_dashboard.html",
        user=session.get("user"),
        students=students,
        reflections=reflections,
        completed_goals=completed_goals,
        pending_goals=pending_goals,
        high_risk_students=high_risk_students,
        low_attendance_students=low_attendance_students,
    )


@app.route("/teacher/note/<int:roll_no>", methods=["POST"])
def teacher_update_note(roll_no: int):
    guard = require_role({"teacher", "admin"})
    if guard:
        return guard
    note = request.form.get("teacher_note", "").strip()
    update_teacher_note(roll_no, note)
    flash("Teacher note updated.")
    return redirect(url_for("teacher_dashboard"))


@app.route("/teacher/export-csv")
def teacher_export_csv():
    guard = require_role({"teacher", "admin"})
    if guard:
        return guard
    students = list_students()
    csv_lines = [
        "roll_no,name,attendance,assignments_score,unit_test_score,internal_score,study_hours,performance"
    ]
    for s in students:
        csv_lines.append(
            f"{s['roll_no']},{s['name']},{s['attendance']},{s['assignments_score']},"
            f"{s['midterm_score']},{s['internal_score']},{s['study_hours']},{s['performance']}"
        )
    buffer = BytesIO("\n".join(csv_lines).encode("utf-8"))
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name="students_export.csv",
        mimetype="text/csv",
    )


@app.route("/student", methods=["GET", "POST"])
def student_dashboard():
    guard = require_role({"student"})
    if guard:
        return guard
    roll_no = session.get("roll_no")
    student = get_student(roll_no) if roll_no else None
    student_base = get_student_base(roll_no) if roll_no else None
    prediction = None
    pass_probability = None
    grade = None
    risk = None
    recommendations = None

    # Auto-run prediction if student data exists
    history = []
    reflections = get_reflections(roll_no, limit=10) if roll_no else []
    performance_label_for_view = None
    last_pred = session.get("last_prediction")
    last_pred_roll = session.get("last_prediction_roll")
    if session.get("prediction_ready") and last_pred and last_pred_roll == roll_no:
        prediction = last_pred.get("prediction")
        pass_probability = last_pred.get("pass_probability")
        grade = last_pred.get("grade")
        risk = last_pred.get("risk")
        recommendations = last_pred.get("recommendations")
        performance_label_for_view = last_pred.get("performance_label")
        history = get_prediction_history(roll_no, limit=10) if prediction else []

    if request.method == "POST":
        action = request.form.get("action")
        if action == "reflect":
            goal = request.form.get("goal", "").strip()
            feedback = request.form.get("feedback", "").strip()
            if roll_no and (goal or feedback):
                add_reflection(roll_no, goal, feedback, datetime.now().strftime("%Y-%m-%d %H:%M"))
            return redirect(url_for("student_dashboard"))
        if action == "complete_goal":
            reflection_id = int(request.form.get("reflection_id", "0"))
            if roll_no and reflection_id:
                update_reflection_status(reflection_id, roll_no, "Completed")
            return redirect(url_for("student_dashboard"))

    if student_base and request.method == "POST":
        input_data = student_inputs_from_row(student_base)
        df = pd.DataFrame([input_data], columns=FEATURES)

        assignments = float(student_base["assignments_score"] or 0)
        unit_test = float(student_base["midterm_score"] or 0)
        internal = float(student_base["internal_score"] or 0)
        total_score = assignments + unit_test + internal
        # Rule-based score (10/20/30) for stable, accurate outcomes
        pass_probability = (total_score / 60.0) if total_score else 0.0
        prediction = "Pass" if total_score >= 36 else "Fail"
        grade = grade_from_probability(pass_probability)
        # Risk classification using total score + attendance thresholds
        if total_score < 36 or student_base["attendance"] < 60:
            risk = "High"
        elif total_score < 42 or student_base["attendance"] < 75:
            risk = "Medium"
        else:
            risk = "Low"
        recommendations = generate_recommendations(
            input_data, prediction, risk, pass_probability
        )

        # Derive performance label from probability
        assignments = float(student_base["assignments_score"] or 0)
        unit_test = float(student_base["midterm_score"] or 0)
        internal = float(student_base["internal_score"] or 0)
        total_score = assignments + unit_test + internal
        performance_label = performance_label_from_score(total_score)

        update_student_performance(roll_no, performance_label)

        total_score_value = None if total_score == 0 else float(total_score)

        # Avoid duplicate history entries on every refresh
        last_ts = session.get("last_history_ts")
        last_roll = session.get("last_history_roll_no")
        allow_history = True
        if last_ts and last_roll == roll_no:
            try:
                last_time = datetime.strptime(last_ts, "%Y-%m-%d %H:%M")
                if datetime.now() - last_time < timedelta(minutes=5):
                    allow_history = False
            except Exception:
                pass

        if allow_history:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            add_prediction_history(
                roll_no,
                assignments,
                unit_test,
                internal,
                0.0,
                total_score_value,
                performance_label,
                now_str,
            )
            session["last_history_ts"] = now_str
            session["last_history_roll_no"] = roll_no

        report_lines = [
            "Student Performance Recommendation Report",
            "----------------------------------------",
            f"Prediction: {prediction}",
            f"Expected Grade: {grade}",
            f"Risk Level: {risk}",
            f"Pass Probability: {pass_probability:.2f}",
            "",
            "Recommendations:",
        ]
        for item in recommendations["suggestions"]:
            report_lines.append(f"- {item}")
        report_lines.append("")
        report_lines.append(f"Decision Support: {recommendations['decision']}")
        session["last_report_text"] = "\n".join(report_lines)
        session["last_report"] = {
            "username": session.get("user", "student"),
            "student_name": student["name"] if student else "",
            "roll_no": student["roll_no"] if student else roll_no,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "prediction": prediction,
            "grade": grade,
            "risk": risk,
            "performance_label": performance_label,
            "pass_probability": pass_probability,
            "inputs": input_data,
            "suggestions": recommendations["suggestions"],
            "decision": recommendations["decision"],
        }
        session["last_prediction"] = {
            "prediction": prediction,
            "grade": grade,
            "risk": risk,
            "pass_probability": pass_probability,
            "recommendations": recommendations,
            "performance_label": performance_label,
        }
        session["last_prediction_roll"] = roll_no
        session["prediction_ready"] = True
        return redirect(url_for("student_dashboard"))

    return render_template(
        "student_dashboard.html",
        user=session.get("user"),
        student=student_base or student,
        prediction=prediction,
        pass_probability=pass_probability,
        grade=grade,
        risk=risk,
        recommendations=recommendations,
        history=history if prediction else [],
        reflections=reflections,
        performance_label=performance_label_for_view if prediction else None,
    )


@app.route("/predict")
def predict_page():
    return render_template("predict.html")


@app.route("/result")
def result_page():
    return render_template("result.html")


@app.route("/prediction-history")
def prediction_history():
    return render_template("prediction_history.html")


@app.route("/student-history")
def student_history():
    return render_template("student_history.html")


@app.route("/chatbot")
def chatbot():
    return render_template("chatbot.html")


@app.route("/student-profile")
def student_profile():
    return render_template("student_profile.html")


def draw_pdf_report(pdf, report_data, width, height):
    # ===== Header =====
    pdf.setFillColorRGB(0.12, 0.34, 0.82)
    pdf.rect(0, height - 100, width, 100, stroke=0, fill=1)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(120, height - 60, "Student Performance Report")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(120, height - 80, "Prediction, risk analysis, and recommendations")

    # Student photo (passport-size style) if available, else draw a simple silhouette
    photo_path = BASE_DIR / "static" / "images" / "student_photo.png"
    logo_path = BASE_DIR / "static" / "images" / "logo.png"
    try:
        if photo_path.exists():
            photo = ImageReader(str(photo_path))
            pdf.drawImage(photo, width - 95, height - 90, width=60, height=70, mask="auto")
        else:
            # Placeholder passport-size photo box with silhouette
            pdf.setFillColorRGB(1, 1, 1)
            pdf.roundRect(width - 98, height - 92, 64, 74, 6, stroke=1, fill=1)
            pdf.setFillColorRGB(0.7, 0.75, 0.85)
            pdf.circle(width - 66, height - 58, 12, stroke=0, fill=1)  # head
            pdf.roundRect(width - 80, height - 80, 28, 18, 6, stroke=0, fill=1)  # body

        if logo_path.exists():
            logo = ImageReader(str(logo_path))
            pdf.drawImage(logo, 35, height - 88, width=55, height=55, mask="auto")
    except Exception:
        pass

    # ===== Body layout helpers =====
    pdf.setFillColorRGB(0, 0, 0)
    pdf.setFont("Helvetica", 10.5)
    y = height - 125

    def line(text, offset=16):
        nonlocal y
        if y < 70:
            pdf.showPage()
            y = height - 80
        pdf.drawString(50, y, text)
        y -= offset

    def section(title):
        nonlocal y
        if y < 120:
            pdf.showPage()
            y = height - 80
        pdf.setFillColorRGB(0.12, 0.34, 0.82)
        pdf.setFont("Helvetica-Bold", 11.5)
        pdf.drawString(50, y, title)
        pdf.setLineWidth(0.5)
        pdf.setStrokeColorRGB(0.8, 0.85, 0.95)
        pdf.line(50, y - 6, width - 50, y - 6)
        pdf.setFillColorRGB(0, 0, 0)
        pdf.setFont("Helvetica", 10.5)
        y -= 20

    created_at = report_data.get("created_at", "")
    student_name = report_data.get("student_name") or report_data.get("username", "student")
    roll_no = report_data.get("roll_no") or "N/A"

    # Content card background
    pdf.setFillColorRGB(0.98, 0.985, 1.0)
    pdf.roundRect(35, 80, width - 70, height - 210, 12, stroke=0, fill=1)
    pdf.setFillColorRGB(0, 0, 0)

    section("Student Details")
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(55, y, f"Name:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(110, y, f"{student_name}")
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(300, y, "Register No:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(385, y, f"{roll_no}")
    y -= 18
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(55, y, "Generated:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(130, y, f"{created_at}")
    y -= 26

    section("Prediction Summary")
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(55, y, "Prediction:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(130, y, f"{report_data.get('prediction')}")
    if report_data.get("performance_label"):
        pdf.setFont("Helvetica-Bold", 10.5)
        pdf.drawString(300, y, "Performance:")
        pdf.setFont("Helvetica", 10.5)
        pdf.drawString(385, y, f"{report_data.get('performance_label')}")
    y -= 18
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(55, y, "Grade:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(100, y, f"{report_data.get('grade')}")
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(180, y, "Risk:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(220, y, f"{report_data.get('risk')}")
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(300, y, "Pass Prob:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(375, y, f"{report_data.get('pass_probability'):.2f}")
    y -= 26

    section("Input Data")
    inputs = report_data.get("inputs", {})
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(55, y, "Attendance:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(140, y, f"{inputs.get('attendance')}")
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(260, y, "Internal:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(320, y, f"{inputs.get('internal_marks')}")
    y -= 18
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(55, y, "Assignments:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(150, y, f"{inputs.get('assignment_scores')}")
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(260, y, "Study Hours:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(350, y, f"{inputs.get('study_hours')}")
    y -= 18
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.drawString(55, y, "Previous Sem:")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(155, y, f"{inputs.get('previous_semester_marks')}")
    y -= 26

    section("Recommendations")
    for item in report_data.get("suggestions", []):
        line(f"- {item}", offset=14)

    section("Decision Support")
    line(report_data.get("decision", ""), offset=14)

    # ===== Footer: College + Signature =====
    footer_y = 60
    pdf.setStrokeColorRGB(0.7, 0.7, 0.7)
    pdf.line(50, footer_y + 30, width - 50, footer_y + 30)
    pdf.setFont("Helvetica-Bold", 10.5)
    pdf.setFillColorRGB(0.1, 0.1, 0.1)
    pdf.drawString(50, footer_y + 12, "Einstein College of Engineering")
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(50, footer_y - 2, "Department of Computer Science & Engineering")

    # Signature line
    pdf.setFont("Helvetica", 10.5)
    pdf.drawString(width - 200, footer_y + 12, "Authorized Signature")
    pdf.setStrokeColorRGB(0.3, 0.3, 0.3)
    pdf.line(width - 230, footer_y - 2, width - 50, footer_y - 2)



if __name__ == "__main__":
    app.run(debug=True)
