from typing import Dict, List


def generate_recommendations(
    inputs: Dict[str, float],
    prediction: str,
    risk: str,
    pass_probability: float,
) -> Dict[str, List[str]]:
    suggestions: List[str] = []

    attendance = inputs.get("attendance", 0)
    internal_marks = inputs.get("internal_marks", 0)
    assignment_scores = inputs.get("assignment_scores", 0)
    study_hours = inputs.get("study_hours", 0)
    previous_marks = inputs.get("previous_semester_marks", 0)

    if attendance < 75:
        suggestions.append("Improve attendance to at least 75% for consistent progress.")
    if internal_marks < 25:
        suggestions.append("Revise internal test topics and target 25+ marks.")
    if assignment_scores < 25:
        suggestions.append("Complete assignments on time and aim for 25+ scores.")
    if study_hours < 10:
        suggestions.append("Increase weekly study time to at least 10 hours.")
    if previous_marks < 60:
        suggestions.append("Focus on core subjects where previous marks were low.")

    if not suggestions:
        suggestions.append("Maintain the current study plan and keep consistent effort.")

    if risk == "High":
        decision = "Immediate academic support is recommended."
        suggestions.append("Schedule weekly mentoring and track progress every 2 weeks.")
    elif risk == "Medium":
        decision = "Provide targeted support and monitor monthly."
        suggestions.append("Set short-term goals and review them every month.")
    else:
        decision = "Keep the current learning plan and encourage steady improvement."
        if pass_probability >= 0.85:
            suggestions.append("Challenge the student with advanced practice problems.")

    if prediction == "Fail":
        suggestions.append("Create a recovery plan focusing on weak subjects first.")

    return {"decision": decision, "suggestions": suggestions}
