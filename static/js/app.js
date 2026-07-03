function filterStudents() {
  const search = document.getElementById("studentSearch");
  const filter = document.getElementById("performanceFilter");
  const table = document.getElementById("studentsTable");
  if (!search || !filter || !table) return;

  const searchValue = search.value.trim().toLowerCase();
  const filterValue = filter.value;

  const rows = table.querySelectorAll("tbody tr");
  rows.forEach((row) => {
    const text = row.textContent.toLowerCase();
    const performance = row.getAttribute("data-performance") || "";
    const matchSearch = text.includes(searchValue);
    const matchFilter = !filterValue || performance === filterValue;
    row.style.display = matchSearch && matchFilter ? "" : "none";
  });
}

document.addEventListener("input", (event) => {
  if (
    event.target &&
    (event.target.id === "studentSearch" ||
      event.target.id === "performanceFilter")
  ) {
    filterStudents();
  }
});

function filterTeacher() {
  const search = document.getElementById("teacherSearch");
  const filter = document.getElementById("teacherRiskFilter");
  const table = document.getElementById("teacherTable");
  if (!search || !filter || !table) return;

  const searchValue = search.value.trim().toLowerCase();
  const filterValue = filter.value;

  const rows = table.querySelectorAll("tbody tr");
  rows.forEach((row) => {
    const text = row.textContent.toLowerCase();
    const performance = row.getAttribute("data-performance") || "";
    const matchSearch = text.includes(searchValue);
    const matchFilter = !filterValue || performance === filterValue;
    row.style.display = matchSearch && matchFilter ? "" : "none";
  });
}

document.addEventListener("input", (event) => {
  if (
    event.target &&
    (event.target.id === "teacherSearch" ||
      event.target.id === "teacherRiskFilter")
  ) {
    filterTeacher();
  }
});

// Auto-dismiss toast notifications
window.addEventListener("load", () => {
  const toasts = document.querySelectorAll(".toast");
  if (!toasts.length) return;
  setTimeout(() => {
    toasts.forEach((toast) => {
      toast.style.transition = "opacity 0.3s ease";
      toast.style.opacity = "0";
      setTimeout(() => toast.remove(), 350);
    });
  }, 3000);
});

// Admin edit button: fill the form with row data
document.addEventListener("click", (event) => {
  if (!event.target || !event.target.classList.contains("edit-btn")) return;
  const row = event.target.closest("tr");
  if (!row) return;

  const setValue = (id, value) => {
    const el = document.getElementById(id);
    if (el) el.value = value ?? "";
  };

  setValue("formRollNo", row.getAttribute("data-roll"));
  setValue("formName", row.getAttribute("data-name"));
  setValue("formAttendance", row.getAttribute("data-attendance"));
  setValue("formAssignments", row.getAttribute("data-assignments"));
  setValue("formMidterm", row.getAttribute("data-midterm"));
  setValue("formInternal", row.getAttribute("data-internal"));
  setValue("formStudyHours", row.getAttribute("data-study"));

  const form = document.getElementById("studentForm");
  if (form) form.scrollIntoView({ behavior: "smooth", block: "start" });
});
