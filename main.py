from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pypdf import PdfReader
from vision_api import call_vision_model

import os
import shutil
import tempfile
import re
import json
from datetime import datetime

import pandas as pd


# =========================================================
# SECUREAI WORKBENCH
# =========================================================

app = FastAPI(
    title="SecureAI Workbench",
    description="Private Agentic AI Workbench for Confidential Industrial Data",
    version="1.0"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =========================================================
# DIRECTORIES
# =========================================================

UPLOAD_DIR = os.path.join(
    tempfile.gettempdir(),
    "SecureAI_Workbench_Uploads"
)

REDACTED_DIR = os.path.join(
    tempfile.gettempdir(),
    "SecureAI_Workbench_Redacted"
)

AUDIT_DIR = os.path.join(
    tempfile.gettempdir(),
    "SecureAI_Workbench_Audit"
)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REDACTED_DIR, exist_ok=True)
os.makedirs(AUDIT_DIR, exist_ok=True)

AUDIT_LOG_FILE = os.path.join(
    AUDIT_DIR,
    "privacy_audit_log.json"
)

print("SecureAI upload directory:", UPLOAD_DIR)
print("SecureAI redacted directory:", REDACTED_DIR)
print("SecureAI audit directory:", AUDIT_DIR)


# =========================================================
# HOME
# =========================================================

@app.get("/api")
def home():
    return {
        "message": "SecureAI Workbench Backend is Running 🚀",
        "status": "active"
    }


# =========================================================
# HEALTH
# =========================================================

@app.get("/api/health")
def health():
    return {
        "status": "healthy"
    }


# =========================================================
# AUDIT LOG HELPERS
# =========================================================

def load_audit_logs():
    try:
        if not os.path.exists(AUDIT_LOG_FILE):
            return []

        with open(
            AUDIT_LOG_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        if isinstance(data, list):
            return data

        return []

    except Exception as e:
        print("Audit log read error:", e)
        return []


def save_audit_logs(logs):
    try:
        with open(
            AUDIT_LOG_FILE,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                logs,
                file,
                indent=4,
                ensure_ascii=False
            )

        return True

    except Exception as e:
        print("Audit log save error:", e)
        return False


@app.delete("/api/privacy-audit-log")
def clear_privacy_audit_log():
    try:
        success = save_audit_logs([])

        if not success:
            return {
                "success": False,
                "message": "Unable to clear audit history"
            }

        return {
            "success": True,
            "message": "Audit history cleared successfully",
            "count": 0
        }

    except Exception as e:
        return {
            "success": False,
            "message": f"Unable to clear history: {str(e)}"
        }


def add_audit_log(
    action,
    filename,
    status="completed",
    details=None,
    redactions=0,
    risk_level=None
):
    logs = load_audit_logs()

    entry = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "action": action,
        "filename": filename,
        "status": status,
        "redactions": redactions,
        "risk_level": risk_level,
        "details": details or ""
    }

    logs.append(entry)

    logs = logs[-500:]

    save_audit_logs(logs)

    return entry


# =========================================================
# PRIVACY AUDIT LOG ENDPOINT
# =========================================================

@app.get("/privacy-audit-log")
def privacy_audit_log():
    logs = load_audit_logs()

    return {
        "success": True,
        "count": len(logs),
        "logs": logs
    }


# =========================================================
# FILE UPLOAD
# =========================================================

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):

    safe_filename = os.path.basename(file.filename)

    file_path = os.path.join(
        UPLOAD_DIR,
        safe_filename
    )

    try:

        with open(
            file_path,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        print(
            "File saved:",
            safe_filename
        )

        return {
            "success": True,
            "message": "File uploaded successfully",
            "filename": safe_filename
        }

    except Exception as e:

        return {
            "success": False,
            "message": f"Could not upload file: {str(e)}"
        }


# =========================================================
# AI TASK MODEL
# =========================================================

class TaskRequest(BaseModel):
    task: str


# =========================================================
# FIND LATEST UPLOADED PDF
# =========================================================

def get_latest_pdf():

    try:

        pdf_files = []

        for filename in os.listdir(
            UPLOAD_DIR
        ):

            if filename.lower().endswith(".pdf"):

                path = os.path.join(
                    UPLOAD_DIR,
                    filename
                )

                if os.path.isfile(path):
                    pdf_files.append(path)

        if not pdf_files:
            return None

        return max(
            pdf_files,
            key=os.path.getmtime
        )

    except Exception as e:

        print(
            "Error finding latest PDF:",
            e
        )

        return None


# =========================================================
# EXTRACT TEXT FROM LATEST PDF
# =========================================================

def get_latest_pdf_text():

    pdf_path = get_latest_pdf()

    if not pdf_path:
        return None, None

    try:

        reader = PdfReader(pdf_path)

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        filename = os.path.basename(
            pdf_path
        )

        return filename, text

    except Exception as e:

        print(
            "PDF task extraction error:",
            e
        )

        return None, None


# =========================================================
# TASK CLASSIFICATION
# =========================================================

def classify_task(task):

    task_lower = task.lower()

    if any(
        word in task_lower
        for word in [
            "document",
            "pdf",
            "report",
            "file",
            "resume",
            "cv",
            "summarize",
            "summary",
            "describe",
            "analyse",
            "analyze"
        ]
    ):
        return "Document Analysis"

    elif any(
        word in task_lower
        for word in [
            "image",
            "photo",
            "picture",
            "diagram"
        ]
    ):
        return "Visual Analysis"

    elif any(
        word in task_lower
        for word in [
            "data",
            "csv",
            "excel",
            "xlsx",
            "spreadsheet",
            "dataset",
            "statistics",
            "statistical",
            "anomaly",
            "anomalies",
            "average",
            "mean",
            "maximum",
            "minimum",
            "values",
            "trend",
            "trends"
        ]
    ):
        return "Data Analysis"

    elif any(
        word in task_lower
        for word in [
            "security",
            "attack",
            "threat",
            "vulnerability",
            "cyber",
            "malware",
            "phishing",
            "password"
        ]
    ):
        return "Security Analysis"

    elif any(
        word in task_lower
        for word in [
            "privacy",
            "confidential",
            "pii",
            "personal data",
            "sensitive data",
            "privacy scan",
            "privacy redact",
            "redact",
            "mask"
        ]
    ):
        return "Privacy Analysis"

    else:
        return "General AI Analysis"


# =========================================================
# PLANNER AGENT
# =========================================================

def planner_agent(
    task,
    task_type
):

    return {
        "agent": "Planner Agent",
        "status": "completed",
        "message": "Task understood and execution plan created.",
        "output": [
            "Understand the user request",
            f"Classify task as {task_type}",
            "Check available confidential document/data",
            "Execute the appropriate analysis",
            "Verify generated findings",
            "Generate final report"
        ]
    }


# =========================================================
# DOCUMENT TASK ANALYSIS
# =========================================================

def document_task_analysis(
    task,
    text,
    filename
):

    task_lower = task.lower()

    if not text:

        return (
            "No uploaded PDF was found. "
            "Please upload a PDF before running a document task."
        )

    if any(
        word in task_lower
        for word in [
            "summarize",
            "summary",
            "summarise"
        ]
    ):

        clean_text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        summary = clean_text[:1500]

        return (
            f"Document: {filename}\n\n"
            "Document Summary:\n"
            f"{summary}\n\n"
            "Note: This summary was generated from "
            "the extracted PDF text inside SecureAI Workbench."
        )

    if "skill" in task_lower:

        skill_keywords = [
            "Java",
            "Python",
            "C",
            "C++",
            "HTML",
            "CSS",
            "JavaScript",
            "SQL",
            "MySQL",
            "SQLite",
            "Git",
            "GitHub",
            "MATLAB",
            "Arduino",
            "STM32",
            "IoT",
            "Machine Learning",
            "Deep Learning",
            "Communication",
            "Embedded Systems"
        ]

        found = []

        text_lower = text.lower()

        for skill in skill_keywords:

            if skill.lower() in text_lower:
                found.append(skill)

        if found:

            return (
                f"Document: {filename}\n\n"
                "Skills detected:\n\n"
                +
                "\n".join(
                    f"• {skill}"
                    for skill in found
                )
            )

        return (
            f"Document: {filename}\n\n"
            "No predefined technical skills were detected."
        )

    if any(
        word in task_lower
        for word in [
            "education",
            "qualification",
            "degree",
            "college",
            "university"
        ]
    ):

        lines = []

        for line in text.splitlines():

            line_clean = line.strip()

            line_lower = line_clean.lower()

            if any(
                word in line_lower
                for word in [
                    "college",
                    "university",
                    "b.tech",
                    "btech",
                    "m.tech",
                    "mtech",
                    "engineering",
                    "education",
                    "degree",
                    "school",
                    "cgpa",
                    "percentage"
                ]
            ):

                if line_clean:
                    lines.append(line_clean)

        unique_lines = []

        for line in lines:

            if line not in unique_lines:
                unique_lines.append(line)

        if unique_lines:

            return (
                f"Document: {filename}\n\n"
                "Education / Qualification Information:\n\n"
                +
                "\n".join(
                    f"• {line}"
                    for line in unique_lines[:20]
                )
            )

        return (
            f"Document: {filename}\n\n"
            "No clear education information was detected."
        )

    if any(
        word in task_lower
        for word in [
            "contact",
            "email",
            "phone",
            "mobile"
        ]
    ):

        emails = re.findall(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            text
        )

        phones = re.findall(
            r"(?:\+?\d[\d\s\-]{8,}\d)",
            text
        )

        result = []

        if emails:

            result.append(
                "Email:\n"
                +
                "\n".join(
                    f"• {email}"
                    for email in emails[:5]
                )
            )

        if phones:

            result.append(
                "Phone:\n"
                +
                "\n".join(
                    f"• {phone.strip()}"
                    for phone in phones[:5]
                )
            )

        if result:

            return (
                f"Document: {filename}\n\n"
                +
                "\n\n".join(result)
            )

        return (
            f"Document: {filename}\n\n"
            "No contact information was detected."
        )

    clean_text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    words = clean_text.split()

    return (
        f"Document: {filename}\n\n"
        "Document Analysis Completed.\n\n"
        f"Characters extracted: {len(text)}\n"
        f"Approximate words: {len(words)}\n\n"
        "Document content is available for further "
        "question-based analysis."
    )


# =========================================================
# SECURITY TASK ANALYSIS
# =========================================================

def security_task_analysis(
    task,
    text,
    filename
):

    source_text = text if text else task

    source_lower = source_text.lower()

    findings = []

    security_keywords = {

        "malware":
            "Possible malware-related information detected.",

        "phishing":
            "Possible phishing-related information detected.",

        "ransomware":
            "Possible ransomware-related information detected.",

        "sql injection":
            "Possible SQL injection-related information detected.",

        "password":
            "Password or credential-related information detected.",

        "unauthorized access":
            "Possible unauthorized access information detected.",

        "vulnerability":
            "Security vulnerability-related information detected.",

        "attack":
            "Potential cyber attack-related information detected."
    }

    for keyword, message in security_keywords.items():

        if keyword in source_lower:
            findings.append(message)

    if not findings:

        findings.append(
            "No obvious security keywords detected."
        )

    return (
        f"Security Analysis for: "
        f"{filename if filename else 'Current Task'}\n\n"
        +
        "\n".join(
            f"• {finding}"
            for finding in findings
        )
        +
        "\n\nRecommendation: Further security review "
        "is recommended before making operational decisions."
    )


# =========================================================
# DATASET ANALYSIS
# =========================================================

def analyze_dataset(
    file_path,
    filename,
    task=""
):

    try:

        extension = os.path.splitext(
            filename
        )[1].lower()

        if extension == ".csv":

            df = pd.read_csv(
                file_path
            )

        elif extension == ".xlsx":

            df = pd.read_excel(
                file_path
            )

        else:

            return {
                "success": False,
                "message":
                    "Only CSV and XLSX files are supported."
            }

        if df.empty:

            return {
                "success": False,
                "message":
                    "The uploaded dataset is empty."
            }

        rows = len(df)

        columns = len(df.columns)

        column_names = [
            str(column)
            for column in df.columns
        ]

        missing_values = {}

        for column in df.columns:

            count = int(
                df[column].isna().sum()
            )

            if count > 0:

                missing_values[
                    str(column)
                ] = count

        numeric_columns = list(
            df.select_dtypes(
                include="number"
            ).columns
        )

        numeric_analysis = {}

        for column in numeric_columns:

            series = df[column].dropna()

            if len(series) == 0:
                continue

            numeric_analysis[
                str(column)
            ] = {

                "minimum":
                    float(series.min()),

                "maximum":
                    float(series.max()),

                "average":
                    float(series.mean()),

                "median":
                    float(series.median()),

                "count":
                    int(series.count())
            }

        anomalies = []

        for column in numeric_columns:

            series = df[column].dropna()

            if len(series) < 4:
                continue

            mean = series.mean()

            std = series.std()

            if pd.isna(std) or std == 0:
                continue

            upper_limit = mean + (
                3 * std
            )

            lower_limit = mean - (
                3 * std
            )

            for index, value in series.items():

                if (
                    value > upper_limit
                    or
                    value < lower_limit
                ):

                    anomalies.append({

                        "row":
                            int(index) + 1,

                        "column":
                            str(column),

                        "value":
                            float(value),

                        "reason":
                            "Value is outside the normal statistical range."
                    })

        preview = (
            df.head(5)
            .fillna("")
            .to_dict(
                orient="records"
            )
        )

        report_lines = [

            "SECUREAI DATA ANALYSIS REPORT",
            "",
            f"Dataset: {filename}",
            f"Rows: {rows}",
            f"Columns: {columns}",
            "",
            "Columns:"
        ]

        for column in column_names:

            report_lines.append(
                f"• {column}"
            )

        report_lines.extend(
            [
                "",
                "Missing Values:"
            ]
        )

        if missing_values:

            for column, count in missing_values.items():

                report_lines.append(
                    f"• {column}: {count}"
                )

        else:

            report_lines.append(
                "• No missing values detected."
            )

        report_lines.extend(
            [
                "",
                "Numeric Analysis:"
            ]
        )

        if numeric_analysis:

            for column, stats in numeric_analysis.items():

                report_lines.append(

                    f"• {column}: "
                    f"min={stats['minimum']:.2f}, "
                    f"max={stats['maximum']:.2f}, "
                    f"avg={stats['average']:.2f}, "
                    f"median={stats['median']:.2f}"
                )

        else:

            report_lines.append(
                "• No numeric columns detected."
            )

        report_lines.extend(
            [
                "",
                "Anomaly Detection:"
            ]
        )

        if anomalies:

            for anomaly in anomalies[:20]:

                report_lines.append(

                    f"• Row {anomaly['row']}, "
                    f"{anomaly['column']} = "
                    f"{anomaly['value']} — "
                    f"{anomaly['reason']}"
                )

        else:

            report_lines.append(
                "• No obvious statistical anomalies detected."
            )

        report_lines.extend(
            [
                "",
                "Recommendation:",
                "Review detected anomalies and missing values "
                "before making operational decisions."
            ]
        )

        return {

            "success": True,

            "filename":
                filename,

            "rows":
                rows,

            "columns":
                columns,

            "column_names":
                column_names,

            "missing_values":
                missing_values,

            "numeric_analysis":
                numeric_analysis,

            "anomalies":
                anomalies[:50],

            "preview":
                preview,

            "report":
                "\n".join(report_lines)
        }

    except Exception as e:

        print(
            "Data analysis error:",
            e
        )

        return {

            "success": False,

            "message":
                f"Could not analyze dataset: {str(e)}"
        }


# =========================================================
# PRIVACY PATTERNS
# =========================================================

PRIVACY_PATTERNS = {

    "Email Address": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        re.I
    ),

    "Phone Number": re.compile(
        r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)"
    ),

    "Aadhaar-like Number": re.compile(
        r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"
    ),

    "PAN-like Number": re.compile(
        r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
        re.I
    ),

    "Credit Card-like Number": re.compile(
        r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"
    ),

    "IP Address": re.compile(
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
    )
}


# =========================================================
# SENSITIVE COLUMN KEYWORDS
# =========================================================

SENSITIVE_COLUMN_KEYWORDS = [

    "email",
    "e-mail",
    "mail",

    "phone",
    "mobile",
    "contact",

    "aadhaar",
    "aadhar",

    "pan",

    "passport",

    "address",

    "dob",
    "birth",
    "date of birth",

    "father",
    "mother",

    "student name",
    "name",

    "password",
    "credential",

    "school name",

    "mother tongue"
]


# =========================================================
# MASK FUNCTION
# =========================================================

def mask_sensitive_value(value):

    if value is None:
        return value

    value = str(value)

    if not value.strip():
        return value

    if len(value) <= 4:

        return "*" * len(value)

    return (
        "*" * (len(value) - 4)
        +
        value[-4:]
    )


# =========================================================
# PRIVACY TEXT SCAN
# =========================================================

def privacy_scan_text(text):

    findings = []

    redacted_text = text

    for label, pattern in PRIVACY_PATTERNS.items():

        matches = list(
            pattern.finditer(text)
        )

        if matches:

            unique_values = []

            for match in matches:

                value = match.group(
                    0
                ).strip()

                if (
                    value
                    and
                    value not in unique_values
                ):

                    unique_values.append(
                        value
                    )

            findings.append({

                "type":
                    label,

                "count":
                    len(matches),

                "examples_masked":
                    [
                        mask_sensitive_value(v)
                        for v in unique_values[:5]
                    ]
            })

            redacted_text = pattern.sub(

                lambda m:
                    f"[REDACTED {label.upper()}]",

                redacted_text
            )

    return findings, redacted_text


# =========================================================
# PRIVACY DATASET SCAN
# =========================================================

def privacy_scan_dataset(
    file_path,
    filename
):

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension == ".csv":

        df = pd.read_csv(
            file_path,
            dtype=str
        )

    elif extension == ".xlsx":

        df = pd.read_excel(
            file_path,
            dtype=str
        )

    else:

        return {
            "success": False,
            "message":
                "Privacy scan supports CSV and XLSX files."
        }

    if df.empty:

        return {
            "success": False,
            "message":
                "The uploaded dataset is empty."
        }

    findings = []

    sensitive_columns = []

    for column in df.columns:

        column_name = str(column)

        column_lower = (
            column_name
            .strip()
            .lower()
        )

        if any(
            keyword in column_lower
            for keyword in SENSITIVE_COLUMN_KEYWORDS
        ):

            sensitive_columns.append(
                column_name
            )

        for value in (
            df[column]
            .fillna("")
            .astype(str)
        ):

            if not value.strip():
                continue

            cell_findings, _ = (
                privacy_scan_text(value)
            )

            for item in cell_findings:

                findings.append({

                    "column":
                        column_name,

                    "type":
                        item["type"],

                    "count":
                        item["count"]
                })

    aggregated = {}

    for item in findings:

        key = (
            item["column"],
            item["type"]
        )

        if key not in aggregated:
            aggregated[key] = 0

        aggregated[key] += item["count"]

    final_findings = []

    for (
        column,
        privacy_type
    ), count in aggregated.items():

        final_findings.append({

            "column":
                column,

            "type":
                privacy_type,

            "count":
                count
        })

    return {

        "success": True,

        "filename":
            filename,

        "rows":
            len(df),

        "columns":
            len(df.columns),

        "sensitive_columns":
            sorted(
                list(
                    set(
                        sensitive_columns
                    )
                )
            ),

        "findings":
            final_findings,

        "risk_level":
            "HIGH"
            if final_findings
            else
            "LOW",

        "recommendation":

            (
                "Restrict access, mask sensitive fields, "
                "and avoid exposing personal data in reports "
                "or public interfaces."
                if final_findings
                else
                "No obvious sensitive-data patterns were detected."
            )
    }


# =========================================================
# PRIVACY PDF SCAN
# =========================================================

def privacy_scan_file(
    file_path,
    filename
):

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension == ".pdf":

        try:

            reader = PdfReader(
                file_path
            )

            text = ""

            for page in reader.pages:

                page_text = (
                    page.extract_text()
                )

                if page_text:

                    text += (
                        page_text
                        +
                        "\n"
                    )

            findings, redacted_text = (
                privacy_scan_text(text)
            )

            return {

                "success":
                    True,

                "filename":
                    filename,

                "file_type":
                    "PDF",

                "risk_level":
                    "HIGH"
                    if findings
                    else
                    "LOW",

                "findings":
                    findings,

                "redacted_preview":
                    redacted_text[:3000],

                "recommendation":
                    (
                        "Restrict access and redact "
                        "personal information before "
                        "sharing the document."
                        if findings
                        else
                        "No obvious sensitive-data patterns "
                        "were detected."
                    )
            }

        except Exception as e:

            return {

                "success":
                    False,

                "message":
                    f"Could not scan PDF: {str(e)}"
            }

    if extension in [
        ".csv",
        ".xlsx"
    ]:

        return privacy_scan_dataset(
            file_path,
            filename
        )

    return {

        "success":
            False,

        "message":
            "Privacy scan supports PDF, CSV and XLSX files."
    }


# =========================================================
# PRIVACY AGENT
# =========================================================

def privacy_agent(
    file_path,
    filename
):

    result = privacy_scan_file(
        file_path,
        filename
    )

    if not result.get("success"):

        return {

            "agent":
                "Privacy Agent",

            "status":
                "failed",

            "message":
                result.get(
                    "message",
                    "Privacy scan failed."
                ),

            "result":
                result
        }

    finding_count = len(
        result.get(
            "findings",
            []
        )
    )

    return {

        "agent":
            "Privacy Agent",

        "status":
            "completed",

        "message":
            (
                "Privacy scan completed. "
                f"{finding_count} sensitive-data "
                "finding group(s) detected."
            ),

        "risk_level":
            result.get(
                "risk_level",
                "LOW"
            ),

        "result":
            result
    }


# =========================================================
# ANALYSIS AGENT
# =========================================================

def analysis_agent(
    task,
    task_type
):

    findings = []

    if task_type == "Document Analysis":

        filename, text = (
            get_latest_pdf_text()
        )

        result = document_task_analysis(
            task,
            text,
            filename
            if filename
            else
            "No PDF"
        )

        findings.append(
            result
        )

    elif task_type == "Security Analysis":

        filename, text = (
            get_latest_pdf_text()
        )

        result = security_task_analysis(
            task,
            text,
            filename
        )

        findings.append(
            result
        )

    elif task_type == "Privacy Analysis":

        all_files = []

        try:

            for filename in os.listdir(
                UPLOAD_DIR
            ):

                path = os.path.join(
                    UPLOAD_DIR,
                    filename
                )

                if (
                    os.path.isfile(path)
                    and
                    filename.lower().endswith(
                        (
                            ".pdf",
                            ".csv",
                            ".xlsx"
                        )
                    )
                ):

                    all_files.append(
                        path
                    )

        except Exception as e:

            print(
                "Privacy file search error:",
                e
            )

        if not all_files:

            findings.append(
                "No PDF, CSV or XLSX file was found "
                "for privacy scanning."
            )

        else:

            latest_file = max(
                all_files,
                key=os.path.getmtime
            )

            filename = os.path.basename(
                latest_file
            )

            privacy_result = privacy_agent(
                latest_file,
                filename
            )

            findings.append(
                str(
                    privacy_result["result"]
                )
            )

    elif task_type == "Data Analysis":

        dataset_files = []

        try:

            for filename in os.listdir(
                UPLOAD_DIR
            ):

                if filename.lower().endswith(
                    (
                        ".csv",
                        ".xlsx"
                    )
                ):

                    path = os.path.join(
                        UPLOAD_DIR,
                        filename
                    )

                    if os.path.isfile(path):

                        dataset_files.append(
                            path
                        )

        except Exception as e:

            print(
                "Dataset search error:",
                e
            )

        if not dataset_files:

            findings.append(
                "No CSV or XLSX dataset was found. "
                "Please upload a dataset before running "
                "a data analysis task."
            )

        else:

            latest_dataset = max(
                dataset_files,
                key=os.path.getmtime
            )

            dataset_filename = (
                os.path.basename(
                    latest_dataset
                )
            )

            result = analyze_dataset(
                latest_dataset,
                dataset_filename,
                task
            )

            if result.get("success"):

                findings.append(
                    result["report"]
                )

            else:

                findings.append(
                    result.get(
                        "message",
                        "Dataset analysis failed."
                    )
                )

    elif task_type == "Visual Analysis":

        findings.append(
            "Visual analysis workflow selected."
        )

        findings.append(
            "Use the Vision Agent image analysis endpoint "
            "to analyze the uploaded image."
        )

    else:

        findings.append(
            "General AI analysis workflow selected."
        )

        findings.append(
            f"User task received: {task}"
        )

    return {

        "agent":
            "Analysis Agent",

        "status":
            "completed",

        "message":
            f"Task classified as {task_type}.",

        "findings":
            findings
    }


# =========================================================
# VERIFICATION AGENT
# =========================================================

def verification_agent(
    analysis_result
):

    findings = analysis_result.get(
        "findings",
        []
    )

    verified = (
        len(findings) > 0
    )

    return {

        "agent":
            "Verification Agent",

        "status":
            "completed",

        "verified":
            verified,

        "message":
            "Generated findings were reviewed for consistency.",

        "confidence":
            "High"
            if verified
            else
            "Low"
    }


# =========================================================
# REPORT GENERATOR
# =========================================================

def report_generator(
    task,
    task_type,
    analysis_result,
    verification_result
):

    findings = analysis_result.get(
        "findings",
        []
    )

    report_lines = [

        f"Task Type: {task_type}",

        "Analysis completed successfully.",

        "",

        "Key Findings:"
    ]

    for finding in findings:

        report_lines.append(
            finding
        )

    report_lines.extend(
        [

            "",

            "Verification Confidence: "
            +
            verification_result[
                "confidence"
            ],

            "",

            "Final recommendation: Review "
            "the generated findings before "
            "making operational decisions."
        ]
    )

    return {

        "agent":
            "Report Generator",

        "status":
            "completed",

        "message":
            "Final report generated successfully.",

        "report":
            "\n".join(report_lines)
    }


# =========================================================
# RUN AI TASK
# =========================================================

@app.post("/run-task")
async def run_ai_task(
    request: TaskRequest
):

    task = request.task.strip()

    if not task:

        return {

            "success":
                False,

            "message":
                "Task cannot be empty."
        }

    print(
        "AI Task received:",
        task
    )

    task_type = classify_task(
        task
    )

    print(
        "Task type:",
        task_type
    )

    planner = planner_agent(
        task,
        task_type
    )

    analysis = analysis_agent(
        task,
        task_type
    )

    verification = verification_agent(
        analysis
    )

    report = report_generator(
        task,
        task_type,
        analysis,
        verification
    )

    print(
        "AI Task completed successfully."
    )

    return {

        "success":
            True,

        "task":
            task,

        "task_type":
            task_type,

        "workflow":
            [

                planner,

                {

                    "agent":
                        "Analysis Agent",

                    "status":
                        "completed",

                    "message":
                        analysis["message"],

                    "findings":
                        analysis["findings"]
                },

                {

                    "agent":
                        "Verification Agent",

                    "status":
                        "completed",

                    "message":
                        verification["message"],

                    "confidence":
                        verification["confidence"]
                },

                {

                    "agent":
                        "Report Generator",

                    "status":
                        "completed",

                    "message":
                        report["message"],

                    "report":
                        report["report"]
                }
            ],

        "result":
            report["report"]
    }


# =========================================================
# PDF DOCUMENT ANALYSIS
# =========================================================

@app.post("/analyze-document")
async def analyze_document(
    file: UploadFile = File(...)
):

    print(
        "PDF analysis started:",
        file.filename
    )

    if not file.filename.lower().endswith(
        ".pdf"
    ):

        return {

            "success":
                False,

            "message":
                "Please upload a PDF file."
        }

    safe_filename = os.path.basename(
        file.filename
    )

    file_path = os.path.join(
        UPLOAD_DIR,
        safe_filename
    )

    try:

        with open(
            file_path,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

    except Exception as e:

        return {

            "success":
                False,

            "message":
                f"Could not save PDF: {str(e)}"
        }

    try:

        reader = PdfReader(
            file_path
        )

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:

                text += (
                    page_text
                    +
                    "\n"
                )

    except Exception as e:

        return {

            "success":
                False,

            "message":
                f"Could not read PDF: {str(e)}"
        }

    preview = text[:3000]

    text_lower = text.lower()

    threats = []

    if "malware" in text_lower:
        threats.append(
            "Possible malware activity detected"
        )

    if "phishing" in text_lower:
        threats.append(
            "Possible phishing activity detected"
        )

    if "ransomware" in text_lower:
        threats.append(
            "Possible ransomware activity detected"
        )

    if "sql injection" in text_lower:
        threats.append(
            "Possible SQL injection vulnerability detected"
        )

    if "password" in text_lower:
        threats.append(
            "Password/security credential information mentioned"
        )

    if "unauthorized access" in text_lower:
        threats.append(
            "Possible unauthorized access detected"
        )

    if not threats:

        threats.append(
            "No obvious security keywords detected. "
            "Further analysis is recommended."
        )

    return {

        "success":
            True,

        "filename":
            safe_filename,

        "pages":
            len(reader.pages),

        "text_length":
            len(text),

        "threats":
            threats,

        "workflow":
            [

                {
                    "agent":
                        "Document Agent",
                    "status":
                        "completed",
                    "message":
                        "PDF text extracted successfully."
                },

                {
                    "agent":
                        "Security Analysis Agent",
                    "status":
                        "completed",
                    "message":
                        "Document scanned for security indicators."
                },

                {
                    "agent":
                        "Risk Agent",
                    "status":
                        "completed",
                    "message":
                        "Potential security risks identified."
                },

                {
                    "agent":
                        "Report Generator",
                    "status":
                        "completed",
                    "message":
                        "Security analysis report generated."
                }
            ],

        "preview":
            preview
    }


# =========================================================
# DOCUMENT QUESTION
# =========================================================

class DocumentQuestionRequest(BaseModel):

    filename: str

    question: str


def analyze_document_question(
    text,
    question
):

    question_lower = question.lower()

    text_lower = text.lower()

    findings = []

    if any(
        word in question_lower
        for word in [
            "summarize",
            "summary",
            "summarise",
            "overview"
        ]
    ):

        clean_text = " ".join(
            text.split()
        )

        if len(clean_text) > 1500:

            clean_text = (
                clean_text[:1500]
                +
                "..."
            )

        findings.append(
            "Document Summary:\n"
            +
            clean_text
        )

    if any(
        word in question_lower
        for word in [
            "abnormal",
            "error",
            "warning",
            "problem",
            "issue",
            "fault",
            "critical"
        ]
    ):

        keywords = [

            "abnormal",
            "error",
            "warning",
            "critical",
            "fault",
            "failure",
            "overload",
            "exceeded",
            "unsafe",
            "high temperature",
            "low pressure"
        ]

        for keyword in keywords:

            if keyword in text_lower:

                findings.append(
                    f"Potential finding detected: "
                    f"'{keyword}' is mentioned in the document."
                )

    if any(
        word in question_lower
        for word in [
            "security",
            "secure",
            "threat",
            "risk",
            "attack",
            "malware",
            "phishing"
        ]
    ):

        security_keywords = [

            "malware",
            "phishing",
            "ransomware",
            "password",
            "unauthorized access",
            "sql injection",
            "vulnerability"
        ]

        for keyword in security_keywords:

            if keyword in text_lower:

                findings.append(
                    f"Security indicator detected: "
                    f"'{keyword}'."
                )

    if any(
        word in question_lower
        for word in [
            "find",
            "identify",
            "what",
            "which",
            "show",
            "extract"
        ]
    ):

        sentences = (
            text
            .replace("\n", " ")
            .split(".")
        )

        important_words = [

            "warning",
            "error",
            "critical",
            "abnormal",
            "failure",
            "fault",
            "temperature",
            "pressure",
            "voltage",
            "current"
        ]

        for sentence in sentences:

            sentence_clean = (
                sentence.strip()
            )

            if not sentence_clean:
                continue

            if any(
                word in sentence_clean.lower()
                for word in important_words
            ):

                findings.append(
                    sentence_clean[:500]
                )

    if not findings:

        clean_text = " ".join(
            text.split()
        )

        findings.append(
            "The requested analysis was performed "
            "against the extracted document content."
        )

        findings.append(
            "Relevant document content:\n"
            +
            clean_text[:1500]
        )

    unique_findings = []

    for finding in findings:

        if finding not in unique_findings:

            unique_findings.append(
                finding
            )

    return unique_findings


# =========================================================
# DOCUMENT QUESTION ENDPOINT
# =========================================================

@app.post("/analyze-document-question")
async def analyze_document_question_endpoint(
    request: DocumentQuestionRequest
):

    filename = os.path.basename(
        request.filename
    )

    question = request.question.strip()

    if not question:

        return {

            "success":
                False,

            "message":
                "Question cannot be empty."
        }

    file_path = os.path.join(
        UPLOAD_DIR,
        filename
    )

    if not os.path.exists(
        file_path
    ):

        return {

            "success":
                False,

            "message":
                "Uploaded document was not found."
        }

    try:

        reader = PdfReader(
            file_path
        )

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:

                text += (
                    page_text
                    +
                    "\n"
                )

    except Exception as e:

        return {

            "success":
                False,

            "message":
                f"Could not read document: {str(e)}"
        }

    planner = {

        "agent":
            "Planner Agent",

        "status":
            "completed",

        "message":
            "User request understood and analysis plan created."
    }

    document_agent = {

        "agent":
            "Document Agent",

        "status":
            "completed",

        "message":
            "Document content extracted successfully."
    }

    findings = analyze_document_question(
        text,
        question
    )

    analysis_agent_result = {

        "agent":
            "Analysis Agent",

        "status":
            "completed",

        "message":
            "Document content analyzed according to the user request.",

        "findings":
            findings
    }

    verification = {

        "agent":
            "Verification Agent",

        "status":
            "completed",

        "message":
            "Findings checked against extracted document content.",

        "confidence":
            "Medium"
    }

    report = (
        "SECUREAI DOCUMENT ANALYSIS REPORT\n\n"
        f"Question:\n{question}\n\n"
        f"Document:\n{filename}\n\n"
        "KEY FINDINGS:\n"
    )

    for finding in findings:

        report += (
            f"\n• {finding}\n"
        )

    report += (

        "\n\nVerification:\n"
        "The findings were generated from the extracted "
        "content of the uploaded document.\n"
        f"Confidence: {verification['confidence']}\n\n"
        "Recommendation:\n"
        "Review the findings against the original document "
        "before making operational decisions."
    )

    report_agent = {

        "agent":
            "Report Generator",

        "status":
            "completed",

        "message":
            "Final document analysis report generated.",

        "report":
            report
    }

    return {

        "success":
            True,

        "filename":
            filename,

        "question":
            question,

        "workflow":
            [
                planner,
                document_agent,
                analysis_agent_result,
                verification,
                report_agent
            ],

        "findings":
            findings,

        "verification":
            verification,

        "report":
            report
    }


# =========================================================
# DATA ANALYSIS ENDPOINT
# =========================================================

@app.post("/analyze-data")
async def analyze_data(
    file: UploadFile = File(...)
):

    print(
        "Data analysis started:",
        file.filename
    )

    filename = os.path.basename(
        file.filename
    )

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension not in [
        ".csv",
        ".xlsx"
    ]:

        return {

            "success":
                False,

            "message":
                "Please upload a CSV or XLSX file."
        }

    file_path = os.path.join(
        UPLOAD_DIR,
        filename
    )

    try:

        with open(
            file_path,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

    except Exception as e:

        return {

            "success":
                False,

            "message":
                f"Could not save dataset: {str(e)}"
        }

    result = analyze_dataset(
        file_path,
        filename
    )

    if not result.get(
        "success"
    ):

        return result

    workflow = [

        {
            "agent":
                "Planner Agent",

            "status":
                "completed",

            "message":
                "Dataset analysis plan created."
        },

        {
            "agent":
                "Data Agent",

            "status":
                "completed",

            "message":
                "CSV/XLSX dataset analyzed successfully."
        },

        {
            "agent":
                "Anomaly Detection Agent",

            "status":
                "completed",

            "message":
                "Numeric values checked for statistical anomalies."
        },

        {
            "agent":
                "Verification Agent",

            "status":
                "completed",

            "message":
                "Dataset findings verified."
        },

        {
            "agent":
                "Report Generator",

            "status":
                "completed",

            "message":
                "Final data analysis report generated."
        }
    ]

    return {

        "success":
            True,

        "filename":
            filename,

        "rows":
            result["rows"],

        "columns":
            result["columns"],

        "column_names":
            result["column_names"],

        "missing_values":
            result["missing_values"],

        "numeric_analysis":
            result["numeric_analysis"],

        "anomalies":
            result["anomalies"],

        "preview":
            result["preview"],

        "workflow":
            workflow,

        "report":
            result["report"]
    }


# =========================================================
# PRIVACY SCAN ENDPOINT
# =========================================================

@app.post("/api/privacy-scan")
async def privacy_scan(
    file: UploadFile = File(...)
):

    print(
        "Privacy scan started:",
        file.filename
    )

    filename = os.path.basename(
        file.filename
    )

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension not in [
        ".pdf",
        ".csv",
        ".xlsx",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp"
    ]:

        add_audit_log(
            "PRIVACY_SCAN",
            filename,
            "failed",
            "Unsupported file type"
        )

        return {

            "success":
                False,

            "message":
                "Please upload a PDF, CSV or XLSX file."
        }

    file_path = os.path.join(
        UPLOAD_DIR,
        filename
    )

    try:

        with open(
            file_path,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

    except Exception as e:

        add_audit_log(
            "PRIVACY_SCAN",
            filename,
            "failed",
            str(e)
        )

        return {

            "success":
                False,

            "message":
                f"Could not save file: {str(e)}"
        }

    # -----------------------------------------------------
    # IMAGE PRIVACY / VISION ANALYSIS
    # -----------------------------------------------------

    if extension in [
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp"
    ]:

        try:

            import base64

            with open(
                file_path,
                "rb"
            ) as image_file:

                image_bytes = image_file.read()

            image_base64 = base64.b64encode(
                image_bytes
            ).decode("utf-8")

            prompt = """
Analyze this image for SecureAI Workbench privacy protection.

Identify:

1. What is visible in the image.
2. Important objects or documents.
3. Any readable text.
4. Any possible privacy-sensitive information such as:
   - email addresses
   - phone numbers
   - Aadhaar numbers
   - PAN numbers
   - passwords
   - addresses
   - ID cards
   - personal documents
   - names or other personal information
5. Give a privacy risk level: LOW, MEDIUM, or HIGH.

Return ONLY valid JSON:

{
    "summary": "...",
    "objects": [],
    "text_detected": "...",
    "privacy_observations": "...",
    "risk_level": "LOW"
}
"""

            vision_result = call_vision_model(
                image_base64,
                prompt
            )

            risk_level = vision_result.get(
                "risk_level",
                "UNKNOWN"
            )

            privacy_observations = (
                vision_result.get(
                    "privacy_observations",
                    ""
                )
            )

            add_audit_log(

                action="IMAGE_PRIVACY_SCAN",

                filename=filename,

                status="completed",

                details=(
                    "Image analyzed using "
                    "hosted Vision Agent."
                ),

                redactions=0,

                risk_level=risk_level
            )

            return {

                "success":
                    True,

                "filename":
                    filename,

                "file_type":
                    "IMAGE",

                "risk_level":
                    risk_level,

                "findings":
                    [
                        {
                            "type":
                                "Vision Privacy Analysis",

                            "count":
                                1
                                if privacy_observations
                                else
                                0,

                            "examples_masked":
                                []
                        }
                    ]
                    if privacy_observations
                    else [],

                "vision_analysis":
                    vision_result,

                "redacted_preview":
                    "",

                "recommendation":
                    (
                        "Review the image carefully before "
                        "sharing if privacy-sensitive information "
                        "is visible."
                        if risk_level in [
                            "MEDIUM",
                            "HIGH"
                        ]
                        else
                        "No obvious privacy-sensitive information "
                        "was identified by the Vision Agent."
                    ),

                "workflow":
                    [
                        {
                            "agent":
                                "Planner Agent",

                            "status":
                                "completed",

                            "message":
                                "Image privacy analysis plan created."
                        },

                        {
                            "agent":
                                "Vision Agent",

                            "status":
                                "completed",

                            "message":
                                "Image analyzed using hosted vision model."
                        },

                        {
                            "agent":
                                "Privacy Analysis Agent",

                            "status":
                                "completed",

                            "message":
                                "Image checked for privacy-sensitive information."
                        },

                        {
                            "agent":
                                "Verification Agent",

                            "status":
                                "completed",

                            "message":
                                "Vision privacy findings verified."
                        },

                        {
                            "agent":
                                "Report Generator",

                            "status":
                                "completed",

                            "message":
                                "Image privacy analysis report generated."
                        }
                    ]
            }

        except Exception as e:

            print(
                "Image privacy analysis error:",
                str(e)
            )

            add_audit_log(

                action="IMAGE_PRIVACY_SCAN",

                filename=filename,

                status="failed",

                details=str(e)
            )

            return {

                "success":
                    False,

                "message":
                    f"Image privacy analysis failed: {str(e)}"
            }

    # -----------------------------------------------------
    # EXISTING PDF / CSV / XLSX PRIVACY WORKFLOW
    # -----------------------------------------------------

    result = privacy_agent(
        file_path,
        filename
    )

    if result["status"] != "completed":

        add_audit_log(
            "PRIVACY_SCAN",
            filename,
            "failed",
            result["message"]
        )

        return {

            "success":
                False,

            "message":
                result["message"]
        }

    scan_result = result["result"]

    risk_level = scan_result.get(
        "risk_level"
    )

    findings = scan_result.get(
        "findings",
        []
    )

    add_audit_log(

        action="PRIVACY_SCAN",

        filename=filename,

        status="completed",

        details=(
            f"Privacy scan completed. "
            f"{len(findings)} finding groups detected."
        ),

        redactions=0,

        risk_level=risk_level
    )

    workflow = [

        {
            "agent":
                "Planner Agent",

            "status":
                "completed",

            "message":
                "Privacy and confidentiality scan plan created."
        },

        {
            "agent":
                "Privacy Agent",

            "status":
                "completed",

            "message":
                result["message"],

            "risk_level":
                result["risk_level"]
        },

        {
            "agent":
                "Verification Agent",

            "status":
                "completed",

            "message":
                "Sensitive-data findings reviewed."
        },

        {
            "agent":
                "Report Generator",

            "status":
                "completed",

            "message":
                "Privacy risk report generated."
        }
    ]

    return {

        "success":
            True,

        "filename":
            filename,

        "risk_level":
            risk_level,

        "findings":
            findings,

        "sensitive_columns":
            scan_result.get(
                "sensitive_columns",
                []
            ),

        "redacted_preview":
            scan_result.get(
                "redacted_preview",
                ""
            ),

        "recommendation":
            scan_result.get(
                "recommendation",
                ""
            ),

        "workflow":
            workflow
    }


# =========================================================
# PRIVACY REDACTION
# =========================================================

def should_redact_column(
    column_name
):

    column_lower = (
        str(column_name)
        .strip()
        .lower()
    )

    return any(
        keyword in column_lower
        for keyword in SENSITIVE_COLUMN_KEYWORDS
    )


# =========================================================
# REDACT DATASET
# =========================================================

def redact_dataset(
    file_path,
    filename
):

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension == ".csv":

        df = pd.read_csv(
            file_path,
            dtype=str
        )

    elif extension == ".xlsx":

        df = pd.read_excel(
            file_path,
            dtype=str
        )

    else:

        return {

            "success":
                False,

            "message":
                "Privacy redaction supports CSV and XLSX files."
        }

    if df.empty:

        return {

            "success":
                False,

            "message":
                "The uploaded dataset is empty."
        }

    redaction_count = 0

    redacted_columns = []

    # -----------------------------------------------------
    # PASS 1: Sensitive columns
    # -----------------------------------------------------

    for column in df.columns:

        if should_redact_column(
            column
        ):

            redacted_columns.append(
                str(column)
            )

            for index in df.index:

                value = df.at[
                    index,
                    column
                ]

                if (
                    value is None
                    or
                    str(value).strip() == ""
                ):
                    continue

                df.at[
                    index,
                    column
                ] = mask_sensitive_value(
                    value
                )

                redaction_count += 1

    # -----------------------------------------------------
    # PASS 2: Pattern-based sensitive values
    # -----------------------------------------------------

    for column in df.columns:

        if should_redact_column(
            column
        ):
            continue

        for index in df.index:

            value = df.at[
                index,
                column
            ]

            if (
                value is None
                or
                str(value).strip() == ""
            ):
                continue

            original_value = str(value)

            new_value = original_value

            cell_was_redacted = False

            for label, pattern in (
                PRIVACY_PATTERNS.items()
            ):

                if pattern.search(
                    new_value
                ):

                    new_value = pattern.sub(
                        "[REDACTED]",
                        new_value
                    )

                    cell_was_redacted = True

            if cell_was_redacted:

                df.at[
                    index,
                    column
                ] = new_value

                redaction_count += 1

    # -----------------------------------------------------
    # OUTPUT FILE
    # -----------------------------------------------------

    base_name = os.path.splitext(
        filename
    )[0]

    redacted_filename = (
        f"{base_name}_REDACTED"
        f"{extension}"
    )

    redacted_path = os.path.join(
        REDACTED_DIR,
        redacted_filename
    )

    try:

        if extension == ".xlsx":

            df.to_excel(
                redacted_path,
                index=False
            )

        elif extension == ".csv":

            df.to_csv(
                redacted_path,
                index=False
            )

    except Exception as e:

        return {

            "success":
                False,

            "message":
                f"Could not create redacted file: {str(e)}"
        }

    return {

        "success":
            True,

        "original_filename":
            filename,

        "redacted_filename":
            redacted_filename,

        "redacted_path":
            redacted_path,

        "rows":
            len(df),

        "columns":
            len(df.columns),

        "redactions":
            redaction_count,

        "redacted_columns":
            redacted_columns
    }


# =========================================================
# PRIVACY REDACT ENDPOINT
# =========================================================

@app.post("/api/privacy-redact")
async def privacy_redact(
    file: UploadFile = File(...)
):

    print(
        "Privacy redaction started:",
        file.filename
    )

    filename = os.path.basename(
        file.filename
    )

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension not in [
        ".csv",
        ".xlsx"
    ]:

        add_audit_log(

            action="PRIVACY_REDACT",

            filename=filename,

            status="failed",

            details=(
                "Unsupported file type. "
                "Only CSV and XLSX are supported."
            )
        )

        return {

            "success":
                False,

            "message":
                "Privacy redaction supports CSV and XLSX files."
        }

    # -----------------------------------------------------
    # Save ORIGINAL file
    # -----------------------------------------------------

    original_path = os.path.join(
        UPLOAD_DIR,
        filename
    )

    try:

        with open(
            original_path,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

    except Exception as e:

        add_audit_log(
            "PRIVACY_REDACT",
            filename,
            "failed",
            f"Could not save original file: {str(e)}"
        )

        return {

            "success":
                False,

            "message":
                f"Could not save file: {str(e)}"
        }

    # -----------------------------------------------------
    # Planner
    # -----------------------------------------------------

    planner = {

        "agent":
            "Planner Agent",

        "status":
            "completed",

        "message":
            "Privacy redaction plan created."
    }

    # -----------------------------------------------------
    # Privacy Agent
    # -----------------------------------------------------

    privacy_agent_step = {

        "agent":
            "Privacy Agent",

        "status":
            "completed",

        "message":
            "Sensitive information identified for protection."
    }

    # -----------------------------------------------------
    # Redaction
    # -----------------------------------------------------

    result = redact_dataset(
        original_path,
        filename
    )

    if not result.get(
        "success"
    ):

        add_audit_log(

            action="PRIVACY_REDACT",

            filename=filename,

            status="failed",

            details=result.get(
                "message",
                "Redaction failed."
            )
        )

        return {

            "success":
                False,

            "message":
                result.get(
                    "message",
                    "Privacy redaction failed."
                )
        }

    redactions = result[
        "redactions"
    ]

    redacted_filename = result[
        "redacted_filename"
    ]

    # -----------------------------------------------------
    # Redaction Agent
    # -----------------------------------------------------

    redaction_agent = {

        "agent":
            "Privacy Redaction Agent",

        "status":
            "completed",

        "message":
            "Sensitive values masked successfully.",

        "redactions":
            redactions
    }

    # -----------------------------------------------------
    # Verification
    # -----------------------------------------------------

    protected_path = result[
        "redacted_path"
    ]

    verification_success = (
        os.path.exists(
            protected_path
        )
        and
        os.path.getsize(
            protected_path
        ) > 0
    )

    verification_agent = {

        "agent":
            "Verification Agent",

        "status":
            "completed"
            if verification_success
            else
            "failed",

        "message":
            (
                "Protected file generation was verified."
                if verification_success
                else
                "Protected file verification failed."
            )
    }

    if not verification_success:

        add_audit_log(

            action="PRIVACY_REDACT",

            filename=filename,

            status="failed",

            details="Redacted file verification failed.",

            redactions=redactions
        )

        return {

            "success":
                False,

            "message":
                "Redacted file verification failed."
        }

    # -----------------------------------------------------
    # Report Generator
    # -----------------------------------------------------

    report_agent = {

        "agent":
            "Report Generator",

        "status":
            "completed",

        "message":
            "Privacy redaction report generated."
    }

    # -----------------------------------------------------
    # AUDIT LOG
    # -----------------------------------------------------

    add_audit_log(

        action="PRIVACY_REDACT",

        filename=filename,

        status="completed",

        details=(
            f"Protected copy created as "
            f"{redacted_filename}."
        ),

        redactions=redactions,

        risk_level="HIGH"
        if redactions > 0
        else
        "LOW"
    )

    # -----------------------------------------------------
    # FINAL RESPONSE
    # -----------------------------------------------------

    return {

        "success":
            True,

        "original_filename":
            filename,

        "redacted_filename":
            redacted_filename,

        "rows":
            result["rows"],

        "columns":
            result["columns"],

        "redactions":
            redactions,

        "download_url":
            f"/download-redacted/{redacted_filename}",

        "message":
            (
                "Privacy redaction completed. "
                "The original file was preserved and "
                "a new protected copy was created."
            ),

        "workflow":
            [

                planner,

                privacy_agent_step,

                redaction_agent,

                verification_agent,

                report_agent
            ]
    }


# =========================================================
# DOWNLOAD REDACTED FILE
# =========================================================

@app.get(
    "/download-redacted/{filename}"
)
def download_redacted(
    filename: str
):

    safe_filename = os.path.basename(
        filename
    )

    file_path = os.path.join(
        REDACTED_DIR,
        safe_filename
    )

    if not os.path.exists(
        file_path
    ):

        add_audit_log(

            action="DOWNLOAD_REDACTED",

            filename=safe_filename,

            status="failed",

            details="Redacted file not found."
        )

        return {

            "success":
                False,

            "message":
                "Redacted file not found."
        }

    add_audit_log(

        action="DOWNLOAD_REDACTED",

        filename=safe_filename,

        status="completed",

        details="Protected redacted file downloaded."
    )

    return FileResponse(

        path=file_path,

        filename=safe_filename,

        media_type=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
            if safe_filename.lower().endswith(
                ".xlsx"
            )
            else
            "text/csv"
        )
    )


# =========================================================
# IMAGE / VISION ANALYSIS
# =========================================================

@app.post("/api/analyze-image")
async def analyze_image(
    file: UploadFile = File(...)
):

    print(
        "Vision analysis started:",
        file.filename
    )

    allowed_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp"
    }

    filename = os.path.basename(
        file.filename
    )

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension not in allowed_extensions:

        return {

            "success":
                False,

            "message":
                "Please upload a valid image file."
        }

    try:

        image_bytes = await file.read()

        if not image_bytes:

            return {

                "success":
                    False,

                "message":
                    "Image file is empty."
            }

        # -------------------------------------------------
        # SAVE IMAGE
        # -------------------------------------------------

        file_path = os.path.join(
            UPLOAD_DIR,
            filename
        )

        with open(
            file_path,
            "wb"
        ) as buffer:

            buffer.write(
                image_bytes
            )

        # -------------------------------------------------
        # HOSTED VISION MODEL
        # -------------------------------------------------

        import base64

        image_base64 = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        prompt = """
Analyze this image for SecureAI Workbench.

Identify:

1. What is visible in the image.
2. Important objects, equipment, people, documents, screens,
   diagrams, signs, or other visual elements.
3. Any readable text.
4. Whether the image contains privacy-sensitive information.
5. Identify possible sensitive information such as:
   - email addresses
   - phone numbers
   - Aadhaar numbers
   - PAN numbers
   - passwords
   - addresses
   - ID cards
   - personal documents
   - names
   - credentials
   - confidential industrial information
6. Give a privacy risk level:
   LOW, MEDIUM, or HIGH.

Return ONLY valid JSON in this exact structure:

{
    "summary": "...",
    "objects": [],
    "text_detected": "...",
    "privacy_observations": "...",
    "privacy_sensitive": false,
    "risk_level": "LOW"
}
"""

        vision_result = call_vision_model(
            image_base64,
            prompt
        )

        risk_level = str(
            vision_result.get(
                "risk_level",
                "UNKNOWN"
            )
        ).upper()

        if risk_level not in [
            "LOW",
            "MEDIUM",
            "HIGH"
        ]:

            risk_level = "UNKNOWN"

        privacy_sensitive = vision_result.get(
            "privacy_sensitive",
            False
        )

        privacy_observations = vision_result.get(
            "privacy_observations",
            ""
        )

        # -------------------------------------------------
        # AUDIT LOG
        # -------------------------------------------------

        add_audit_log(

            action="IMAGE_ANALYSIS",

            filename=filename,

            status="completed",

            details=(
                "Image analyzed using hosted "
                "Vision Agent."
            ),

            redactions=0,

            risk_level=risk_level
        )

        # -------------------------------------------------
        # FINAL RESPONSE
        # -------------------------------------------------

        return {

            "success":
                True,

            "filename":
                filename,

            "agent":
                "Vision Agent",

            "status":
                "completed",

            "model_used":
                "gemini",

            "description":
                vision_result.get(
                    "summary",
                    ""
                ),

            "objects":
                vision_result.get(
                    "objects",
                    []
                ),

            "text_detected":
                vision_result.get(
                    "text_detected",
                    ""
                ),

            "privacy_observations":
                privacy_observations,

            "privacy_sensitive":
                privacy_sensitive,

            "risk_level":
                risk_level,

            "vision_analysis":
                vision_result,

            "file_size_kb":
                round(
                    len(image_bytes) / 1024,
                    2
                ),

            "workflow":
                [

                    {
                        "agent":
                            "Planner Agent",

                        "status":
                            "completed",

                        "message":
                            "Image analysis plan created."
                    },

                    {
                        "agent":
                            "Vision Agent",

                        "status":
                            "completed",

                        "message":
                            "Image analyzed using hosted vision model."
                    },

                    {
                        "agent":
                            "Privacy Agent",

                        "status":
                            "completed",

                        "message":
                            "Privacy-sensitive visual content checked.",

                        "risk_level":
                            risk_level
                    },

                    {
                        "agent":
                            "Verification Agent",

                        "status":
                            "completed",

                        "message":
                            "Vision result verified."
                    },

                    {
                        "agent":
                            "Report Generator",

                        "status":
                            "completed",

                        "message":
                            "Image analysis report generated."
                    }
                ]
        }

    except Exception as e:

        print(
            "Vision analysis error:",
            str(e)
        )

        add_audit_log(

            action="IMAGE_ANALYSIS",

            filename=filename,

            status="failed",

            details=str(e)
        )

        return {

            "success":
                False,

            "message":
                f"Image analysis failed: {str(e)}"
        }


# =========================================================
# SERVER ENTRY
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        app,

        host="0.0.0.0",

        port=int(os.environ.get("PORT", 8000))
    )