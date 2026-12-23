import ast
import math
import operator
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import nltk
import PyPDF2
import requests
from flask import Flask, jsonify, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# Environment & Configuration
# ---------------------------

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv_file(env_path: Path) -> None:
    """Lightweight .env loader (no external dependency required)."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except Exception as exc:
        print(f"Warning: could not read .env file: {exc}")


load_dotenv_file(BASE_DIR / ".env")

# Check local NLTK corpora without blocking startup on offline downloads
NLTK_AVAILABLE = False
try:
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    nltk.data.find("corpora/stopwords")
    nltk.data.find("tokenizers/punkt")
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit
app.config["JSON_SORT_KEYS"] = False

MAX_RESUME_CHARS = 30000
MAX_HISTORY_TURNS = 12
MAX_CHAT_MESSAGE_CHARS = 4000

FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don",
    "should", "now", "also", "must", "would", "could", "shall", "may", "might", "etc", "via",
    "per", "using", "used", "use", "like", "well", "good", "strong", "ability", "able", "work",
    "working", "role", "team", "company", "looking", "seeking", "ideal", "candidate", "required",
    "requirements", "preferred", "responsibilities", "including", "years", "year", "plus",
}

TECH_SPECIAL_TOKENS = [
    "c++", "c#", ".net", "asp.net", "node.js", "next.js", "react.js", "vue.js", "angular.js",
    "express.js", "nest.js", "ci/cd", "rest api", "restful api", "graphql", "tailwind css",
    "scikit-learn", "machine learning", "deep learning", "natural language processing",
    "data science", "data analysis", "project management", "product management", "ui/ux",
    "power bi", "google cloud", "spring boot", "ruby on rails",
]

SHORT_IMPORTANT_TERMS = {"ai", "ml", "ui", "ux", "qa", "go", "js", "ts", "db", "os", "bi", "vr", "ar", "sql", "aws", "gcp", "css", "api", "git", "php", "seo", "sem", "crm", "erp", "kpi", "roi", "nlp", "llm"}

ACTION_VERBS = {
    "led", "managed", "developed", "created", "designed", "implemented", "analyzed",
    "achieved", "improved", "optimized", "increased", "reduced", "built", "programmed",
    "formulated", "established", "coordinated", "directed", "executed", "organized",
    "spearheaded", "collaborated", "generated", "engineered", "launched", "supervised",
    "conducted", "delivered", "produced", "monitored", "evaluated", "automated",
    "streamlined", "mentored", "architected", "deployed", "resolved", "scaled",
}


# ---------------------------
# Security Headers & Errors
# ---------------------------

@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.errorhandler(413)
def handle_file_too_large(_error):
    return jsonify({"error": "Uploaded file is too large. Maximum allowed size is 10 MB."}), 413


@app.errorhandler(404)
def handle_not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return render_template("index.html"), 404


@app.errorhandler(500)
def handle_internal_error(_error):
    return jsonify({"error": "An unexpected server error occurred. Please try again."}), 500


# ---------------------------
# AI Provider Configuration
# ---------------------------

def get_ai_config():
    """Return active AI provider config without exposing API keys."""
    gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if gemini_key:
        model = (os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
        return {
            "ai_configured": True,
            "provider": "gemini",
            "provider_label": "Google Gemini",
            "model": model,
            "api_key": gemini_key,
        }

    openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if openai_key:
        base_url = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
        model = (os.environ.get("OPENAI_MODEL") or "gpt-4o-mini").strip()
        return {
            "ai_configured": True,
            "provider": "openai_compatible",
            "provider_label": "OpenAI-Compatible AI",
            "model": model,
            "base_url": base_url,
            "api_key": openai_key,
        }

    groq_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if groq_key:
        return {
            "ai_configured": True,
            "provider": "openai_compatible",
            "provider_label": "Groq AI",
            "model": (os.environ.get("GROQ_MODEL") or "openai/gpt-oss-20b").strip(),
            "base_url": "https://api.groq.com/openai/v1",
            "api_key": groq_key,
        }

    openrouter_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if openrouter_key:
        return {
            "ai_configured": True,
            "provider": "openai_compatible",
            "provider_label": "OpenRouter AI",
            "model": (os.environ.get("OPENROUTER_MODEL") or "meta-llama/llama-3.3-70b-instruct:free").strip(),
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": openrouter_key,
        }

    return {
        "ai_configured": False,
        "provider": "local",
        "provider_label": "Smart Local Mode",
        "model": None,
        "api_key": None,
    }


def get_public_ai_status():
    cfg = get_ai_config()
    return {
        "ai_configured": cfg["ai_configured"],
        "provider": cfg["provider"],
        "provider_label": cfg["provider_label"],
        "model": cfg["model"],
        "max_upload_mb": 10,
        "nltk_ready": NLTK_AVAILABLE,
    }


# ---------------------------
# PDF Validation & Extraction
# ---------------------------

def is_valid_pdf(uploaded_file) -> tuple[bool, str]:
    """Validate extension and PDF magic header."""
    filename = (uploaded_file.filename or "").strip()
    if not filename:
        return False, "No file selected."
    if not filename.lower().endswith(".pdf"):
        return False, f"'{filename}' is not a PDF file. Please upload PDF documents only."

    stream = uploaded_file.stream
    pos = stream.tell()
    try:
        header = stream.read(5)
    finally:
        stream.seek(pos)

    if header != b"%PDF-":
        return False, f"'{filename}' does not appear to be a valid PDF file."
    return True, ""


def extract_text_from_pdf(uploaded_file) -> tuple[str, str]:
    """Extract text from a PDF FileStorage object. Returns (text, error_message)."""
    try:
        uploaded_file.stream.seek(0)
        pdf_reader = PyPDF2.PdfReader(uploaded_file.stream)
        if getattr(pdf_reader, "is_encrypted", False):
            try:
                decrypted = pdf_reader.decrypt("")
                if decrypted == 0:
                    return "", "This PDF is password-protected. Please upload an unlocked PDF."
            except Exception:
                return "", "This PDF is password-protected. Please upload an unlocked PDF."

        pages_text = []
        for page in pdf_reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages_text.append(page_text.strip())

        text = "\n\n".join(pages_text).strip()
        if not text:
            return "", "No selectable text was found in this PDF. It may be a scanned image PDF."
        return text, ""
    except Exception as exc:
        print(f"Error reading PDF '{uploaded_file.filename}': {exc}")
        return "", "Could not parse this PDF file. Please ensure it is not corrupted."


# ---------------------------
# Text Processing & NLP
# ---------------------------

def clean_text(text: str) -> str:
    """Lowercase text, remove noise punctuation, and standardize whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_stopwords_set() -> set:
    if NLTK_AVAILABLE:
        try:
            return set(stopwords.words("english")) | FALLBACK_STOPWORDS
        except Exception:
            pass
    return FALLBACK_STOPWORDS


def remove_stopwords(text: str) -> str:
    if not text:
        return ""
    stop_words = get_stopwords_set()
    if NLTK_AVAILABLE:
        try:
            tokens = word_tokenize(text)
            return " ".join(w for w in tokens if w not in stop_words)
        except Exception:
            pass
    return " ".join(w for w in text.split() if w not in stop_words)


def extract_special_terms(text: str) -> set:
    """Detect technical terms with punctuation or multi-word phrases."""
    if not text:
        return set()
    low = text.lower()
    found = set()
    for term in TECH_SPECIAL_TOKENS:
        pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
        if re.search(pattern, low):
            found.add(term)
    return found


def extract_meaningful_terms(text: str) -> set:
    """Extract normalized meaningful words + short tech terms + special tokens."""
    cleaned = remove_stopwords(clean_text(text))
    words = {
        w for w in cleaned.split()
        if len(w) > 2 or w in SHORT_IMPORTANT_TERMS
    }
    words.update(extract_special_terms(text))
    return words


def calculate_similarity(resume_text: str, job_description: str) -> float:
    """Blend TF-IDF cosine similarity with keyword coverage for balanced scoring."""
    resume_processed = remove_stopwords(clean_text(resume_text))
    job_processed = remove_stopwords(clean_text(job_description))

    if not resume_processed.strip() or not job_processed.strip():
        return 0.0

    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf_matrix = vectorizer.fit_transform([resume_processed, job_processed])
        tfidf_sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    except Exception as exc:
        print(f"TF-IDF similarity error: {exc}")
        tfidf_sim = 0.0

    job_terms = extract_meaningful_terms(job_description)
    resume_terms = extract_meaningful_terms(resume_text)
    coverage = (len(job_terms & resume_terms) / len(job_terms)) if job_terms else 0.0

    # Weighted blend avoids overly harsh scores on concise resumes
    blended = (tfidf_sim * 0.55) + (coverage * 0.45)
    return round(min(max(blended * 100, 0.0), 100.0), 2)


def find_missing_keywords(resume_text: str, job_text: str, limit: int = 25) -> list[str]:
    resume_terms = extract_meaningful_terms(resume_text)
    job_terms = extract_meaningful_terms(job_text)
    missing = job_terms - resume_terms

    # Prioritize terms that appear more frequently in the JD
    job_lower = job_text.lower()
    scored = []
    for term in missing:
        count = len(re.findall(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", job_lower))
        scored.append((term, count))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [term for term, _ in scored[:limit]]


def compare_skills(resume_text: str, job_text: str, limit: int = 40) -> list[str]:
    resume_terms = extract_meaningful_terms(resume_text)
    job_terms = extract_meaningful_terms(job_text)
    common = sorted(resume_terms & job_terms)
    return common[:limit]


def get_top_keywords(resume_text: str, limit: int = 30) -> list[dict]:
    resume_clean = remove_stopwords(clean_text(resume_text))
    words = [w for w in resume_clean.split() if len(w) > 2 or w in SHORT_IMPORTANT_TERMS]
    counts = Counter(words).most_common(limit)
    return [{"word": w, "count": c} for w, c in counts]


def calculate_direct_ats_score_internal(resume_text: str) -> tuple[int, list[str], dict]:
    """Evaluate resume structure directly without a Job Description."""
    clean_resume = resume_text.lower()
    score = 15  # Base score
    issues = []

    experience_keywords = [
        "experience", "work history", "employment", "professional background",
        "professional experience", "positions held", "internship",
    ]
    education_keywords = [
        "education", "academic", "university", "college", "degree",
        "qualifications", "b.tech", "b.e", "b.sc", "m.sc", "mba", "bachelor", "master",
    ]
    skills_keywords = [
        "skills", "technologies", "technical skills", "expertise",
        "core competencies", "specialties", "proficiencies", "tech stack",
    ]
    projects_keywords = [
        "projects", "personal projects", "portfolio", "key projects",
        "academic projects", "accomplishments",
    ]

    has_experience = any(kw in clean_resume for kw in experience_keywords)
    has_education = any(kw in clean_resume for kw in education_keywords)
    has_skills = any(kw in clean_resume for kw in skills_keywords)
    has_projects = any(kw in clean_resume for kw in projects_keywords)

    if has_experience:
        score += 20
    else:
        issues.append("Work experience section was not detected. Include roles, companies, dates, and impact bullets.")

    if has_education:
        score += 15
    else:
        issues.append("Education section is missing. List your degree, institution, and graduation year.")

    if has_skills:
        score += 15
    else:
        issues.append("Skills section is missing. Add a dedicated section so screeners can index your core abilities.")

    if has_projects:
        score += 10
    else:
        issues.append("Projects section is missing. Highlight 2–3 practical projects with outcomes and tech used.")

    email_pattern = r"[\w\.-]+@[\w\.-]+\.\w+"
    phone_pattern = r"(?:(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}|\b\d{10}\b)"
    has_email = bool(re.search(email_pattern, resume_text))
    has_phone = bool(re.search(phone_pattern, resume_text))
    has_links = bool(re.search(r"(linkedin\.com|github\.com|portfolio)", clean_resume))

    if has_email:
        score += 5
    else:
        issues.append("Contact email address not found. Place a clear email address near the top.")

    if has_phone:
        score += 5
    else:
        issues.append("Phone number not found. Add a reachable phone number for recruiter outreach.")

    word_count = len(resume_text.split())
    word_count_ok = 300 <= word_count <= 1000
    if word_count_ok:
        score += 5
    elif word_count < 300:
        issues.append(f"Low word count ({word_count} words). Aim for 400–800 words detailing achievements and scope.")
    else:
        issues.append(f"High word count ({word_count} words). Keep your resume focused on 1–2 pages (400–800 words).")

    words_in_resume = set(clean_text(resume_text).split())
    found_verbs = sorted(ACTION_VERBS & words_in_resume)
    if len(found_verbs) >= 5:
        score += 5
    else:
        issues.append(
            f"Few strong action verbs found ({len(found_verbs)}). Start bullets with verbs like 'Built', 'Led', 'Improved', or 'Automated'."
        )

    quantified_matches = re.findall(r"\b\d+(?:\.\d+)?\s?(?:%|x|\+|k|m|million|billion|hrs?|hours?|days?|users?|clients?)\b", clean_resume)
    has_metrics = len(quantified_matches) >= 2
    if has_metrics:
        score += 5
    else:
        issues.append("Limited measurable impact detected. Quantify achievements with numbers (e.g., 'reduced load time by 35%').")

    checks = [
        {"label": "Work Experience", "passed": has_experience, "detail": "Detected" if has_experience else "Missing section"},
        {"label": "Education", "passed": has_education, "detail": "Detected" if has_education else "Missing section"},
        {"label": "Skills Section", "passed": has_skills, "detail": "Detected" if has_skills else "Missing section"},
        {"label": "Projects", "passed": has_projects, "detail": "Detected" if has_projects else "Recommended"},
        {"label": "Email Address", "passed": has_email, "detail": "Found" if has_email else "Missing"},
        {"label": "Phone Number", "passed": has_phone, "detail": "Found" if has_phone else "Missing"},
        {"label": "Online Profile", "passed": has_links, "detail": "LinkedIn/GitHub found" if has_links else "Optional"},
        {"label": "Word Count", "passed": word_count_ok, "detail": f"{word_count} words"},
        {"label": "Action Verbs", "passed": len(found_verbs) >= 5, "detail": f"{len(found_verbs)} found"},
        {"label": "Quantified Metrics", "passed": has_metrics, "detail": f"{len(quantified_matches)} metrics"},
    ]

    stats = {
        "has_experience": has_experience,
        "has_education": has_education,
        "has_skills": has_skills,
        "has_projects": has_projects,
        "has_email": has_email,
        "has_phone": has_phone,
        "has_links": has_links,
        "has_metrics": has_metrics,
        "word_count": word_count,
        "action_verbs_count": len(found_verbs),
        "action_verbs_found": found_verbs[:12],
        "metrics_count": len(quantified_matches),
        "checks": checks,
    }

    return min(score, 100), issues, stats


def extract_candidate_name(resume_text: str, filename: str) -> str:
    """Extract candidate name from first few lines or fall back to cleaned filename."""
    lines = [line.strip() for line in resume_text.splitlines() if line.strip()]
    skip_tokens = ("@", "http", "www.", "resume", "cv", "page", "curriculum", "linkedin", "github", "phone")

    for line in lines[:6]:
        low = line.lower()
        if any(tok in low for tok in skip_tokens) or re.search(r"\d", line):
            continue
        words = line.split()
        if 2 <= len(words) <= 4:
            cleaned_line = re.sub(r"[^a-zA-Z\s.\-]", "", line).strip()
            if cleaned_line and len(cleaned_line.split()) == len(words):
                return cleaned_line.title() if cleaned_line.isupper() else cleaned_line

    base = os.path.splitext(os.path.basename(filename))[0]
    base = re.sub(r"[^a-zA-Z0-9\s\-_]", "", base)
    return base.replace("-", " ").replace("_", " ").strip().title() or "Candidate"


# ---------------------------
# Flask Page & API Routes
# ---------------------------

@app.route("/")
def index():
    return render_template("index.html", ai_status=get_public_ai_status())


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(get_public_ai_status())


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Analyze a single resume PDF (direct ATS audit or job-description match)."""
    if "resume" not in request.files:
        return jsonify({"error": "No resume file uploaded."}), 400

    file = request.files["resume"]
    valid, validation_error = is_valid_pdf(file)
    if not valid:
        return jsonify({"error": validation_error}), 400

    job_description = (request.form.get("job_description") or "").strip()
    resume_text, extract_error = extract_text_from_pdf(file)
    if extract_error:
        return jsonify({"error": extract_error}), 400

    ats_score, issues, stats = calculate_direct_ats_score_internal(resume_text)
    top_keywords = get_top_keywords(resume_text, limit=30)
    candidate_name = extract_candidate_name(resume_text, file.filename)

    # Cap stored resume text returned to frontend for chat context
    trimmed_text = resume_text[:MAX_RESUME_CHARS]

    if not job_description:
        return jsonify({
            "is_direct": True,
            "filename": file.filename,
            "candidate_name": candidate_name,
            "match_score": ats_score,
            "ats_score": ats_score,
            "resume_word_count": stats["word_count"],
            "stats": stats,
            "issues": issues,
            "top_keywords": top_keywords,
            "resume_text": trimmed_text,
        })

    match_score = calculate_similarity(resume_text, job_description)
    missing_keywords = find_missing_keywords(resume_text, job_description, limit=25)
    matching_skills = compare_skills(resume_text, job_description, limit=40)

    return jsonify({
        "is_direct": False,
        "filename": file.filename,
        "candidate_name": candidate_name,
        "match_score": match_score,
        "ats_score": ats_score,
        "resume_word_count": stats["word_count"],
        "jd_word_count": len(job_description.split()),
        "matching_skills": matching_skills,
        "missing_keywords": missing_keywords,
        "top_keywords": top_keywords,
        "issues": issues,
        "stats": stats,
        "resume_text": trimmed_text,
    })


@app.route("/api/rank", methods=["POST"])
def rank_resumes():
    """Rank multiple PDF resumes against a target job description."""
    if "resumes" not in request.files:
        return jsonify({"error": "No resume files uploaded."}), 400

    files = request.files.getlist("resumes")
    job_description = (request.form.get("job_description") or "").strip()

    if not files or all(not (f.filename or "").strip() for f in files):
        return jsonify({"error": "Please select at least one PDF resume."}), 400

    if not job_description:
        return jsonify({"error": "Please paste a job description to rank candidates."}), 400

    candidates = []
    skipped_files = []

    for file in files:
        filename = (file.filename or "unnamed").strip()
        valid, validation_error = is_valid_pdf(file)
        if not valid:
            skipped_files.append({"filename": filename, "reason": validation_error})
            continue

        resume_text, extract_error = extract_text_from_pdf(file)
        if extract_error:
            skipped_files.append({"filename": filename, "reason": extract_error})
            continue

        score = calculate_similarity(resume_text, job_description)
        ats_score, issues, stats = calculate_direct_ats_score_internal(resume_text)
        matching_skills = compare_skills(resume_text, job_description, limit=30)
        missing_keywords = find_missing_keywords(resume_text, job_description, limit=25)
        candidate_name = extract_candidate_name(resume_text, filename)

        candidates.append({
            "name": candidate_name,
            "filename": filename,
            "score": score,
            "ats_score": ats_score,
            "word_count": stats["word_count"],
            "matching_skills_count": len(matching_skills),
            "matching_skills": matching_skills,
            "missing_keywords_count": len(missing_keywords),
            "missing_keywords": missing_keywords,
            "issues_count": len(issues),
            "issues": issues[:6],
            "has_email": stats["has_email"],
            "has_phone": stats["has_phone"],
        })

    if not candidates:
        return jsonify({
            "error": "No valid readable PDF resumes could be processed.",
            "skipped_files": skipped_files,
        }), 400

    candidates.sort(key=lambda item: (item["score"], item["ats_score"]), reverse=True)
    scores = [c["score"] for c in candidates]
    summary = {
        "total_uploaded": len(files),
        "processed": len(candidates),
        "skipped": len(skipped_files),
        "avg_score": round(sum(scores) / len(scores), 1),
        "top_score": round(max(scores), 1),
        "shortlisted_count": sum(1 for s in scores if s >= 70),
    }

    return jsonify({
        "job_desc_word_count": len(job_description.split()),
        "candidates": candidates,
        "summary": summary,
        "skipped_files": skipped_files,
    })


# ---------------------------
# General-Purpose AI Assistant
# ---------------------------

def sanitize_history(raw_history) -> list[dict]:
    if not isinstance(raw_history, list):
        return []
    cleaned = []
    for item in raw_history[-MAX_HISTORY_TURNS:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role", "")
        content = str(item.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        cleaned.append({"role": role, "content": content[:3000]})
    return cleaned


def build_system_prompt(resume_text: str, job_description: str, include_resume_context: bool) -> str:
    base = (
        "You are CV-PRO Assistant, a helpful, intelligent, general-purpose AI assistant inside a resume "
        "analysis and recruiting web app. "
        "Follow these rules strictly:\n"
        "- Answer ANY general question the user asks (coding, writing, math, learning, productivity, "
        "everyday questions, career advice, resumes, etc.) — do NOT restrict yourself to resume topics.\n"
        "- Understand the user's real intent and respond in the same language/style they use "
        "(e.g., English, Hindi, or Hinglish).\n"
        "- Be natural, clear, accurate, and well-structured using clean Markdown.\n"
        "- If the user's request is ambiguous or missing key details, ask a brief clarifying question.\n"
        "- If you genuinely do not know something or cannot verify live/real-time facts, state that honestly "
        "instead of inventing an answer.\n"
        "- Use attached resume or job-description context ONLY when relevant to the user's question."
    )

    if include_resume_context and resume_text:
        base += (
            "\n\n--- OPTIONAL USER RESUME CONTEXT (use only if relevant) ---\n"
            f"{resume_text[:12000]}\n"
            "--- END RESUME CONTEXT ---"
        )
    if include_resume_context and job_description:
        base += (
            "\n\n--- OPTIONAL TARGET JOB DESCRIPTION (use only if relevant) ---\n"
            f"{job_description[:4000]}\n"
            "--- END JOB DESCRIPTION ---"
        )
    return base


def _extract_api_error(resp) -> str:
    """Return a short, safe error snippet from an HTTP error response."""
    try:
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict):
            msg = str(err.get("message") or "").strip()
        elif isinstance(err, str):
            msg = err.strip()
        else:
            msg = str(data.get("message") or "").strip()
        if msg:
            return msg[:160].replace("\n", " ")
    except Exception:
        pass
    return ""


def call_gemini_rest(cfg: dict, system_prompt: str, history: list[dict], message: str) -> tuple[str | None, str | None]:
    """Call Google Gemini REST API using requests (no extra SDK required)."""
    raw_turns = []
    for turn in history:
        gemini_role = "model" if turn["role"] == "assistant" else "user"
        raw_turns.append((gemini_role, turn["content"]))
    raw_turns.append(("user", message))

    # Gemini requires history to start with a user turn and alternate roles
    contents = []
    for role, text in raw_turns:
        if not contents and role == "model":
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            contents.append({"role": role, "parts": [{"text": text}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"maxOutputTokens": 1200},
    }

    models_to_try = [cfg["model"]]
    if cfg["model"] != "gemini-3.5-flash-lite":
        models_to_try.append("gemini-3.5-flash-lite")

    last_error = None
    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        try:
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": cfg["api_key"]},
                json=payload,
                timeout=30,
            )
            if resp.status_code == 404:
                last_error = f"Model '{model_name}' not found."
                continue
            if not resp.ok:
                detail = _extract_api_error(resp)
                last_error = f"Gemini API returned status {resp.status_code}" + (f": {detail}" if detail else ".")
                continue
            data = resp.json()
            candidates = data.get("candidates") or []
            if candidates:
                parts = candidates[0].get("content", {}).get("parts") or []
                text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
                if text:
                    return text, model_name
            last_error = "Gemini API returned an empty response."
        except Exception as exc:
            print(f"Gemini request failed ({model_name}): {exc}")
            last_error = "Could not reach Gemini API."
    return None, last_error


def call_openai_compatible(cfg: dict, system_prompt: str, history: list[dict], message: str) -> tuple[str | None, str | None]:
    """Call OpenAI or any OpenAI-compatible chat completions endpoint."""
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": message})

    url = f"{cfg['base_url']}/chat/completions"
    try:
        resp = requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {cfg['api_key']}",
            },
            json={
                "model": cfg["model"],
                "messages": messages,
                "temperature": 0.6,
                "max_tokens": 1200,
            },
            timeout=30,
        )
        if not resp.ok:
            detail = _extract_api_error(resp)
            return None, f"AI API returned status {resp.status_code}" + (f": {detail}" if detail else ".")
        data = resp.json()
        choices = data.get("choices") or []
        if choices:
            content = (choices[0].get("message") or {}).get("content", "").strip()
            if content:
                return content, cfg["model"]
        return None, "AI API returned an empty response."
    except Exception as exc:
        print(f"OpenAI-compatible request failed: {exc}")
        return None, "Could not reach configured AI API."


# Safe arithmetic evaluator using Python AST (never uses eval)
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": lambda x: math.sin(math.radians(x)),
    "cos": lambda x: math.cos(math.radians(x)),
    "log": math.log10,
}


def _safe_eval_node(node):
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_safe_eval_node(a) for a in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise ValueError("Unsupported expression")


def try_solve_math(message: str) -> str | None:
    """Detect and safely evaluate math, percentage, discount, and square-root questions."""
    low = message.strip().lower()

    # Discount pattern: "25% discount on 2000" / "20% off 1500"
    disc_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:discount\s+on|off(?:\s+on)?)\s+(\d+(?:\.\d+)?)", low)
    if disc_match:
        pct = float(disc_match.group(1))
        base = float(disc_match.group(2))
        saved = (pct / 100.0) * base
        final = base - saved
        return (
            f"**{pct:g}% off {base:g}**\n"
            f"- Discount saved: **{round(saved, 2):g}**\n"
            f"- Final amount: **{round(final, 2):g}**"
        )

    # Percentage pattern: "15% of 800" / "15% of 4800 kitna hoga"
    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", low)
    if pct_match:
        pct = float(pct_match.group(1))
        base = float(pct_match.group(2))
        result = (pct / 100.0) * base
        formatted = int(result) if result.is_integer() else round(result, 4)
        return f"**{pct:g}% of {base:g}** = **{formatted}**"

    # Natural "square root of N"
    sqrt_match = re.search(r"square\s+root\s+of\s+(\d+(?:\.\d+)?)", low)
    if sqrt_match:
        num = float(sqrt_match.group(1))
        result = math.sqrt(num)
        formatted = int(result) if result.is_integer() else round(result, 6)
        return f"**sqrt({num:g})** = **{formatted}**"

    # Clean common English/Hinglish prefixes and suffixes
    expr = re.sub(
        r"^(?:calculate|compute|solve|evaluate|what is|what's|whats|how much is|find)\s+",
        "",
        low,
    )
    expr = re.sub(r"\s+(?:kitna hoga|kitna hai|kya hoga|barabar|\?=|\?|=)\s*$", "", expr)
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**").rstrip("?=. ")
    if not re.search(r"\d", expr) or not re.search(r"[\+\-\*/%]|sqrt|log|sin|cos", expr):
        return None
    if not re.fullmatch(r"[\d\s\+\-\*/%\.\(\),a-z]+", expr):
        return None

    try:
        tree = ast.parse(expr, mode="eval")
        value = _safe_eval_node(tree)
        if isinstance(value, float):
            if math.isinf(value) or math.isnan(value):
                return None
            display = int(value) if value.is_integer() else round(value, 6)
        else:
            display = value
        return f"Result: `{expr}` = **{display}**"
    except ZeroDivisionError:
        return "Division by zero is undefined."
    except Exception:
        return None


def try_convert_units(message: str) -> str | None:
    """Handle exact offline unit conversions (length, weight, temp, data size)."""
    low = message.strip().lower()
    m = re.search(
        r"(?:convert\s+)?(-?\d+(?:\.\d+)?)\s*(km|kilometers?|mi|miles?|cm|m|meters?|ft|feet|foot|in|inch|inches|kg|kilograms?|lb|lbs|pounds?|g|grams?|c|celsius|f|fahrenheit|k|kelvin|tb|gb|mb|kb)\s+(?:to|in|into|me|mein)\s+(km|kilometers?|mi|miles?|cm|m|meters?|ft|feet|foot|in|inch|inches|kg|kilograms?|lb|lbs|pounds?|g|grams?|c|celsius|f|fahrenheit|k|kelvin|tb|gb|mb|kb)\b",
        low,
    )
    if not m:
        return None

    val = float(m.group(1))
    aliases = {
        "km": "km", "kilometer": "km", "kilometers": "km",
        "mi": "mi", "mile": "mi", "miles": "mi",
        "cm": "cm", "m": "m", "meter": "m", "meters": "m",
        "ft": "ft", "feet": "ft", "foot": "ft",
        "in": "in", "inch": "in", "inches": "in",
        "kg": "kg", "kilogram": "kg", "kilograms": "kg",
        "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
        "g": "g", "gram": "g", "grams": "g",
        "c": "c", "celsius": "c",
        "f": "f", "fahrenheit": "f",
        "k": "k", "kelvin": "k",
        "tb": "tb", "gb": "gb", "mb": "mb", "kb": "kb",
    }
    src = aliases[m.group(2)]
    dst = aliases[m.group(3)]
    if src == dst:
        return f"**{val:g} {src.upper()}** = **{val:g} {dst.upper()}**"

    # Temperature
    temp_units = {"c", "f", "k"}
    if src in temp_units and dst in temp_units:
        c = val if src == "c" else ((val - 32) * 5 / 9 if src == "f" else val - 273.15)
        out = c if dst == "c" else ((c * 9 / 5) + 32 if dst == "f" else c + 273.15)
        return f"**{val:g}°{src.upper()}** = **{round(out, 2):g}°{dst.upper()}**"

    # Linear factors
    groups = [
        {"m": 1.0, "km": 1000.0, "cm": 0.01, "mi": 1609.344, "ft": 0.3048, "in": 0.0254},
        {"g": 1.0, "kg": 1000.0, "lb": 453.59237},
        {"kb": 1.0, "mb": 1024.0, "gb": 1024.0 ** 2, "tb": 1024.0 ** 3},
    ]
    for grp in groups:
        if src in grp and dst in grp:
            result = (val * grp[src]) / grp[dst]
            return f"**{val:g} {src.upper()}** = **{round(result, 4):g} {dst.upper()}**"
    return None


def try_text_utility(message: str, include_resume_context: bool, resume_text: str) -> str | None:
    """Offline text utilities: word count, summarize, case convert, bullet rewrite."""
    msg = message.strip()
    low = msg.lower()

    # Word/char/sentence/reading-time count
    if re.search(r"\b(count words|word count|how many words|character count|kitne words)\b", low):
        quoted = re.search(r'["\'](.+?)["\']', msg, re.DOTALL)
        colon_part = msg.split(":", 1)[1].strip() if ":" in msg else ""
        target = quoted.group(1).strip() if quoted else colon_part
        if target:
            words = len(target.split())
            chars = len(target)
            chars_no_spaces = len(re.sub(r"\s+", "", target))
            sentences = max(1, len(re.findall(r"[.!?]+", target)))
            read_sec = max(5, round((words / 200) * 60))
            return (
                f"**Text Stats:**\n"
                f"- **Words:** {words}\n"
                f"- **Characters (with spaces):** {chars}\n"
                f"- **Characters (no spaces):** {chars_no_spaces}\n"
                f"- **Sentences:** {sentences}\n"
                f"- **Est. reading time:** ~{read_sec} sec"
            )
        if include_resume_context and resume_text:
            words = len(resume_text.split())
            return (
                f"Your currently loaded resume has approximately **{words} words** ({len(resume_text)} characters). "
                "The recommended target for most resumes is **400–800 words**."
            )
        return "Share the text like this: `count words: paste your text here`"

    # Summarize / key points
    sum_match = re.match(r"^(?:summarize|summary|tl;?dr|key points|bullets)\s*:\s*(.+)$", msg, re.IGNORECASE | re.DOTALL)
    if sum_match:
        body = sum_match.group(1).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.strip()) > 12]
        if not sentences:
            return "Please paste 2 or more sentences after `summarize:` so I can extract key points."
        top = sentences[:4]
        bullets = "\n".join(f"- {s}" for s in top)
        return f"**Key Points ({len(top)} of {len(sentences)} sentences):**\n{bullets}"

    # Case conversions
    upper_match = re.match(r"^(?:uppercase|to upper|caps)\s*:\s*(.+)$", msg, re.IGNORECASE | re.DOTALL)
    if upper_match:
        return f"```\n{upper_match.group(1).strip().upper()}\n```"

    lower_match = re.match(r"^(?:lowercase|to lower)\s*:\s*(.+)$", msg, re.IGNORECASE | re.DOTALL)
    if lower_match:
        return f"```\n{lower_match.group(1).strip().lower()}\n```"

    title_match = re.match(r"^(?:title ?case)\s*:\s*(.+)$", msg, re.IGNORECASE | re.DOTALL)
    if title_match:
        return f"```\n{title_match.group(1).strip().title()}\n```"

    # Resume bullet improvement helper
    bullet_match = re.match(r"^(?:improve bullet|rewrite bullet|fix bullet)\s*:\s*(.+)$", msg, re.IGNORECASE | re.DOTALL)
    if bullet_match:
        raw_b = bullet_match.group(1).strip().rstrip(".")
        return (
            f"**Original:** {raw_b}\n\n"
            f"**Stronger templates (replace brackets with real numbers):**\n"
            f"- **Built / Improved** {raw_b.lower()}, reducing **[time/errors/cost]** by **[X%]**.\n"
            f"- **Delivered** {raw_b.lower()} using **[Tool/Tech]**, impacting **[N users/team]**.\n\n"
            "*Tip:* Follow **Action Verb + What You Did + Tool + Measurable Result**."
        )

    return None


GENERAL_KNOWLEDGE_BASE = [
    (
        "api",
        ["what is api", "api kya", "explain api", "rest api", "restful"],
        "**API (Application Programming Interface)** lets two software systems talk to each other using defined requests and responses.\n\n"
        "- **Example**: When a frontend asks Flask for `/api/analyze`, the backend processes the PDF and replies with JSON.\n"
        "- **REST methods**: `GET` (fetch), `POST` (create/submit), `PUT`/`PATCH` (update), `DELETE` (remove).\n"
        "- Reply **`example`** if you want a quick Python + JavaScript snippet.",
        "```python\nimport requests\n\nresp = requests.post(\n    'http://127.0.0.1:5000/api/chat',\n    json={'message': 'What is ATS?'}\n)\nprint(resp.json()['reply'])\n```",
    ),
    (
        "http_codes",
        ["http status", "status code", "404", "500 error", "401 vs 403", "error code"],
        "**Common HTTP Status Codes:**\n\n"
        "- `200 OK` — Request succeeded.\n"
        "- `201 Created` — New resource created.\n"
        "- `400 Bad Request` — Invalid input/payload.\n"
        "- `401 Unauthorized` — Login/auth token missing or invalid.\n"
        "- `403 Forbidden` — Authenticated, but no permission.\n"
        "- `404 Not Found` — Endpoint or resource does not exist.\n"
        "- `413 Payload Too Large` — Uploaded file exceeds limit.\n"
        "- `500 Internal Server Error` — Unexpected server-side crash/exception.",
        "In Flask, returning an error cleanly looks like:\n```python\nreturn jsonify({'error': 'Invalid input'}), 400\n```",
    ),
    (
        "ats",
        ["what is ats", "ats kya", "how does ats work"],
        "**ATS (Applicant Tracking System)** is software companies use to collect, parse, search, and rank job applications.\n\n"
        "**How to stay ATS-friendly:**\n"
        "- Use standard section headings (`Experience`, `Education`, `Skills`, `Projects`).\n"
        "- Avoid heavy tables, images, or text inside graphics.\n"
        "- Match relevant keywords from the job description naturally.\n"
        "- Upload a clean, text-selectable PDF (not a scanned image).",
        "Quick ATS checklist:\n1. Simple 1-column layout\n2. Clear email + phone at top\n3. Standard headings\n4. Action verbs + quantified results\n5. Export as selectable-text PDF",
    ),
    (
        "star",
        ["star method", "star technique"],
        "The **STAR method** structures interview answers and resume bullets clearly:\n\n"
        "- **S — Situation**: Brief context.\n"
        "- **T — Task**: Your specific responsibility.\n"
        "- **A — Action**: What *you* actually did.\n"
        "- **R — Result**: Measurable outcome (e.g., saved 5 hrs/week, boosted conversion by 18%).",
        "**Example STAR answer:**\n- **S:** Our checkout page took 4.8s to load.\n- **T:** I needed to cut latency before a sale launch.\n- **A:** I profiled SQL queries, added indexes, and cached static responses.\n- **R:** Load time dropped to 1.6s (-66%) and checkout completions rose 12%.",
    ),
    (
        "py_vs_js",
        ["python vs javascript", "javascript vs python", "python or javascript"],
        "**Python vs JavaScript** — quick comparison:\n\n"
        "- **Python**: Great for backend APIs (Flask/FastAPI/Django), automation, data science, and AI/ML. Clean, readable syntax.\n"
        "- **JavaScript**: Essential for web browsers/frontends (React, Vue, vanilla JS) and widely used for backends with Node.js.\n"
        "- Many full-stack apps combine both — just like this app uses Flask (Python) + JavaScript.",
        "Rule of thumb:\n- Want **frontend / web UI**? Start with **JavaScript**.\n- Want **data / AI / automation / scripting**? Start with **Python**.",
    ),
    (
        "sql",
        ["what is sql", "sql kya", "difference between sql and nosql", "sql vs nosql"],
        "**SQL (Relational Databases)** stores structured data in tables with rows, columns, and relationships (PostgreSQL, MySQL, SQLite).\n\n"
        "**NoSQL** stores flexible documents, key-value pairs, or graphs (MongoDB, Redis).\n"
        "- Choose **SQL** for strong consistency, joins, and transactions.\n"
        "- Choose **NoSQL** for rapidly changing schemas, caching, or horizontal document workloads.",
        "```sql\n-- SQL example: top 5 candidates by score\nSELECT name, score\nFROM candidates\nWHERE score >= 70\nORDER BY score DESC\nLIMIT 5;\n```",
    ),
    (
        "git",
        ["what is git", "git vs github", "github kya", "git commands"],
        "- **Git** is a local version-control tool that tracks code changes via commits and branches.\n"
        "- **GitHub** is a cloud platform that hosts Git repositories and adds pull requests, issues, code review, and CI/CD.\n\n"
        "Common commands: `git status`, `git add .`, `git commit -m \"msg\"`, `git push`, `git pull`.",
        "```bash\ngit checkout -b feature/chat-ui\ngit add .\ngit commit -m \"Improve chat endpoint\"\ngit push -u origin feature/chat-ui\n```",
    ),
    (
        "web_basics",
        ["what is html", "what is css", "difference between html and css", "html css js"],
        "Web fundamentals work together in three layers:\n\n"
        "- **HTML**: Structure and content (headings, forms, buttons, links).\n"
        "- **CSS**: Layout, colors, spacing, typography, and responsive design.\n"
        "- **JavaScript**: Interactivity, API calls, validation, and dynamic UI updates.",
        "```html\n<button id=\"hello\">Click me</button>\n<script>\n  document.getElementById('hello').onclick = () => alert('Hi!');\n</script>\n```",
    ),
    (
        "docker",
        ["what is docker", "docker kya", "explain docker", "container vs vm"],
        "**Docker** packages an app with its code, runtime, and dependencies into a lightweight **container** so it runs the same everywhere.\n\n"
        "- **Container vs VM:** Containers share the host OS kernel (fast startup, smaller footprint), while VMs emulate a full OS.\n"
        "- Common commands: `docker build -t myapp .`, `docker run -p 5000:5000 myapp`, `docker ps`.",
        "```dockerfile\nFROM python:3.12-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\nCOPY . .\nCMD [\"python\", \"app.py\"]\n```",
    ),
    (
        "oop",
        ["what is oop", "oops concept", "object oriented", "encapsulation", "polymorphism"],
        "**4 Pillars of OOP (Object-Oriented Programming):**\n\n"
        "1. **Encapsulation** — Bundle data and methods inside a class and protect internal state.\n"
        "2. **Abstraction** — Expose simple interfaces while hiding complex details.\n"
        "3. **Inheritance** — Reuse/extend behavior from a parent class.\n"
        "4. **Polymorphism** — Same method name behaves differently across subclasses.",
        "```python\nclass Animal:\n    def speak(self): return '...'\n\nclass Dog(Animal):\n    def speak(self): return 'Woof!'\n```",
    ),
    (
        "ai_llm",
        ["what is llm", "what is machine learning", "ai vs ml", "how do llms work"],
        "**AI vs ML vs LLM:**\n\n"
        "- **AI (Artificial Intelligence):** Broad field of making software perform smart tasks.\n"
        "- **ML (Machine Learning):** Systems that learn patterns from data instead of hardcoded rules.\n"
        "- **LLM (Large Language Model):** Deep-learning model trained on massive text to predict and generate coherent language (like Gemini, GPT, Llama).",
        "In this app, **resume scoring** uses classic NLP (TF-IDF + cosine similarity), while **live AI chat** connects to an LLM when configured in `.env`.",
    ),
    (
        "about_me",
        ["tell me about yourself", "introduce yourself", "self introduction"],
        "**Present → Past → Future** formula for *\"Tell me about yourself\"* (60–90 seconds):\n\n"
        "1. **Present:** Your current role/degree + strongest focus area.\n"
        "2. **Past:** 1–2 relevant projects or achievements with measurable outcomes.\n"
        "3. **Future:** Why you're excited about *this specific role* and what you want to contribute.",
        "Keep it crisp (~150 words) — avoid reciting your entire resume chronologically.",
    ),
    (
        "cover_letter",
        ["cover letter", "write a cover letter"],
        "Here is a clean **cover letter structure** you can customize:\n\n"
        "1. **Opening**: Name the role, company, and one specific reason you're interested.\n"
        "2. **Proof of Fit (1–2 short paragraphs)**: Highlight 2 achievements with numbers that match the job's top requirements.\n"
        "3. **Closing**: Reiterate enthusiasm and include a polite call to action.\n\n"
        "Share the **job title** and **2–3 key achievements**, and I can help structure a draft.",
        "Subject/Header tip: Keep the whole cover letter under **250–300 words** (half a page).",
    ),
    (
        "email_template",
        ["cold email", "email template", "follow up email", "job application email"],
        "**Short Follow-Up / Outreach Email Template:**\n\n"
        "> Subject: Application for [Role Title] – [Your Name]\n>\n"
        "> Hi [Hiring Manager Name],\n>\n"
        "> I recently applied for the **[Role Title]** position at **[Company]** and wanted to briefly express my interest. "
        "My experience in **[Skill 1 / Skill 2]** — including **[1 measurable result]** — aligns well with what your team is building.\n>\n"
        "> I'd love the opportunity to discuss how I can contribute. Thanks for your time!\n>\n"
        "> Best,\n> [Your Name] | [Phone] | [LinkedIn/Portfolio]",
        "Tip: Send follow-ups **4–7 business days** after applying, and keep the subject line specific.",
    ),
    (
        "interview",
        ["interview tip", "interview prep", "prepare for interview", "interview ki taiyari"],
        "**Practical Interview Preparation Checklist:**\n\n"
        "- Prepare **3–5 STAR stories** (problem solved, leadership/teamwork, mistake learned, biggest impact).\n"
        "- Re-read the job description and map each requirement to real examples.\n"
        "- Research the company's product, customers, and recent updates.\n"
        "- Prepare **3 smart questions** for the interviewer (team goals, success metrics in 90 days, workflow).\n"
        "- Practice explaining your projects clearly in under 2 minutes.",
        "Great closing question to ask interviewers: *\"What does success look like in the first 90 days for this role?\"*",
    ),
    (
        "salary",
        ["salary negotiation", "negotiate salary"],
        "**Tips for Salary Negotiation:**\n\n"
        "- Research market ranges first for your role, level, and location.\n"
        "- Anchor with a **range** based on data, not personal expenses.\n"
        "- Consider total compensation: base, bonus, equity, remote flexibility, learning budget.\n"
        "- Keep the tone collaborative: *\"Based on my experience and market benchmarks, I was hoping for something closer to X–Y.\"*",
        "If asked for expectations too early, you can say: *\"I'd love to learn more about the scope first, and I'm targeting a competitive market range for this level.\"*",
    ),
    (
        "pomodoro",
        ["pomodoro", "study tips", "focus tips", "productivity tips", "padhai kaise"],
        "**Simple Focus & Study System (Pomodoro + Active Recall):**\n\n"
        "- **25 min focus + 5 min break** (after 4 rounds, take a 20 min break).\n"
        "- Keep phone out of reach and work on **one task per block**.\n"
        "- Use **active recall** (quiz yourself / write from memory) instead of passively re-reading notes.\n"
        "- Plan **3 priority tasks** the night before.",
        "Tip: For deep coding or problem solving, try **50/10** blocks instead of 25/5.",
    ),
]


def _match_kb_topic(text_lower: str):
    """Return best matching KB tuple or None."""
    for item in GENERAL_KNOWLEDGE_BASE:
        _topic_id, keywords, _answer, _example = item
        if any(kw in text_lower for kw in keywords):
            return item
    return None


def _handle_follow_up(message_lower: str, history: list[dict], hinglish: bool) -> tuple[str, list[str]] | None:
    """Use recent conversation history so replies like 'example' or 'more' feel coherent."""
    follow_triggers = {
        "example", "show example", "give example", "code example", "more",
        "tell me more", "explain more", "aur batao", "example do", "yes", "haan", "ha",
    }
    cleaned = re.sub(r"[!?.,]+$", "", message_lower).strip()
    if cleaned not in follow_triggers or not history:
        return None

    # Find last user query in history to know what topic we were discussing
    last_user = ""
    for turn in reversed(history):
        if turn["role"] == "user":
            last_user = turn["content"].lower()
            break

    matched = _match_kb_topic(last_user)
    if matched:
        _tid, _kws, _ans, example = matched
        prefix = "Ye raha ek practical example:\n\n" if hinglish else "Here's a quick example / next tip:\n\n"
        return prefix + example, ["What can you do?", "Give me interview tips"]

    return None


def is_hinglish(text: str) -> bool:
    markers = {"kya", "kaise", "hai", "hain", "mera", "meri", "mere", "karo", "batao", "bata", "samjhao", "nahi", "acha", "theek", "mujhe", "hum", "aap", "chahiye", "kaun", "kab", "kahan", "kyun", "mein"}
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & markers) >= 1


def extract_resume_section(resume_text: str, section_patterns: list[str], max_chars: int = 550) -> str | None:
    """Try to pull a named section cleanly from raw PDF text."""
    heading_stop = r"(?:education|experience|work history|employment|skills|technical skills|projects|certifications|awards|summary|objective|achievements|references|publications|languages)"
    for heading in section_patterns:
        regex = rf"(?:^|\n)\s*{heading}\s*[:\-]?\s*\n?(.*?)(?=\n\s*{heading_stop}\s*[:\-]?\s*(?:\n|$)|\Z)"
        match = re.search(regex, resume_text, re.IGNORECASE | re.DOTALL)
        if match:
            snippet = match.group(1).strip()
            snippet = re.sub(r"\n{3,}", "\n\n", snippet)
            if len(snippet) > 15:
                return snippet[:max_chars] + ("..." if len(snippet) > max_chars else "")
    return None


def local_general_assistant(
    message: str,
    history: list[dict],
    resume_text: str,
    job_description: str,
    include_resume_context: bool,
) -> tuple[str, list[str], str]:
    """
    Intent-aware offline general-purpose assistant.
    Returns (reply_markdown, follow_up_suggestions, intent).
    """
    msg = message.strip()
    low = msg.lower()
    hinglish = is_hinglish(low)

    # 1. Greetings
    if re.fullmatch(r"(hi|hello|hey|hii+|helo|namaste|salaam|good morning|good afternoon|good evening|yo|sup)[!.,\s]*", low):
        if hinglish or "namaste" in low:
            return (
                "Namaste! Main **CV-PRO Assistant** hoon. Aap mujhse general sawal bhi pooch sakte hain "
                "(coding, writing, math, unit conversion, interview prep, study tips) — aur resume upload hone par uske baare mein bhi help kar sakta hoon.\n\n"
                "Bataiye, aaj main kis cheez mein help karoon?",
                ["Convert 10 km to miles", "REST API kya hota hai?", "25% discount on 2000"],
                "greeting",
            )
        return (
            "Hi! I'm **CV-PRO Assistant**. You can ask me general questions (tech concepts, math, unit conversions, "
            "text utilities, interview prep) — and if you've uploaded a resume, I can analyze it too.\n\n"
            "What would you like help with today?",
            ["What is Docker?", "Convert 50 kg to lbs", "Calculate 18% of 2500"],
            "greeting",
        )

    # 2. Thanks / Bye
    if re.search(r"\b(thanks|thank you|thx|shukriya|dhanyawad|awesome|great help)\b", low) and len(low.split()) <= 6:
        reply = "You're welcome! Batayein agar aur kuch chahiye ho." if hinglish else "You're welcome! Let me know if you need help with anything else."
        return reply, ["Give me interview tips", "What can you do?"], "conversation"

    if re.fullmatch(r"(bye|goodbye|see ya|exit|tata|alvida)[!.,\s]*", low):
        return "Goodbye! Best of luck with your work and applications. Come back anytime you need help.", [], "conversation"

    # 3. Context-aware follow-ups (e.g. "example", "more", "yes")
    follow_up = _handle_follow_up(low, history, hinglish)
    if follow_up:
        return follow_up[0], follow_up[1], "follow_up"

    # 4. Identity / Capabilities
    if any(p in low for p in ["who are you", "what can you do", "your capabilities", "kaun ho", "kya kar sakte", "help me"]):
        return (
            "I'm **CV-PRO Assistant**. Right now I'm running in **Smart Local Mode** (no live LLM API key is configured on the server).\n\n"
            "**What works right now offline:**\n"
            "- **Math & Discounts:** `Calculate 18% of 4500`, `25% discount on 2000`, `square root of 144`, `(45 + 15) * 8`\n"
            "- **Unit Conversions:** `10 km to miles`, `70 kg to lbs`, `100 F to C`, `2 GB to MB`\n"
            "- **Text Utilities:** `count words: ...`, `summarize: ...`, `uppercase: ...`, `improve bullet: ...`\n"
            "- **Tech & Career Guides:** APIs, HTTP codes, SQL vs NoSQL, Git, Docker, OOP, AI/LLM, ATS, STAR method, interview prep, cover letter & email templates\n"
            "- **Resume Q&A** *(when a PDF is uploaded)*: Contact info, skills, experience, education, projects, ATS score & missing keywords\n\n"
            "**Live AI Mode:** Add `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or `OPENAI_API_KEY` to `.env` for full open-ended LLM answers.",
            ["Convert 100 C to F", "Explain HTTP status codes", "What is Docker?"],
            "capabilities",
        )

    # 5. Date & Time
    if any(p in low for p in ["what time", "current time", "today's date", "todays date", "what date", "what day is", "aaj ki date", "aaj kya date", "time kya"]):
        now = datetime.now()
        return f"According to the server clock, it is **{now.strftime('%A, %d %B %Y — %I:%M %p')}**.", ["What can you do?", "Give me interview tips"], "datetime"

    # 6. Unit conversions
    conv_answer = try_convert_units(msg)
    if conv_answer:
        return conv_answer, ["Convert 10 km to miles", "Convert 37 C to F"], "unit_conversion"

    # 7. Math / Percentage / Discount
    math_answer = try_solve_math(msg)
    if math_answer:
        return math_answer, ["25% discount on 2000", "square root of 625"], "math"

    # 8. Text utilities (word count, summarize, case convert, improve bullet)
    util_answer = try_text_utility(msg, include_resume_context, resume_text)
    if util_answer:
        return util_answer, ["What can you do?", "improve bullet: worked on website"], "text_utility"

    # 9. Resume-specific queries (ONLY when resume context is enabled & available)
    resume_intent = any(k in low for k in [
        "my resume", "my cv", "ats score", "resume score", "resume issue", "my skills",
        "my experience", "my education", "my project", "my email", "my phone", "contact detail",
        "missing keyword", "matching skill", "improve my resume", "fix my resume", "extract my",
    ])

    if resume_intent:
        if not include_resume_context:
            return (
                "Resume context is currently **turned off** for this chat. Toggle **Resume Context** ON above the input box "
                "so I can inspect your uploaded resume and answer this accurately.",
                [],
                "resume_qa",
            )
        if not resume_text:
            return (
                "I don't see an uploaded resume yet. Open **Analyzer**, upload your PDF resume, and run an analysis — "
                "then ask me again. (Meanwhile, you can still ask me general questions!)",
                ["What is ATS?", "Give me interview tips"],
                "resume_qa",
            )

        if any(k in low for k in ["contact", "email", "phone", "number", "linkedin", "github"]):
            emails = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", resume_text)
            phones = re.findall(r"(?:(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}|\b\d{10}\b)", resume_text)
            links = re.findall(r"(?:https?://)?(?:www\.)?(?:linkedin\.com/in/|github\.com/)[\w\.-]+", resume_text, re.IGNORECASE)
            lines = [
                "Here are the contact details found in your uploaded resume:",
                f"- **Email:** {emails[0] if emails else 'Not detected'}",
                f"- **Phone:** {phones[0] if phones else 'Not detected'}",
            ]
            if links:
                unique_links = list(dict.fromkeys(links))[:4]
                lines.append("- **Links:** " + ", ".join(unique_links))
            else:
                lines.append("- **Links:** No LinkedIn or GitHub URL detected")
            return "\n".join(lines), ["Extract my top skills", "Check my resume issues"], "resume_qa"

        if any(k in low for k in ["skill", "tech", "tool", "stack", "language"]):
            section = extract_resume_section(resume_text, [r"technical skills", r"core competencies", r"skills", r"technologies"])
            if section:
                return (
                    f"Here is what I found in your **Skills** section:\n\n{section}\n\n"
                    "*Tip:* Group skills clearly (Languages, Frameworks, Tools) and mirror exact terms from the job description.",
                    ["What are the main issues with my resume?", "Extract my projects"],
                    "resume_qa",
                )
            detected = sorted(extract_special_terms(resume_text) | (set(clean_text(resume_text).split()) & {
                "python", "javascript", "typescript", "react", "node", "flask", "django", "java",
                "sql", "mysql", "postgresql", "mongodb", "aws", "azure", "docker", "kubernetes",
                "git", "html", "css", "excel", "tableau", "pandas", "numpy", "agile", "scrum",
            }))
            if detected:
                return (
                    f"I couldn't isolate a dedicated Skills heading, but I detected these skills in your text:\n\n"
                    f"{', '.join(s.upper() if len(s) <= 3 else s.title() for s in detected[:25])}",
                    ["Check my resume issues", "Extract my education"],
                    "resume_qa",
                )
            return (
                "I couldn't locate a dedicated Skills section in your resume text. Adding a clearly labeled **Skills** section helps both recruiters and ATS tools.",
                ["Check my resume issues"],
                "resume_qa",
            )

        if any(k in low for k in ["education", "college", "university", "degree", "gpa", "cgpa", "academic"]):
            section = extract_resume_section(resume_text, [r"education", r"academic background", r"qualifications"])
            if section:
                return f"Here is your **Education** section:\n\n{section}", ["Extract my experience", "Check my resume issues"], "resume_qa"
            return (
                "I couldn't isolate a clearly labeled **Education** section. Make sure your degree, institution, and graduation year sit under an `Education` heading.",
                ["Check my resume issues"],
                "resume_qa",
            )

        if any(k in low for k in ["project", "portfolio"]):
            section = extract_resume_section(resume_text, [r"key projects", r"academic projects", r"personal projects", r"projects"])
            if section:
                return (
                    f"Here is your **Projects** section:\n\n{section}\n\n"
                    "*Tip:* For each project, mention the problem, tech stack, and measurable result.",
                    ["Extract my top skills", "Check my resume issues"],
                    "resume_qa",
                )
            return (
                "I couldn't find a dedicated **Projects** section. Adding 2–3 focused projects with outcomes is a great way to strengthen your resume.",
                ["Check my resume issues"],
                "resume_qa",
            )

        if any(k in low for k in ["experience", "work", "job", "employer", "internship"]):
            section = extract_resume_section(resume_text, [r"professional experience", r"work experience", r"experience", r"employment history", r"internships"])
            if section:
                return (
                    f"Here is a snippet of your **Experience** section:\n\n{section}\n\n"
                    "*Tip:* Use **action verb + task + measurable result** for every bullet point.",
                    ["Check my resume issues", "Give me interview tips"],
                    "resume_qa",
                )
            return (
                "I couldn't isolate a clear **Experience** heading. Label your work history as `Work Experience` or `Professional Experience` for reliable parsing.",
                ["Check my resume issues"],
                "resume_qa",
            )

        if any(k in low for k in ["missing", "keyword", "match", "tailor"]):
            if job_description:
                score = calculate_similarity(resume_text, job_description)
                missing = find_missing_keywords(resume_text, job_description, limit=15)
                matched = compare_skills(resume_text, job_description, limit=15)
                parts = [f"Your resume match score against the active job description is **{score}%**."]
                if matched:
                    parts.append(f"**Matched terms ({len(matched)}):** " + ", ".join(matched))
                if missing:
                    parts.append(f"**Missing JD terms to consider adding naturally ({len(missing)}):** " + ", ".join(missing))
                return "\n\n".join(parts), ["Check my resume issues", "Give me interview tips"], "resume_qa"
            return (
                "No job description is currently attached. Paste a target JD in **Analyzer** and analyze again so I can show matched and missing keywords.",
                ["Check my resume issues"],
                "resume_qa",
            )

        # Default resume audit / issues / score / improve
        score, issues, stats = calculate_direct_ats_score_internal(resume_text)
        bullets = "\n".join(f"- {issue}" for issue in issues) if issues else "- No major structural issues detected! Your format looks solid."
        return (
            f"Your estimated **Direct ATS Score** is **{score}/100** ({stats['word_count']} words, {stats['action_verbs_count']} action verbs, {stats['metrics_count']} quantified metrics).\n\n"
            f"**Top things to review:**\n{bullets}",
            ["Extract my top skills", "Extract my contact details", "Give me interview tips"],
            "resume_qa",
        )

    # 10. Built-in general knowledge base (tech, web, career, templates, study)
    kb_match = _match_kb_topic(low)
    if kb_match:
        _topic_id, _keywords, answer, _example = kb_match
        return answer, ["Show example", "What is Docker?", "Give me interview tips"], "knowledge_base"

    # 11. Very short or ambiguous query -> ask clarification instead of guessing
    words = [w for w in re.findall(r"[a-zA-Z0-9]+", msg)]
    if len(words) <= 2 and "?" not in msg:
        if hinglish:
            return (
                f"Aap **\"{msg}\"** ke baare mein exact kya janna chahte hain? "
                "Thoda aur context batayein (jaise definition, example, ya apne resume/project ke liye help) taaki main sahi jawab de sakoon.",
                ["What can you do?", "Check my resume issues"],
                "clarification",
            )
        return (
            f"Could you share a bit more detail about **\"{msg}\"**? "
            "For example, are you looking for an explanation, a step-by-step guide, a calculation, or help with your resume?",
            ["What can you do?", "What is an API?"],
            "clarification",
        )

    # 12. Honest fallback — never fabricate answers!
    resume_note = (
        "\n\n*(If this question is about your uploaded resume, try asking specifically about your skills, experience, education, contact info, or ATS issues.)*"
        if include_resume_context and resume_text
        else ""
    )
    if hinglish:
        return (
            "Abhi main **Smart Local Mode** mein chal raha hoon (backend par koi live AI API key set nahi hai), "
            "isliye is sawal ka accurate jawab mere paas offline nahi hai — aur main galat ya man-ghadant jawab nahi dunga.\n\n"
            "**Full general-purpose AI unlock karne ke liye:**\n"
            "Server ki `.env` file mein `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, ya `OPENAI_API_KEY` add karke app restart karein."
            + resume_note,
            ["What can you do?", "Convert 10 km to miles", "Explain HTTP status codes"],
            "unknown_offline",
        )
    return (
        "I'm currently running in **Smart Local Mode** (no live LLM API key is configured on the backend), "
        "so I don't have reliable knowledge to answer that specific question offline — and I won't make up an answer.\n\n"
        "**To enable full general-purpose AI answers:**\n"
        "Set `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or `OPENAI_API_KEY` in `.env` and restart the server. "
        "Keys stay safely on the server and are never exposed to the browser."
        + resume_note,
        ["What can you do?", "What is Docker?", "25% discount on 2000"],
        "unknown_offline",
    )


@app.route("/api/chat", methods=["POST"])
def chat():
    """General-purpose AI assistant endpoint with optional resume/JD context."""
    raw_data = request.get_json(silent=True)
    if not isinstance(raw_data, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400

    message = str(raw_data.get("message") or "").strip()
    resume_text = str(raw_data.get("resume_text") or "").strip()
    job_description = str(raw_data.get("job_description") or "").strip()
    include_resume_context = bool(raw_data.get("include_resume_context", True))
    history = sanitize_history(raw_data.get("history"))

    if not message:
        return jsonify({"error": "Please enter a message."}), 400
    if len(message) > MAX_CHAT_MESSAGE_CHARS:
        return jsonify({"error": f"Message is too long (max {MAX_CHAT_MESSAGE_CHARS} characters)."}), 400

    used_resume_context = bool(include_resume_context and resume_text)
    cfg = get_ai_config()

    if cfg["ai_configured"]:
        system_prompt = build_system_prompt(resume_text, job_description, include_resume_context)
        if cfg["provider"] == "gemini":
            reply, info = call_gemini_rest(cfg, system_prompt, history, message)
        else:
            reply, info = call_openai_compatible(cfg, system_prompt, history, message)

        if reply:
            return jsonify({
                "reply": reply,
                "mode": "live",
                "intent": "live_ai",
                "provider": cfg["provider"],
                "provider_label": cfg["provider_label"],
                "model": info,
                "used_resume_context": used_resume_context,
                "suggestions": [],
            })

        # Transparent fallback if live API call fails
        fallback_reply, suggestions, intent = local_general_assistant(
            message, history, resume_text, job_description, include_resume_context
        )
        notice = f"> *Note: Live AI call failed ({info}). Falling back to Smart Local Mode.*\n\n"
        return jsonify({
            "reply": notice + fallback_reply,
            "mode": "local_fallback",
            "intent": intent,
            "provider": "local",
            "provider_label": "Smart Local Mode",
            "model": None,
            "used_resume_context": used_resume_context,
            "suggestions": suggestions,
        })

    reply, suggestions, intent = local_general_assistant(
        message, history, resume_text, job_description, include_resume_context
    )
    return jsonify({
        "reply": reply,
        "mode": "local",
        "intent": intent,
        "provider": "local",
        "provider_label": "Smart Local Mode",
        "model": None,
        "used_resume_context": used_resume_context,
        "suggestions": suggestions,
    })


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=debug_mode, host="127.0.0.1", port=port)
