# CV-PRO | AI Resume Analyzer

An intelligent resume analysis and job-matching application built with Python and Flask. CV-PRO helps job seekers evaluate their resumes, identify missing skills, and improve their chances of passing Applicant Tracking Systems (ATS).

## Features

- **ATS Resume Analysis:** Evaluates resume structure, sections, contact information, action verbs, and measurable achievements.
- **Job Description Matching:** Compares resumes with job descriptions using TF-IDF and Cosine Similarity.
- **Keyword Analysis:** Identifies matching skills and missing keywords.
- **Resume Ranking:** Analyzes and ranks multiple resumes based on job-description relevance.
- **AI-Powered Chat Assistant:** Provides assistance with resume-related questions, career guidance, and general queries.
- **PDF Processing:** Extracts text from uploaded PDF resumes.
- **Smart Local Mode:** Provides built-in assistance even without a configured external AI provider.

## Tech Stack

| Technology            | Purpose                      |
| --------------------- | ---------------------------- |
| Python                | Core programming language    |
| Flask                 | Backend framework            |
| HTML, CSS, JavaScript | Frontend                     |
| Scikit-learn          | TF-IDF and Cosine Similarity |
| NLTK                  | Natural Language Processing  |
| PyPDF2                | PDF text extraction          |
| Requests              | External AI API integration  |

## Project Structure

```text
CV-PRO-Resume-Analyzer/
│
├── static/
├── templates/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation & Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd CV-PRO-Resume-Analyzer
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables (Optional)

Copy `.env.example` to `.env` and add your API key for your preferred AI provider.

Never upload your actual `.env` file or API keys to GitHub.

### 6. Run the application

```bash
python app.py
```

Open your browser and visit:

`http://127.0.0.1:5000`

## How It Works

1. Upload a PDF resume.
2. The application extracts text from the resume.
3. The ATS analysis evaluates resume structure and content.
4. Optionally provide a job description for matching.
5. The application identifies matching skills and missing keywords.
6. Review the analysis and improvement suggestions.

## AI Integration

The application supports optional integration with:

- Google Gemini
- OpenAI-compatible APIs
- Groq
- OpenRouter

Without an API key, the application can still operate in Smart Local Mode.

## Future Improvements

- Resume improvement recommendations.
- Advanced semantic matching.
- Resume template suggestions.
- Enhanced analytics and reporting.

## Author

**Yuvraj Pandey**

B.Tech – Computer Science and Engineering

GitHub: [Add your GitHub profile link](https://github.com/yuvipandey05)

---

*Built to make resume evaluation and job matching smarter and easier.*

## 📸 Project Screenshots

### Homepage
![CV-PRO Homepage](screenshots/homepage.png)

