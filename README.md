# CV Enhancement 

An AI-powered Applicant Tracking System (ATS) resume analyzer and skill-gap
detection pipeline. Upload a resume and a job description and get back an
ATS match score, a detailed skill-gap report, a personalized course-backed
career roadmap, and a list of alternative jobs you're a good fit for — pulled
both from a static catalogue and live from LinkedIn/Wuzzuf.

This is a Flask front-end. An earlier version of this project shipped as a
Tkinter desktop app (`gui_ats_analyzer.py`); that file has been removed and
replaced by `app.py`, which reimplements the same pipeline as a web app.
All core pipeline modules are reused as-is.

## How it works

1. **Local NLP ATS scoring** — `ats_analyzer_chunksv2.py` chunks the resume
   and job description, embeds them with `sentence-transformers`, and scores
   semantic alignment plus keyword overlap.
2. **LLM skill-gap refinement** — `Skill_Gap.py` orchestrates an async
   pipeline (`job_parser.py` → `resume_analyzer.py` → `course_recommender.py`)
   that uses a Fine-Tuned LLM to extract required/bonus skills from the JD,
   classify each as matched/partial/missing against the resume, and patch the
   local ATS score with LLM-verified keyword lists.
3. **Career roadmap** — `career_roadmap.py` turns the skill gaps into a
   phase-ordered learning plan with course recommendations and an ATS-score
   simulation showing projected improvement.
4. **Alternative jobs** — `alt_job_matcher.py` scores adjacent roles
   deterministically (no LLM) against a static job catalogue, while
   `web_scrabing.py` does the same against postings scraped live from
   LinkedIn and Wuzzuf.
5. **PDF export** — `generate_roadmap_pdf.py` renders the roadmap to a
   downloadable PDF via ReportLab.

### LLM Model Usage

* A **fine-tuned LLaMA 3.1 8B** model is used for **skill-gap analysis**, where it extracts, classifies, and refines required vs. missing skills from the job description and resume.

* A **LLaMA 3.3 70B** model is used for:

  * **Estimating the time required** to complete the generated career roadmap.
  * Enhancing the **`url_extractor.py`** module to clean and structure extracted job descriptions.
  * Improving ranking quality in **`course_reranker.py`**, where it reranks recommended courses based on relevance and usefulness.


## Project structure

| File | Responsibility |
|---|---|
| `app.py` | Flask app and routes — the entry point |
| `config.py` | Shared constants: LLM model, similarity thresholds, etc. |
| `schemas.py` | Pydantic models shared across the pipeline |
| `llm_client.py` | Async Groq/OpenAI-compatible client singleton + system prompts |
| `embeddings.py` | `sentence-transformers` singleton, `embed()`, `cosine_sim()` |
| `skill_normalizer.py` | Alias map, keyword synonyms, skill canonicalization |
| `job_parser.py` | LLM extraction of required/bonus skills from a JD |
| `resume_analyzer.py` | Classifies each JD skill as matched / partial / gap |
| `course_recommender.py` | Stage-1 course search (DDGS) per missing skill |
| `course_reranker.py` | Stage-2 LLM reranking of candidate courses |
| `report_builder.py` | Formats the combined ATS + skill-gap text report |
| `Skill_Gap.py` | Orchestrates the async pipeline; public `run_full()` / `run_gap()` API |
| `ats_analyzer_chunksv2.py` | Local NLP ATS scoring (embeddings + keyword matching) |
| `career_roadmap.py` | Builds the phase-ordered learning roadmap |
| `generate_roadmap_pdf.py` | Roadmap → PDF export (ReportLab) |
| `alt_job_matcher.py` | Static-catalogue alternative-job scoring |
| `web_scrabing.py` | Live alternative-job scoring from LinkedIn + Wuzzuf |
| `url_extractor.py` | Fetches and cleans job-description text from a posting URL |

## Pages / flow

1. **Home** — paste resume text or upload a resume (PDF/DOCX); paste a
   job description, upload a JD file, or fetch one from a URL (AJAX); set
   weekly study hours.
   ![](assets/Home.png)
2. **POST** — runs the full pipeline (ATS → skill gap → roadmap →
   alternative jobs, both static and live) and redirects to a results page.
3. **Results** — tabbed results:
   - **Analysis Output** — ATS score breakdown and the full skill-gap report
   - **Career Roadmap** — phase-by-phase plan with course links, time
     estimates, and an ATS-score simulation; **Export PDF** button
   - **Alternative Jobs** — adjacent roles from the static catalogue, ranked
     by fit, with job-search links
   - **Live Web Scraping** — adjacent roles scraped live from LinkedIn and
     Wuzzuf for a title deduced from the resume
     ![](assets/Result.png)
4. **POST** and
   **`/deep-analysis-live/<idx>`** — re-run the full pipeline using an
   alternative job's JD as the new target, producing a fresh result page.
5. **GET** — downloads the career roadmap as a PDF.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

`requirements.txt` should cover (at minimum):

```
flask
werkzeug
pdfplumber
python-docx
beautifulsoup4
requests
openai
pydantic
pandas
numpy
torch
sentence-transformers
scipy
spacy
nltk
keybert
ddgs
reportlab
```

## Running it

```bash
python app.py
```

Then open **http://127.0.0.1:5001**

Notes:
- The pipeline loads `sentence-transformers`/`torch` once at process startup,
  so the first request after launch will be slower while models load.
- Each full analysis calls the LLM multiple times (JD parsing, skill-gap
  refinement, course reranking per missing skill), so a single run can take
  on the order of a minute or more depending on the number of skill gaps.
- Live web scraping (Tab 4) depends on LinkedIn/Wuzzuf's current page markup;
  if either site changes its HTML structure, `web_scrabing.py`'s selectors
  may need updating.

## Architecture notes

- Results are kept in an in-memory dict (`RESULTS`) keyed by a UUID — fine
  for a single-process demo, but swap for a database/Redis/session storage
  for multi-user or production deployments.
- The Flask dev server processes one analysis at a time (synchronous); for
  concurrent users, run behind gunicorn with a task queue (e.g. Celery) so a
  single long analysis doesn't block other requests.
- `Skill_Gap.run_full()` stashes structured per-skill results on module-level
  attributes (`Skill_Gap._last_skill_results`, `_last_recommendations`) so
  `app.py` can build the Career Roadmap tab without re-parsing the text
  report; if that's empty for any reason, `app.py` falls back to parsing the
  formatted report text directly.

## Important Setup Notes

Before running the project from Google Drive:

- You must download the required models from the following folder and place them correctly inside your project directory before running the app:  
  https://drive.google.com/drive/folders/15TIK69EJGPDtCLRbCFGsm7JzJUTfNnu1?usp=drive_link

- This project requires a **Groq API key** for LLM functionality.  
  Add your API key inside the `config.py` file (or wherever your API configuration is defined) before running the application.

Without completing these steps, the application may fail to start or the LLM-based features will not work properly.
