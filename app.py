"""
app.py — Flask Web UI for the ATS Resume Analyzer
Run with:
    python app.py
open http://127.0.0.1:5001
"""
import io
import os
import sys
import uuid
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, send_file, jsonify, abort
)
from werkzeug.utils import secure_filename

import pdfplumber
from docx import Document

from ats_analyzer_chunksv2 import ATSAnalyzer
import Skill_Gap
from career_roadmap import RoadmapGenerator
from generate_roadmap_pdf import generate_pdf
from url_extractor import extract_jd_from_url
from alt_job_matcher import find_alternative_jobs
from web_scrabing import find_live_alternative_jobs

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  

ALLOWED_RESUME_EXT = {"pdf", "docx"}
ALLOWED_JD_EXT = {"pdf", "docx"}

analyzer = ATSAnalyzer()

RESULTS: dict[str, dict] = {}


def _allowed_file(filename: str, allowed: set[str]) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def _extract_text_from_pdf(file_storage) -> str:
    text = ""
    with pdfplumber.open(file_storage) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def _extract_text_from_docx(file_storage) -> str:
    doc = Document(file_storage)
    return "\n".join(p.text for p in doc.paragraphs)


def _parse_skill_gap_output(full_report: str) -> tuple[list[dict], list[dict]]:
    skill_results = getattr(Skill_Gap, "_last_skill_results", None)
    recommendations = getattr(Skill_Gap, "_last_recommendations", None)
    if skill_results is not None and recommendations is not None:
        return skill_results, recommendations

    skill_results, recommendations = [], []
    current_skill, current_priority, section = None, "Required", None

    for raw_line in full_report.splitlines():
        line = raw_line.strip()
        if "REQUIRED SKILLS YOU ARE MISSING" in line:
            section, current_priority = "required", "Required"; continue
        if "BONUS SKILLS YOU ARE MISSING" in line:
            section, current_priority = "bonus", "Bonus"; continue
        if "SKILLS TO DEEPEN" in line:
            section, current_priority = "deepen", "Required"; continue
        if "COURSE RECOMMENDATIONS" in line:
            section = "courses"; continue
        if line.startswith("═" * 4):
            section = None; continue

        if section in ("required", "bonus") and line and line[0].isdigit() and ". " in line:
            skill_name = line.split(". ", 1)[1].strip()
            if skill_name:
                current_skill = skill_name
                skill_results.append({"Missing Skill": current_skill,
                                       "Priority": current_priority, "Skill Status": "gap"})
            continue

        if section == "deepen" and (line.startswith("[REQ]") or line.startswith("[BONUS]")):
            priority = "Required" if line.startswith("[REQ]") else "Bonus"
            skill_name = line.split("]", 1)[1].split("←")[0].strip()
            if skill_name:
                current_skill = skill_name
                skill_results.append({"Missing Skill": current_skill,
                                       "Priority": priority, "Skill Status": "partial"})
            continue

        if section == "courses" and line.startswith("Skill:"):
            current_skill = line[len("Skill:"):].strip(); continue

        if section == "courses" and current_skill and line.startswith("•") and "[" in line:
            try:
                platform = line.split("[", 1)[1].split("]")[0].strip()
                name_part = line.split("]", 1)[1].split("(score")[0].strip()
                if name_part:
                    recommendations.append({"Missing Skill": current_skill,
                                             "Recommended Course": name_part,
                                             "Platform": platform, "URL": ""})
            except Exception:
                pass
            continue

        if (section == "courses" and recommendations
                and recommendations[-1]["URL"] == "" and "http" in line):
            url = next((tok for tok in line.split() if tok.startswith("http")), "")
            if url:
                recommendations[-1]["URL"] = url
            continue

    return skill_results, recommendations


def _strip_course_recommendations(full_report: str) -> str:
    lines = full_report.splitlines()
    out_lines = []
    skipping = False

    for line in lines:
        stripped = line.strip()
        if "COURSE RECOMMENDATIONS" in stripped:
            skipping = True
            continue
        if skipping and stripped.startswith("═" * 4):
            skipping = False
            continue
        if skipping:
            continue
        out_lines.append(line)

    return "\n".join(out_lines).rstrip()


def _run_pipeline(resume_text: str, job_description: str, study_hours: float) -> dict:

    ats_results = analyzer.analyze(resume_text, job_description)

    full_report = Skill_Gap.run_full(resume_text, job_description, ats_results)

    skill_results, recommendations = _parse_skill_gap_output(full_report)

    matched_count = 0
    missing_count = 0

    if skill_results:
        matched_count = sum(1 for r in skill_results if r.get("Skill Status") == "direct")

        required_gaps_count = sum(
            1 for r in skill_results if r.get("Priority") == "Required" and r.get("Skill Status") == "gap")
        bonus_gaps_count = sum(
            1 for r in skill_results if r.get("Priority") == "Bonus" and r.get("Skill Status") == "gap")
        missing_count = required_gaps_count + bonus_gaps_count

    if matched_count == 0 or missing_count == 0:
        in_matched_section = False
        in_missing_section = False
        text_matched = 0
        text_missing = 0

        for line in full_report.splitlines():
            cleaned_line = line.strip()
            if "SKILLS FOUND" in cleaned_line:
                in_matched_section = True
                in_missing_section = False
                continue
            elif "REQUIRED SKILLS YOU ARE MISSING" in cleaned_line or "BONUS SKILLS YOU ARE MISSING" in cleaned_line:
                in_matched_section = False
                in_missing_section = True
                continue
            elif "SKILLS TO DEEPEN" in cleaned_line or "COURSE RECOMMENDATIONS" in cleaned_line:
                in_matched_section = False
                in_missing_section = False
                continue

            if in_matched_section and cleaned_line and cleaned_line[0].isdigit():
                text_matched += 1
            if in_missing_section and cleaned_line and cleaned_line[0].isdigit():
                text_missing += 1

        if matched_count == 0: matched_count = text_matched
        if missing_count == 0: missing_count = text_missing

    corrected_score = None
    lines = full_report.splitlines()
    if lines and lines[-1].startswith("ATS_SCORE:"):
        try:
            corrected_score = int(lines[-1].split(":")[1])
        except ValueError:
            pass
        full_report = "\n".join(lines[:-1]).rstrip()

    full_report = _strip_course_recommendations(full_report)

    patched_ats_results = dict(ats_results)

    patched_ats_results["matched_keywords_count"] = matched_count
    patched_ats_results["missing_keywords_count"] = missing_count

    if corrected_score is not None:
        patched_ats_results["ats_score"] = corrected_score
        semantic = patched_ats_results.get("semantic_alignment", 0)
        implied_keyword = (corrected_score - 0.6 * semantic) / 0.4
        patched_ats_results["keyword_fulfillment"] = max(0.0, min(100.0, implied_keyword))

    score = corrected_score if corrected_score is not None else ats_results.get("ats_score", 0)

    if score >= 70:
        patched_ats_results["verdict"] = "Strong Match"
    elif score >= 45:
        patched_ats_results["verdict"] = "Moderate Match"
    else:
        patched_ats_results["verdict"] = "Weak Match"
    patched_ats_results["ats_score"] = score

    roadmap, sim, generator = None, None, None
    if skill_results:
        generator = RoadmapGenerator(skill_results, recommendations, patched_ats_results, study_hours)
        roadmap = generator.build()
        sim = generator.simulate_ats_score()

    alternative_jobs = find_alternative_jobs(
        resume_text=resume_text,
        primary_ats_score=score,
        analyzer=analyzer,
        top_n=9,
    )

    try:
        live_jobs = find_live_alternative_jobs(
            resume_text=resume_text,
            primary_ats_score=score,
            analyzer=analyzer,
            top_n=6,
            pool_limit=12,
        )
    except Exception:
        live_jobs = []

    return {
        "resume_text": resume_text,
        "job_description": job_description,
        "study_hours": study_hours,
        "score": score,
        "ats_results": patched_ats_results,
        "full_report": full_report,
        "skill_results": skill_results,
        "recommendations": recommendations,
        "roadmap": roadmap,
        "sim": sim,
        "generator": generator,
        "alternative_jobs": alternative_jobs,
        "live_jobs": live_jobs,
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/fetch-jd", methods=["POST"])
def fetch_jd():
    url = (request.form.get("jd_url") or "").strip()
    if not url:
        return jsonify({"error": "Please paste a job URL."}), 400
    try:
        text, err = extract_jd_from_url(url)
        if err or not text:
            return jsonify({"error": err or "Failed to extract job description."}), 400
        return jsonify({"text": text})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/analyze", methods=["POST"])
def analyze():
    resume_text = (request.form.get("resume_text") or "").strip()
    resume_upload = request.files.get("resume_file")
    if resume_upload and resume_upload.filename:
        if not _allowed_file(resume_upload.filename, ALLOWED_RESUME_EXT):
            flash("Unsupported resume file type — please upload a PDF or DOCX.", "danger")
            return redirect(url_for("index"))
        ext = resume_upload.filename.rsplit(".", 1)[1].lower()
        try:
            raw_text = (_extract_text_from_pdf(resume_upload) if ext == "pdf"
                        else _extract_text_from_docx(resume_upload))
            if not raw_text.strip():
                flash("Could not extract any text from the resume file.", "danger")
                return redirect(url_for("index"))
            resume_text = analyzer.clean_text(raw_text)
        except Exception as exc:
            flash(f"Could not read resume file: {exc}", "danger")
            return redirect(url_for("index"))

    job_description = (request.form.get("job_description") or "").strip()
    jd_upload = request.files.get("jd_file")
    jd_url = (request.form.get("jd_url") or "").strip()

    if jd_upload and jd_upload.filename:
        if not _allowed_file(jd_upload.filename, ALLOWED_JD_EXT):
            flash("Unsupported job-description file type — please upload a PDF or DOCX.", "danger")
            return redirect(url_for("index"))
        ext = jd_upload.filename.rsplit(".", 1)[1].lower()
        try:
            jd_raw = (_extract_text_from_pdf(jd_upload) if ext == "pdf"
                      else _extract_text_from_docx(jd_upload))
            if not jd_raw.strip():
                flash("Could not extract any text from the job-description file.", "danger")
                return redirect(url_for("index"))
            job_description = jd_raw.strip()
        except Exception as exc:
            flash(f"Could not read job-description file: {exc}", "danger")
            return redirect(url_for("index"))
    elif not job_description and jd_url:
        try:
            text, err = extract_jd_from_url(jd_url)
            if err or not text:
                flash(err or "Failed to extract job description from that URL.", "danger")
                return redirect(url_for("index"))
            job_description = text
        except Exception as exc:
            flash(f"Could not fetch job description from URL: {exc}", "danger")
            return redirect(url_for("index"))

    if not resume_text or not job_description:
        flash("Please provide both a Resume and a Job Description "
              "(text, file, or — for the job — a URL).", "warning")
        return redirect(url_for("index"))

    try:
        study_hours = float(request.form.get("study_hours") or 10.0)
    except ValueError:
        study_hours = 10.0

    try:
        bundle = _run_pipeline(resume_text, job_description, study_hours)
    except Exception as exc:
        flash(f"Analysis failed: {exc}", "danger")
        return redirect(url_for("index"))

    rid = uuid.uuid4().hex
    RESULTS[rid] = bundle
    return redirect(url_for("results", rid=rid))


@app.route("/results/<rid>")
def results(rid):
    bundle = RESULTS.get(rid)
    if not bundle:
        abort(404)
    return render_template("results.html", rid=rid, **bundle)


@app.route("/results/<rid>/deep-analysis/<int:idx>", methods=["POST"])
def deep_analysis(rid, idx):
    bundle = RESULTS.get(rid)
    if not bundle:
        abort(404)

    alternatives = bundle.get("alternative_jobs") or []
    if idx < 0 or idx >= len(alternatives):
        abort(404)

    jd_text = (alternatives[idx].get("jd_text") or "").strip()
    if not jd_text:
        flash("This entry doesn't have a stored job description to analyze.", "warning")
        return redirect(url_for("results", rid=rid))

    try:
        new_bundle = _run_pipeline(bundle["resume_text"], jd_text, bundle["study_hours"])
        new_bundle["parent_rid"] = rid
    except Exception as exc:
        flash(f"Deep analysis failed: {exc}", "danger")
        return redirect(url_for("results", rid=rid))

    new_rid = uuid.uuid4().hex
    RESULTS[new_rid] = new_bundle
    return redirect(url_for("results", rid=new_rid))


@app.route("/results/<rid>/deep-analysis-live/<int:idx>", methods=["POST"])
def deep_analysis_live(rid, idx):
    bundle = RESULTS.get(rid)
    if not bundle:
        abort(404)

    live_jobs = bundle.get("live_jobs") or []
    if idx < 0 or idx >= len(live_jobs):
        abort(404)

    jd_text = (live_jobs[idx].get("jd_text") or "").strip()
    if not jd_text:
        flash("This posting doesn't have a stored job description to analyze.", "warning")
        return redirect(url_for("results", rid=rid))

    try:
        new_bundle = _run_pipeline(bundle["resume_text"], jd_text, bundle["study_hours"])
        new_bundle["parent_rid"] = rid
    except Exception as exc:
        flash(f"Deep analysis failed: {exc}", "danger")
        return redirect(url_for("results", rid=rid))

    new_rid = uuid.uuid4().hex
    RESULTS[new_rid] = new_bundle
    return redirect(url_for("results", rid=new_rid))


@app.route("/results/<rid>/export-pdf")
def export_pdf(rid):
    bundle = RESULTS.get(rid)
    if not bundle or not bundle.get("generator"):
        flash("Run the full analysis first to generate a roadmap, then export.", "warning")
        return redirect(url_for("results", rid=rid))

    candidate = (bundle["resume_text"].splitlines()[0][:40] if bundle["resume_text"] else "")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        out_path = tmp.name

    try:
        generate_pdf(
            generator=bundle["generator"],
            output_path=out_path,
            candidate_name=candidate,
            job_title="",
        )
    except Exception as exc:
        flash(f"Failed to write PDF: {exc}", "danger")
        return redirect(url_for("results", rid=rid))

    return send_file(out_path, as_attachment=True, download_name="career_roadmap.pdf",
                      mimetype="application/pdf")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)