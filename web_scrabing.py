from __future__ import annotations

import re
import time

import requests
from bs4 import BeautifulSoup
from sentence_transformers import util

from alt_job_matcher import _clean_keywords, _TECH_SIGNALS, _BUSINESS_SIGNALS


def get_headers() -> dict[str, str]:
    return {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }


def _extract_signal_keywords(resume_text: str) -> list[str]:
    text_lower = resume_text.lower()
    hits = [sig for sig in _TECH_SIGNALS if sig in text_lower]
    hits += [sig for sig in _BUSINESS_SIGNALS if sig in text_lower]
    return hits


def deduce_best_job_title(resume_text: str) -> str:
    hits = _extract_signal_keywords(resume_text)
    signal_blob = " ".join(hits)

    if any(kw in signal_blob for kw in ("machine learning", "pytorch", "tensorflow")):
        return "Machine Learning Engineer"
    if any(kw in signal_blob for kw in ("devops", "terraform", "kubernetes")):
        return "DevOps Engineer"
    if any(kw in signal_blob for kw in ("data pipeline", "etl", "spark", "kafka")):
        return "Data Engineer"
    if any(kw in signal_blob for kw in ("fastapi", "django", "flask", "backend")):
        return "Python Backend Developer"
    if any(kw in signal_blob for kw in ("react", "frontend", "full-stack")):
        return "Frontend Developer"
    if any(kw in signal_blob for kw in ("human resources", "talent acquisition", "recruiting", "recruitment")):
        return "HR Specialist"
    if any(kw in signal_blob for kw in ("project manager", "project management", "stakeholder management")):
        return "Project Manager"
    if any(kw in signal_blob for kw in ("marketing strategy", "campaign", "brand strategy")):
        return "Marketing Specialist"

    if hits:
        return f"{hits[0].title()} Specialist"
    return "Software Engineer"


def _clean_jd_text(text: str) -> str:
    import re as _re
    text = _re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = _re.sub(r'[ \t]+', ' ', text)
    text = _re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def fetch_linkedin_description(job_id: str) -> str:
    url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"
    try:
        response = requests.get(url, headers=get_headers(), timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        desc_div = soup.find("div", class_=re.compile(r"description"))
        return _clean_jd_text(desc_div.text.strip()) if desc_div else ""
    except Exception:
        return ""


def fetch_wuzzuf_description(url: str) -> str:
    try:
        response = requests.get(url, headers=get_headers(), timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        desc_section = soup.find("section", class_="css-v79t6e")
        return _clean_jd_text(desc_section.text.strip()) if desc_section else ""
    except Exception:
        return ""


def scrape_linkedin_pool(search_query: str, limit: int = 12) -> list[dict]:
    url = (
        "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
        f"?keywords={search_query}&location=Egypt"
    )
    try:
        response = requests.get(url, headers=get_headers(), timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        job_cards = soup.find_all("div", class_="base-search-card__info")
        pool: dict[str, dict] = {}
        for card in job_cards[:limit]:
            title_tag = card.find("h3", class_="base-search-card__title")
            if not title_tag:
                continue
            title = title_tag.text.strip()
            link_tag = card.find_previous("a", class_="base-card__full-link")
            if link_tag and link_tag.get("href"):
                link = link_tag["href"]
                job_id = link.split("?")[0].split("-")[-1]
                pool[job_id] = {
                    "platform": "LinkedIn",
                    "title": title,
                    "link": link,
                    "identifier": job_id,
                }
        return list(pool.values())
    except Exception:
        return []


def scrape_wuzzuf_pool(search_query: str, limit: int = 12) -> list[dict]:
    url = f"https://wuzzuf.net/search/jobs/?q={search_query}"
    try:
        response = requests.get(url, headers=get_headers(), timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")
        job_containers = soup.find_all("div", class_="css-pkv09c")
        pool: dict[str, dict] = {}
        for container in job_containers[:limit]:
            title_element = container.find("h2", class_="css-m604q6")
            if not title_element:
                continue
            link_tag = title_element.find("a")
            if not link_tag or not link_tag.get("href"):
                continue
            title = title_element.text.strip()
            link = "https://wuzzuf.net" + link_tag["href"]
            pool[link] = {
                "platform": "Wuzzuf",
                "title": title,
                "link": link,
                "identifier": link,
            }
        return list(pool.values())
    except Exception:
        return []


def _score_resume_against_jd(resume_text: str, jd_text: str, analyzer) -> tuple[float, list[str], list[str]]:
    clean_res = analyzer.clean_text(resume_text)

    jd_emb = analyzer.encode_long_text(analyzer.doc_model, jd_text)
    res_emb = analyzer.encode_long_text(analyzer.doc_model, clean_res)
    semantic_sim = float(util.cos_sim(res_emb, jd_emb).item())

    jd_keywords = analyzer.extract_jd_keywords(jd_text)
    if not jd_keywords:
        return 0.0, [], []

    flat_profile = {"experience": 1.0}
    sections = {"experience": clean_res}

    kw_score, matched_kws, missing_kws = analyzer.get_weighted_keyword_score(
        sections, jd_keywords, flat_profile,
        semantic_threshold=0.55, exact_threshold=0.75,
    )

    blended_raw = (semantic_sim * 0.40) + (kw_score * 0.60)
    final_score = round(analyzer.calculate_sigmoid_score(blended_raw) * 100, 2)

    clean_matched = _clean_keywords(matched_kws)[:8]
    clean_missing = _clean_keywords(missing_kws)[:5]

    return final_score, clean_matched, clean_missing


def _make_urls_for_posting(platform: str, link: str) -> dict[str, str]:
    key = "linkedin" if platform == "LinkedIn" else "wuzzuf"
    return {key: link}


_FETCH_DELAY_SECONDS = 0.8

_MIN_QUALIFYING_THRESHOLD = 35.0


def find_live_alternative_jobs(resume_text: str,primary_ats_score: float,analyzer,top_n: int = 6,pool_limit: int = 12,) -> list[dict]:
    search_title = deduce_best_job_title(resume_text)

    li_pool = scrape_linkedin_pool(search_title, limit=pool_limit)
    wz_pool = scrape_wuzzuf_pool(search_title, limit=pool_limit)
    combined_pool = li_pool + wz_pool

    if not combined_pool:
        return []

    results: list[dict] = []

    for job in combined_pool:
        if job["platform"] == "LinkedIn":
            jd_text = fetch_linkedin_description(job["identifier"])
        else:
            jd_text = fetch_wuzzuf_description(job["identifier"])

        time.sleep(_FETCH_DELAY_SECONDS)

        if not jd_text:
            continue

        try:
            score, matched, missing = _score_resume_against_jd(resume_text, jd_text, analyzer)
        except Exception:
            continue

        verdict = (
            "Strong" if score > 70 else
            "Moderate" if score > 45 else
            "Weak"
        )

        results.append({
            "title": job["title"],
            "ats_score": score,
            "delta": round(score - primary_ats_score, 1),
            "verdict": verdict,
            "matched": matched,
            "missing": missing,
            "urls": _make_urls_for_posting(job["platform"], job["link"]),
            "jd_text": jd_text.strip(),
        })

    results.sort(key=lambda x: x["ats_score"], reverse=True)
    top_results = results[:top_n]

    if not top_results or top_results[0]["ats_score"] < _MIN_QUALIFYING_THRESHOLD:
        return []

    return top_results