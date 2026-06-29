from __future__ import annotations
import re
import traceback
from typing import Optional, Tuple
import json
import requests
from bs4 import BeautifulSoup
from openai import OpenAI

from config import GROQ_API_KEY
from config import LLM_MODEL

TIMEOUT = 20
MIN_TEXT_LENGTH = 200
DEBUG = True  

JINA_BASE = "https://r.jina.ai/"
JINA_HEADERS  = {"Accept": "text/plain", "User-Agent": "Mozilla/5.0"}
DIRECT_HEADERS = {"User-Agent": "Mozilla/5.0"}

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:

        _client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=GROQ_API_KEY,
        )
    return _client


def _dbg(label: str, value: str = "") -> None:
    if not DEBUG:
        return
    sep = "─" * 60
    print(f"\n{sep}\n[URL_EXTRACTOR] {label}")
    if value:
        preview = value[:400].replace("\n", " ↵ ")
        print(f"  {preview}{'…' if len(value) > 400 else ''}")
    print(sep)

def _strategy_jina(url: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        r = requests.get(JINA_BASE + url, headers=JINA_HEADERS, timeout=TIMEOUT)
        if r.status_code == 200:
            _dbg("Jina fetch OK", f"{len(r.text)} chars")
            return r.text, None
        _dbg(f"Jina HTTP {r.status_code}")
    except Exception as e:
        _dbg(f"Jina exception: {e}")
        return None, str(e)
    return None, "Jina returned non-200"


def _strategy_direct(url: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        r = requests.get(url, headers=DIRECT_HEADERS, timeout=TIMEOUT)
        if r.status_code == 200:
            text = BeautifulSoup(r.text, "html.parser").get_text("\n")
            _dbg("Direct fetch OK", f"{len(text)} chars")
            return text, None
        _dbg(f"Direct HTTP {r.status_code}")
    except Exception as e:
        _dbg(f"Direct exception: {e}")
        return None, str(e)
    return None, "Direct fetch failed"


def _strip_jina_metadata(text: str) -> str:
    text = re.sub(r"^Title:.*$",             "", text, flags=re.MULTILINE)
    text = re.sub(r"^URL Source:.*$",        "", text, flags=re.MULTILINE)
    text = re.sub(r"^Warning:.*$",           "", text, flags=re.MULTILINE)
    text = re.sub(r"^Markdown Content:\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(
        r'^.+\s*\|\s*(Careerjet|Bayt\.com|Bayt|Indeed|LinkedIn|Wuzzuf|'
        r'Glassdoor|Naukri|ZipRecruiter|Monster|GulfTalent|Laimoon|Forasna)\s*$',
        "", text, flags=re.MULTILINE | re.I,
    )
    return re.sub(r"\n{3,}", "\n\n", text).strip()

_BLOCKED_SIGNALS = [
    r"just a moment", r"performing security verification",
    r"security service to protect",
    r"verif(y|ying|ication) (you are not a bot|required)",
    r"error 403", r"403.*forbidden", r"access denied",
    r"cloudflare ray id", r"enable javascript and cookies",
    r"ddos.protection", r"bot.detection",
    r"this (page|site) is protected",
]
_BLOCKED_MESSAGE = (
    "This website blocked the request (CAPTCHA / bot-protection / 403).\n\n"
    "Please copy the job description text manually from the page."
)

def _is_blocked_page(text: str) -> bool:
    snippet = text[:3000].lower()
    return any(re.search(p, snippet, re.I) for p in _BLOCKED_SIGNALS)

_CONTENT_STOP = re.compile(
    r"("
    r"\bSimilar Jobs\b|\bRelated Jobs\b|\bDiscover More Jobs\b|"
    r"\bPeople who (?:applied|viewed)\b|"
    r"\bYou might also\b|\bRecommended Jobs\b|"
    r"\bOther Jobs\b|\bJobs you may like\b|"
    r"\bUpgrade to (?:Premium|Pro)\b|"
    r"\bForward this job\b|\bJob Seekers\b|\bRecruiters\b|"
    r"\bPartners\b|"                   # \b so it does NOT match "partnerships"
    r"All rights reserved|©\s*\d{4}|"
    r"\bSign in to apply\b|\bLog in to apply\b|"
    r"\bCreate an? account to apply\b|"
    r"\bHiring\?"
    r")",
    re.I,
)

def _extract_main_section(text: str) -> str:
    start = re.search(r"Job Description", text, re.I)
    sub   = text[start.start():] if start else text
    end   = _CONTENT_STOP.search(sub)
    return sub[:end.start()] if end else sub

def _split_merged_lines(text: str) -> str:
    text = re.sub(r'([.!?)\]])([A-Z][a-z])', r'\1\n\2', text)
    text = re.sub(r'(:)([A-Z][a-z])',         r'\1\n\2', text)
    text = re.sub(r'([a-z])([A-Z][a-z]{2,})', r'\1\n\2', text)
    return text

def _fallback_clean(raw: str) -> str:
    text = _split_merged_lines(raw)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*|\*|__|_", "", text)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[.*?\]\(.*?\)", "", text)
    text = re.sub(
        r'^[A-Za-z\s]+,\s*(Cairo|Egypt|UAE|Saudi Arabia|Qatar|Kuwait|Jordan|Lebanon).*$',
        '', text, flags=re.MULTILINE,
    )
    text = re.sub(r'\d+\s*(?:hour|day|week|month|year)s?\s*ago', '', text, flags=re.I)
    text = re.sub(r'posted\s+.+?\s+ago', '', text, flags=re.I)
    text = re.sub(r'Confidential Company.*', '', text, flags=re.I)

    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or len(line) < 4:
            continue
        if re.match(
            r'^(?:Permanent|Contract|Full-?time|Part-?time|Remote|Hybrid|'
            r'On-?site|Freelance|Internship|Temporary)$', line, re.I):
            continue
        if re.match(
            r'^(?:Cairo|Alexandria|Giza|Egypt|Dubai|Riyadh|Doha|Amman|'
            r'Abu Dhabi|Jeddah|Kuwait City|Muscat|Beirut)$', line, re.I):
            continue
        if re.match(r'^\d+\s*(?:to|-)\s*\d+\s*years', line, re.I):
            continue
        if re.search(
            r'(?:Apply For Job|Related Jobs|Similar Jobs|Featured Jobs|'
            r'Discover More Jobs|Join now|Hiring\?|Forward this job|'
            r'Follow this company|Upgrade to Premium|'
            r'People who (?:applied|viewed))', line, re.I):
            continue
        lines.append(line)

    return "\n".join(lines).strip()

def _clean_with_llm(text: str) -> Tuple[str, bool, Optional[str]]:
    system = """
You are a strict job-post extractor. Extract ONLY the actual job description
and job requirements from the messy scraped webpage text the user sends you.

Return ONLY valid JSON — nothing else, no extra text, no code fences:
{
  "job_description": ["bullet string", ...],
  "job_requirements": ["bullet string", ...]
}

KEEP:
- Responsibilities, duties, and tasks the employee will perform.
- Required skills, tools, technologies, qualifications, certifications.
- "Nice to have" / preferred qualifications → put in job_requirements.

DISCARD (do NOT include any of these):
- Page title, site name, company name
- Location, city, country, work model, employment type
- Language requirement lines
- Posting date or relative time
- Salary or compensation
- Apply / Save / Share / Forward CTAs
- About the Company or About Us paragraphs
- Related, similar, or recommended jobs sections
- Footer, copyright, navigation links
- CAPTCHA or bot-detection text
- Disclaimers about candidate qualifications
- Role overview paragraphs describing the company rather than actual duties
- Preferred candidate fields (nationality, residence, years of experience)
- Translation notices

Rules:
- Do NOT invent anything — only use text present in the input.
- Split content into short, clean, single-idea strings.
- If a section is absent return [] for it.
"""
    try:
        _dbg("Calling LLM", f"Input: {len(text)} chars")
        resp = _get_client().chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": text[:12000]},
            ],
            temperature=0.0,
            max_tokens=1500,
        )
        raw = (resp.choices[0].message.content or "").strip()
        _dbg("LLM raw response", raw)

        cleaned = raw.replace("```json", "").replace("```", "").strip()
        data     = json.loads(cleaned)

        job_desc = data.get("job_description", [])
        job_req  = data.get("job_requirements", [])

        if not isinstance(job_desc, list) or not isinstance(job_req, list):
            return "", False, "LLM returned wrong types (not lists)"
        if not job_desc and not job_req:
            return "", False, "LLM returned empty lists"

        combined = " ".join(job_desc + job_req).lower()
        if any(x in combined for x in [
            "just a moment", "captcha", "security verification",
            "not a bot", "403", "performing security"
        ]):
            return "", True, None

        result = []
        if job_desc:
            result.append("Job Description")
            result.extend(job_desc)
        if job_req:
            result.append("\nJob Requirements")
            result.extend(job_req)

        final = "\n".join(result)
        _dbg("LLM output", final)
        return final, False, None

    except json.JSONDecodeError as e:
        return "", False, f"LLM returned invalid JSON: {e}"
    except Exception as e:
        msg = f"LLM call failed: {type(e).__name__}: {e}"
        _dbg(msg + "\n" + traceback.format_exc())
        return "", False, msg

def extract_jd_from_url(url: str) -> Tuple[Optional[str], Optional[str]]:
    raw_text, _ = _strategy_jina(url)
    if not raw_text:
        raw_text, err = _strategy_direct(url)
        if not raw_text:
            return None, err or "Could not fetch the URL."

    raw_text = _strip_jina_metadata(raw_text)
    _dbg("After Jina strip", raw_text[:500])

    if _is_blocked_page(raw_text):
        _dbg("BLOCKED PAGE detected")
        return None, _BLOCKED_MESSAGE

    section     = _extract_main_section(raw_text)
    pre_cleaned = _fallback_clean(section)
    _dbg("pre_cleaned", pre_cleaned[:500])

    llm_cleaned, is_blocked, llm_error = _clean_with_llm(pre_cleaned)

    if is_blocked:
        return None, _BLOCKED_MESSAGE

    if llm_error:
        _dbg(f"LLM FAILED: {llm_error}")
        if len(pre_cleaned) >= MIN_TEXT_LENGTH:
            warning = (
                f"⚠ LLM refinement failed ({llm_error}).\n"
                f"Showing pre-filtered text — review before analysis.\n"
                f"{'─' * 60}\n\n"
            )
            return warning + pre_cleaned, None
        return None, f"Extraction failed and LLM also failed: {llm_error}"

    if llm_cleaned:
        _dbg("Returning LLM-cleaned result")
        return llm_cleaned, None

    if len(pre_cleaned) >= MIN_TEXT_LENGTH:
        _dbg("LLM empty — falling back to pre_cleaned")
        return (
            "⚠ LLM returned no content. Showing pre-filtered text.\n"
            f"{'─' * 60}\n\n" + pre_cleaned
        ), None

    return None, "Could not extract a meaningful job description from this URL."