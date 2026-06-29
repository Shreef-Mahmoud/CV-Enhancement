from __future__ import annotations

import asyncio
import json
import random
import re
import time as _time
from pathlib import Path
from ddgs import DDGS                   

from config import (
    COURSES_PER_SKILL,
    MAX_CONCURRENT_SKILLS,
    _SEARCH_DELAY,
    _SEARCH_RETRIES,
)
from course_reranker import rerank_courses_for_skill
from schemas import SkillResult, SkillStatus
from llm_client import get_async_client
from config import LLM_MODEL

CONTEXT_ENRICHMENT_MAP: dict[str, str] = {
    "dbt":              "dbt analytics engineering data tool",
    "graphql":          "graphql api development backend",
    "celery":           "celery python distributed task queue",
    "go":               "golang programming language",
    "vector databases": "vector databases pinecone chroma milvus for ai",
    "r":                "r programming language data science statistics",
    "c":                "c programming language systems",
    "rust":             "rust programming language systems",
    "spark":            "apache spark big data processing",
    "kafka":            "apache kafka event streaming",
    "airflow":          "apache airflow workflow orchestration",
}


def clean_course_title(title: str) -> str:
    if not title:
        return ""

    title = re.sub(
        r'\[Full[- ]?[Cc]ourse\]|\[Udemy\]|\[Coursera\]|Updated\s+v?\d{4}!?',
        '',
        title,
        flags=re.IGNORECASE,
    )

    title = re.sub(r'([a-z0-9,;.!])([A-Z])', r'\1 \2', title)

    title = title.strip()

    half_len = len(title) // 2
    if half_len > 0 and title[:half_len] == title[half_len:]:
        title = title[:half_len]

    return title.strip()


_HOURS_PROMPT = """\
You are given a course title and a short description.
Estimate how many hours it would typically take to complete this course.
Reply with a SINGLE integer (whole number only, no units, no explanation).
If you truly cannot estimate, reply with 0.

Title: {title}
Description: {description}
"""

async def _estimate_course_hours(title: str, description: str) -> int:
    try:
        client = get_async_client()
        resp = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{
                "role": "user",
                "content": _HOURS_PROMPT.format(
                    title=title,
                    description=description[:300],
                ),
            }],
            max_tokens=10,
            temperature=0.0,
        )
        raw = resp.choices[0].message.content.strip()
        import re as _re
        match = _re.search(r"\d+", raw)
        return int(match.group()) if match else 0
    except Exception:
        return 0

_search_lock: asyncio.Lock | None = None
_search_lock_loop: asyncio.AbstractEventLoop | None = None


def _get_search_lock() -> asyncio.Lock:
    global _search_lock, _search_lock_loop
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    if _search_lock is None or _search_lock_loop is not current_loop:
        _search_lock = asyncio.Lock()
        _search_lock_loop = current_loop
    return _search_lock

_CACHE_FILE = Path("search_cache.json")
_JITTER_MIN = 0.5  
_JITTER_MAX = 1.5   

def _load_cache() -> dict:
    if not _CACHE_FILE.exists():
        return {}
    try:
        with _CACHE_FILE.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, OSError, ValueError):
        pass
    return {}


def _save_cache(cache: dict) -> None:
    try:
        with _CACHE_FILE.open("w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=2, ensure_ascii=False)
    except OSError:
        pass

def _simplify_skill_query(skill: str) -> str:
    skill = re.sub(r"\s*\(.*?\)", "", skill).strip()
    for sfx in [
        " Relational Database", " In-Memory Database", " Search Database",
        " Container Orchestration", " Containerization",
        " Infrastructure as Code", " Python Web Framework",
        " Python Testing Framework", " Version Control",
        " Analytics Engineering Tool", " Task Queue",
        " Web Framework", " Programming Language",
    ]:
        if skill.endswith(sfx):
            skill = skill[: -len(sfx)].strip()
            break
    enriched = CONTEXT_ENRICHMENT_MAP.get(skill.lower(), None)
    if enriched:
        skill = enriched
    return skill


def _search_courses_sync(skill: str) -> list[dict]:
    simple       = _simplify_skill_query(skill)
    course_list: list[dict] = []
    seen_links:  set[str]   = set()

    platform_queries = [
        (f'site:udemy.com/course/ "{simple}" programming course',   "Udemy",    "udemy.com/course/"),
        (f'site:coursera.org/learn/ "{simple}" programming course', "Coursera", "coursera.org/learn/"),
    ]
    per_platform = max(2, (COURSES_PER_SKILL // 2) + 1)

    for query, platform, url_marker in platform_queries:
        if len(course_list) >= COURSES_PER_SKILL:
            break
        try:
            with DDGS() as ddgs:
                hits = list(ddgs.text(query, max_results=per_platform + 2))
        except Exception:
            hits = []

        for r in hits:
            link  = (r.get("href") or r.get("url") or "").strip()
            title = (r.get("title") or "").strip()
            body  = (r.get("body")  or f"Course covering {simple}.").strip()

            clean_title = clean_course_title(title.split("|")[0].split(" - ")[0].strip())
            link = link.split("?")[0].split("#")[0].rstrip("/")
            if "udemy.com/course/" in link:
                link += "/"

            if url_marker not in link or not clean_title or link in seen_links:
                continue

            seen_links.add(link)
            course_list.append({
                "Platform":        platform,
                "Course Name":     clean_title,
                "Link":            link,
                "Description":     body[:200],
                "Estimated Hours": 0,   
            })

            if len(course_list) >= COURSES_PER_SKILL:
                break

        jitter = random.uniform(_JITTER_MIN, _JITTER_MAX)
        _time.sleep(jitter)

    return course_list


async def _fetch_courses_for_skill(skill: str) -> list[dict]:
    cache = _load_cache()
    if skill in cache and isinstance(cache[skill], list) and cache[skill]:
        courses = cache[skill]
        updated = False
        for c in courses:
            if not c.get("Estimated Hours"):
                c["Estimated Hours"] = await _estimate_course_hours(
                    c.get("Course Name", ""),
                    c.get("Description", ""),
                )
                updated = True
        if updated:
            cache[skill] = courses
            _save_cache(cache)
        return courses

    for attempt in range(1, _SEARCH_RETRIES + 1):
        async with _get_search_lock():
            try:
                courses = await asyncio.to_thread(_search_courses_sync, skill)
            except Exception:
                courses = []
            await asyncio.sleep(_SEARCH_DELAY)

        if courses:
            for c in courses:
                c["Estimated Hours"] = await _estimate_course_hours(
                    c.get("Course Name", ""),
                    c.get("Description", ""),
                )
            cache = _load_cache()
            cache[skill] = courses
            _save_cache(cache)
            return courses

        await asyncio.sleep(_SEARCH_DELAY * attempt * 2)

    return []


def _build_candidates(sr: SkillResult, courses: list[dict]) -> list[dict]:
    return [
        {
            "Priority":             sr.priority,
            "Skill Status":         sr.status,
            "Missing Skill":        sr.skill,
            "Matched Resume Skill": sr.matched_skill or "--",
            "Rank":                 rank,
            "Recommended Course":   clean_course_title(c["Course Name"]),
            "Platform":             c["Platform"],
            "Semantic Score":       1.0,
            "URL":                  c["Link"],
            "Description":          c.get("Description", ""),
            "Estimated Hours":      c.get("Estimated Hours", 0),
        }
        for rank, c in enumerate(courses, 1)
    ]

class CourseRecommender:

    async def recommend(
        self,
        skill_results:   list[SkillResult],
        include_partial: bool = True,
        resume_text:     str  = "",
        job_description: str  = "",
    ) -> list[dict]:
        priority_order = [
            ("Required", SkillStatus.GAP),
            ("Bonus",    SkillStatus.GAP),
        ]
        if include_partial:
            priority_order += [
                ("Required", SkillStatus.PARTIAL),
                ("Bonus",    SkillStatus.PARTIAL),
            ]

        targets: list[SkillResult] = [
            r
            for prio, stat in priority_order
            for r in skill_results
            if r.priority == prio and r.status == stat
        ]

        if not targets:
            return []

        sem = asyncio.Semaphore(MAX_CONCURRENT_SKILLS)

        async def _fetch(sr: SkillResult) -> tuple[SkillResult, list[dict]]:
            async with sem:
                courses = await _fetch_courses_for_skill(sr.skill)
            return sr, courses

        fetch_pairs: list[tuple] = await asyncio.gather(
            *[_fetch(sr) for sr in targets]
        )

        async def _rerank(sr: SkillResult, candidates: list[dict]) -> list[dict]:
            if not candidates:
                return []
            async with sem:
                best_3 = await rerank_courses_for_skill(
                    resume_text=resume_text,
                    job_description=job_description,
                    skill_name=sr.skill,
                    top_10_courses=candidates,
                )
            for new_rank, course in enumerate(best_3, 1):
                course["Rank"] = new_rank
            return best_3

        rerank_results: list[list[dict]] = await asyncio.gather(
            *[_rerank(sr, _build_candidates(sr, courses))
              for sr, courses in fetch_pairs]
        )

        results: list[dict] = []
        for batch in rerank_results:
            results.extend(batch)
        return results