from __future__ import annotations

import asyncio
import logging
import warnings

logging.basicConfig(level=logging.CRITICAL)
warnings.filterwarnings("ignore")

from config import RERANKER_TOP_K, LLM_MAX_RETRIES, LLM_RETRY_DELAY
from llm_client import get_async_client, _clean_parse, RERANKER_SYSTEM
from schemas import RerankerResponse

log = logging.getLogger("course_reranker")   # stays CRITICAL — silent


def _build_user_prompt(resume_text:    str,job_description: str,skill_name:     str,top_courses:    list[dict],) -> str:
    resume_excerpt = resume_text[:3000].strip()
    jd_excerpt     = job_description[:2000].strip()

    course_catalogue = "\n".join(
        f"  [{i}] [{c.get('Platform', 'Unknown')}]  "
        f"{c.get('Recommended Course', 'Unnamed')}  "
        f"(semantic_score={c.get('Semantic Score', 0):.3f})"
        for i, c in enumerate(top_courses)
    )

    return (
        f"SKILL TO ADDRESS: {skill_name}\n\n"
        f"━━━  CANDIDATE RESUME (excerpt)  ━━━\n"
        f"{resume_excerpt}\n\n"
        f"━━━  JOB DESCRIPTION (excerpt)  ━━━\n"
        f"{jd_excerpt}\n\n"
        f"━━━  CANDIDATE COURSES (0-based index)  ━━━\n"
        f"{course_catalogue}\n\n"
        f"IMPORTANT: The skill to address is '{skill_name}'. "
        f"Only select courses that are directly and specifically about this skill. "
        f"Reject any course whose title or description is about a clearly different topic "
        f"(e.g. a psychology course when the skill is a data tool, or a frontend course "
        f"when the skill is a cloud/backend technology). "
        f"If fewer than {RERANKER_TOP_K} courses are relevant, return only the relevant ones.\n\n"
        f"Select the best {RERANKER_TOP_K} courses from the list above "
        f"and return their 0-based indices as JSON."
    )


async def rerank_courses_for_skill(resume_text:     str,job_description: str,skill_name:      str,top_10_courses:  list[dict],) -> list[dict]:
    if not top_10_courses:
        return []
    if len(top_10_courses) <= RERANKER_TOP_K:
        return top_10_courses

    system_prompt = RERANKER_SYSTEM.format(top_k=RERANKER_TOP_K) + """

CRITICAL REGULATION FOR DOMAIN ALIGNMENT:
- You are acting as a Senior Technical Recruiter. You must strictly evaluate whether a candidate course matches the intended software development, data engineering, or DevOps domain of the requested skill name.
- If a course belongs to an entirely unrelated domain—specifically 'Dialectical Behaviour Therapy' or 'Distress Tolerance' for the data engineering tool 'dbt', general business leadership courses for 'Vector Databases', or unrelated vendor certifications for 'GraphQL'—you MUST assign it a score of 0.0 and DISCARD it completely.
- Never choose a course purely because it is the only one available. If a candidate list contains only domain-mismatched courses, return an empty JSON list `[]`.
- REDUNDANCY AVOIDANCE: Avoid recommending comprehensive "Combo" courses (e.g., 'Learn Python and Django from scratch') if the user's resume or prior context demonstrates that they have already mastered or have a standalone milestone dedicated entirely to learning the prerequisite foundation (e.g., Python). Focus exclusively on the core target skill."""
    user_prompt   = _build_user_prompt(
        resume_text, job_description, skill_name, top_10_courses
    )

    client = get_async_client()
    delay  = LLM_RETRY_DELAY

    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            resp = await client.chat.completions.create(
                model=__import__("config").LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                max_tokens=512,
                temperature=0.0,
            )

            raw_content       = resp.choices[0].message.content or ""
            parsed            = _clean_parse(raw_content)
            reranker_response = RerankerResponse.model_validate(parsed)

            valid_indices = [
                idx for idx in reranker_response.selected_indices
                if 0 <= idx < len(top_10_courses)
            ]

            if not valid_indices:
                raise ValueError(
                    f"All selected indices out of range: {reranker_response.selected_indices}"
                )

            return [top_10_courses[i] for i in valid_indices]

        except Exception as exc:
            log.debug(
                "rerank_courses_for_skill: attempt %d/%d failed for skill '%s': %s",
                attempt, LLM_MAX_RETRIES, skill_name, exc,
            )
            if attempt < LLM_MAX_RETRIES:
                await asyncio.sleep(delay)
                delay *= 2

    log.debug("rerank_courses_for_skill: fallback for skill '%s'", skill_name)
    return top_10_courses[:RERANKER_TOP_K]

def rerank_courses_for_skill_sync(resume_text:     str,job_description: str,skill_name:      str,top_10_courses:  list[dict],) -> list[dict]:
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(
            rerank_courses_for_skill(
                resume_text, job_description, skill_name, top_10_courses
            )
        )
    finally:
        loop.close()