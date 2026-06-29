from __future__ import annotations

import asyncio
import io as _io
import logging
import os
import sys
import warnings

logging.basicConfig(level=logging.CRITICAL)
for _noisy in (
    "sentence_transformers", "transformers", "torch",
    "urllib3", "filelock", "huggingface_hub", "tqdm",
    "pipeline", "root",
):
    logging.getLogger(_noisy).setLevel(logging.CRITICAL)

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_real_stderr = sys.stderr
sys.stderr = _io.StringIO()

import pandas as pd  

sys.stderr = _real_stderr

from config import OUTPUT_CSV
from job_parser import JobParser
from resume_analyzer import ResumeAnalyzer
from course_recommender import CourseRecommender
from report_builder import build_ats_block, build_full_report
from schemas import JDSkillsResponse, SkillStatus
from skill_normalizer import canonicalize

log = logging.getLogger("pipeline")   

async def _run_pipeline(resume_text:     str,job_description: str,) -> tuple[JDSkillsResponse, list, list[str], list[str], list[dict]]:
    jd_skills = await JobParser().parse(job_description)

    skill_results, llm_matched, llm_missing = await ResumeAnalyzer().analyse(
        jd_skills, resume_text
    )

    recommendations = await CourseRecommender().recommend(
        skill_results,
        include_partial=True,
        resume_text=resume_text,
        job_description=job_description,
    )

    if recommendations:
        try:
            pd.DataFrame(recommendations).to_csv(OUTPUT_CSV, index=False)
        except Exception:
            pass

    return jd_skills, skill_results, llm_matched, llm_missing, recommendations


def _run_loop(coro):
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        loop.close()

_last_skill_results:   list[dict] | None = None
_last_recommendations: list[dict] | None = None

def run_gap(resume_text: str, job_description: str) -> str:
    return run_gap_dict(resume_text, job_description)["report"]


def run_gap_dict(resume_text: str, job_description: str) -> dict:
    async def _pipeline() -> dict:
        jd_skills, skill_results, llm_matched, llm_missing, recommendations = \
            await _run_pipeline(resume_text, job_description)

        report = build_full_report(
            jd_skills, skill_results, recommendations,
            llm_matched, llm_missing,
        )

        return {
            "report":        report,
            "required_gaps": [r.skill for r in skill_results
                              if r.priority == "Required" and r.status == SkillStatus.GAP],
            "bonus_gaps":    [r.skill for r in skill_results
                              if r.priority == "Bonus"    and r.status == SkillStatus.GAP],
            "partial":       [r.skill for r in skill_results
                              if r.status == SkillStatus.PARTIAL],
            "llm_matched":   llm_matched,
            "llm_missing":   llm_missing,
        }

    return _run_loop(_pipeline())


def run_full(resume_text:     str,job_description: str,ats_results:     dict,) -> str:
    async def _pipeline() -> str:
        jd_skills, skill_results, llm_matched, llm_missing, recommendations = \
            await _run_pipeline(resume_text, job_description)

        llm_matched_required = [
            s for s in llm_matched
            if s in jd_skills.required or canonicalize(s) in jd_skills.required
        ]
        llm_missing_required = [
            s for s in llm_missing
            if s in jd_skills.required or canonicalize(s) in jd_skills.required
        ]

        total_kw = len(llm_matched_required) + len(llm_missing_required)
        new_keyword_pct = (
            round(len(llm_matched_required) / total_kw * 100) if total_kw > 0 else 0
        )

        semantic_pct  = ats_results.get("semantic_alignment", 0)
        new_ats_score = round(0.6 * semantic_pct + 0.4 * new_keyword_pct)

        if new_ats_score > 70:
            new_verdict = "Strong Match"
        elif new_ats_score > 45:
            new_verdict = "Moderate Match"
        else:
            new_verdict = "Weak Match"

        patched = dict(ats_results)
        patched["matched_keywords"]    = llm_matched_required
        patched["missing_keywords"]    = llm_missing_required
        patched["keyword_fulfillment"] = new_keyword_pct
        patched["ats_score"]           = new_ats_score
        patched["verdict"]             = new_verdict

        import Skill_Gap as _self
        _self._last_skill_results = [
            {
                "Missing Skill": r.skill,
                "Priority":      r.priority,
                "Skill Status":  r.status.value if hasattr(r.status, "value") else str(r.status),
            }
            for r in skill_results
        ]
        _self._last_recommendations = list(recommendations) 

        ats_block = build_ats_block(patched, llm_matched_required, llm_missing_required)

        return build_full_report(
            jd_skills, skill_results, recommendations,
            llm_matched, llm_missing,
            ats_block=ats_block,
            ats_score=new_ats_score,
        )

    return _run_loop(_pipeline())