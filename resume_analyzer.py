from __future__ import annotations

import json

import torch

from config import (
    CLOUD_SPECIFIC_SKILLS,
    CLOUD_PARTIAL_LOW,
    PARTIAL_HIGH,
    PARTIAL_LOW,
    SEMANTIC_MISSING_THRESHOLD,
)
from embeddings import embed, cosine_sim
from llm_client import call_llm_async, GAP_SYSTEM
from schemas import GapAnalysisResponse, JDSkillsResponse, SkillResult, SkillStatus
from skill_normalizer import (
    _KEYWORD_SYNONYMS,
    _ALIAS_MAP,
    full_normalize,
)


class ResumeAnalyzer:

    @staticmethod
    def _chunk(resume: str) -> list[str]:
        lines = [ln.strip() for ln in resume.splitlines() if ln.strip()]
        if len(lines) <= 3:
            return lines
        return [" ".join(lines[i:i + 3]) for i in range(len(lines) - 2)]

    @staticmethod
    def _keyword_present(skill: str, resume_lower: str) -> bool:
        for kw in _KEYWORD_SYNONYMS.get(skill, []):
            if kw in resume_lower:
                return True
        core = skill.lower()
        for suffix in [
            " programming language", " relational database", " in-memory database",
            " search database", " container orchestration", " containerization",
            " infrastructure as code", " python web framework",
            " python testing framework", " javascript testing", " version control",
            " fine-tuning", " (retrieval-augmented generation)",
            " (parameter-efficient fine-tuning)",
        ]:
            if core.endswith(suffix):
                core = core[: -len(suffix)].strip()
                break
        return core in resume_lower

    @staticmethod
    def _extract_resume_skill_tokens(resume: str) -> list[str]:
        resume_lower = resume.lower()
        found: list[str] = []
        seen: set[str] = set()
        for canonical, keywords in _KEYWORD_SYNONYMS.items():
            for kw in keywords:
                if kw in resume_lower and canonical not in seen:
                    found.append(canonical)
                    seen.add(canonical)
                    break
        for alias, canonical in _ALIAS_MAP.items():
            if alias in resume_lower and canonical not in seen:
                found.append(canonical)
                seen.add(canonical)
        return found if found else ["software engineering"]


    def _classify_with_embeddings(
        self,
        jd_skill: str,
        resume_skills: list[str],
        resume_skill_embs: torch.Tensor,
    ) -> tuple[str, str | None, float]:
        if not resume_skills:
            return SkillStatus.GAP, None, 0.0

        jd_emb = embed([jd_skill])[0]
        best_score = 0.0
        best_idx   = 0
        for i in range(resume_skill_embs.shape[0]):
            s = cosine_sim(jd_emb, resume_skill_embs[i])
            if s > best_score:
                best_score = s
                best_idx   = i

        threshold_low = CLOUD_PARTIAL_LOW if jd_skill in CLOUD_SPECIFIC_SKILLS else PARTIAL_LOW

        if best_score >= PARTIAL_HIGH:
            return SkillStatus.DIRECT, resume_skills[best_idx], best_score
        elif best_score >= threshold_low:
            return SkillStatus.PARTIAL, resume_skills[best_idx], best_score
        else:
            return SkillStatus.GAP, None, best_score

    async def _llm_refine(self,all_skills: list[str],potential_keywords: list[str],resume: str,) -> GapAnalysisResponse:
        user_prompt = (
            f"RAW RESUME TEXT:\n{resume}\n\n"
            f"REQUIRED SKILLS:\n{json.dumps(all_skills, indent=2)}\n\n"
            f"POTENTIAL KEYWORDS (raw scanner output — may contain noise):\n"
            f"{json.dumps(potential_keywords, indent=2)}"
        )
        resp = await call_llm_async(
            GAP_SYSTEM,
            user_prompt,
            GapAnalysisResponse,
            "LLM-Refine",
        )
        return GapAnalysisResponse(
            matched=full_normalize(resp.matched),
            missing=full_normalize(resp.missing),
        )

    @staticmethod
    def _describe(status: str, skill: str, match: str | None, score: float) -> str:
        if status == SkillStatus.DIRECT:
            return (
                f"Semantically equivalent skill found: '{match}' (sim={score:.2f})."
                if match else "Confirmed present by LLM."
            )
        if status == SkillStatus.PARTIAL:
            return (
                f"Related skill '{match}' found (sim={score:.2f}). "
                f"Consider bridging the gap with a targeted course."
            )
        return f"No related skill found in resume (best sim={score:.2f}). Skill is missing."

    async def analyse(self,jd_skills: JDSkillsResponse,resume: str,) -> tuple[list[SkillResult], list[str], list[str]]:
        resume_lower = resume.lower()
        all_skills   = jd_skills.required + jd_skills.bonus

        resume_skill_tokens = self._extract_resume_skill_tokens(resume)
        resume_skill_embs   = embed(resume_skill_tokens) if resume_skill_tokens else None

        llm_response    = await self._llm_refine(all_skills, resume_skill_tokens, resume)
        llm_missing_set = {s.lower() for s in llm_response.missing}
        llm_matched_set = {s.lower() for s in llm_response.matched}

        chunks     = self._chunk(resume)
        chunk_embs = embed(chunks) if chunks else None

        results: list[SkillResult] = []

        for skill in all_skills:
            priority  = "Required" if skill in jd_skills.required else "Bonus"
            skill_low = skill.lower()

            if skill_low in llm_matched_set:
                if resume_skill_embs is not None:
                    status, match, score = self._classify_with_embeddings(
                        skill, resume_skill_tokens, resume_skill_embs
                    )
                    if status == SkillStatus.GAP:
                        status = SkillStatus.DIRECT
                        match  = None
                        score  = 0.85
                else:
                    status, match, score = SkillStatus.DIRECT, None, 0.9

                results.append(SkillResult(
                    skill=skill, priority=priority,
                    status=status, matched_skill=match, similarity=round(score, 4),
                    description=self._describe(status, skill, match, score),
                ))
                continue

            if skill_low in llm_missing_set:
                if resume_skill_embs is not None:
                    status, match, score = self._classify_with_embeddings(
                        skill, resume_skill_tokens, resume_skill_embs
                    )
                    if status == SkillStatus.DIRECT:
                        status = SkillStatus.PARTIAL
                else:
                    status, match, score = SkillStatus.GAP, None, 0.0

                results.append(SkillResult(
                    skill=skill, priority=priority,
                    status=status, matched_skill=match, similarity=round(score, 4),
                    description=self._describe(status, skill, match, score),
                ))
                continue

            if self._keyword_present(skill, resume_lower):
                results.append(SkillResult(
                    skill=skill, priority=priority,
                    status=SkillStatus.DIRECT, similarity=1.0,
                    description="Found via keyword match in resume.",
                ))
                continue

            if resume_skill_embs is not None:
                status, match, score = self._classify_with_embeddings(
                    skill, resume_skill_tokens, resume_skill_embs
                )
            else:
                status, match, score = SkillStatus.GAP, None, 0.0

            results.append(SkillResult(
                skill=skill, priority=priority,
                status=status, matched_skill=match, similarity=round(score, 4),
                description=self._describe(status, skill, match, score),
            ))

        covered = {r.skill.lower() for r in results}
        if chunk_embs is not None:
            for skill in all_skills:
                if skill.lower() in covered:
                    continue
                if self._keyword_present(skill, resume_lower):
                    continue
                score = float(
                    (chunk_embs @ embed([skill]).T).squeeze(-1).max().item()
                )
                if score < SEMANTIC_MISSING_THRESHOLD:
                    priority = "Required" if skill in jd_skills.required else "Bonus"
                    results.append(SkillResult(
                        skill=skill, priority=priority,
                        status=SkillStatus.GAP, similarity=round(score, 4),
                        description=f"Not found semantically (score={score:.4f}).",
                    ))

        return results, llm_response.matched, llm_response.missing
