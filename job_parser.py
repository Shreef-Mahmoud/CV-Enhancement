from __future__ import annotations

from llm_client import call_llm_async, JD_SYSTEM
from schemas import JDSkillsResponse
from skill_normalizer import full_normalize


class JobParser:

    async def parse(self, job_description: str) -> JDSkillsResponse:
        raw = await call_llm_async(
            JD_SYSTEM,
            f"Extract and classify all technical skills from this JD:\n\n{job_description}",
            JDSkillsResponse,
            "JD-Parse",
        )
        return JDSkillsResponse(
            required=full_normalize(raw.required),
            bonus=full_normalize(raw.bonus),
        )
