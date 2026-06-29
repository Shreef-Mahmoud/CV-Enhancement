from __future__ import annotations

from pydantic import BaseModel, Field, field_validator
from typing import TypeVar


T = TypeVar("T", bound=BaseModel)


def _dedup(lst: list) -> list[str]:
    seen: set[str] = set()
    out:  list[str] = []
    for item in lst:
        s = str(item).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


class JDSkillsResponse(BaseModel):
    required: list[str] = Field(default_factory=list)
    bonus:    list[str] = Field(default_factory=list)

    @field_validator("required", "bonus", mode="before")
    @classmethod
    def clean(cls, v: list) -> list[str]:
        return _dedup(v)


class GapAnalysisResponse(BaseModel):
    missing: list[str] = Field(default_factory=list)
    matched: list[str] = Field(default_factory=list)

    @field_validator("missing", "matched", mode="before")
    @classmethod
    def clean(cls, v: list) -> list[str]:
        return _dedup(v)


class RerankerResponse(BaseModel):
    selected_indices: list[int] = Field(default_factory=list)
    rationale: str = Field(default="")

    @field_validator("selected_indices", mode="before")
    @classmethod
    def _validate_indices(cls, v) -> list[int]:
        from config import RERANKER_TOP_K
        if not isinstance(v, list):
            return []
        cleaned: list[int] = []
        seen: set[int] = set()
        for item in v:
            try:
                idx = int(item)
            except (TypeError, ValueError):
                continue
            if idx >= 0 and idx not in seen:
                seen.add(idx)
                cleaned.append(idx)
        return cleaned[:RERANKER_TOP_K]


class SkillStatus:
    DIRECT  = "Direct Match"
    PARTIAL = "Partial/Related Match"
    GAP     = "True Gap"


class SkillResult(BaseModel):
    skill:         str
    priority:      str
    status:        str
    matched_skill: str | None = None
    similarity:    float      = 0.0
    description:   str        = ""
