from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Type, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel

from config import (
    GROQ_API_KEY,
    LLM_MODEL,
    LLM_MAX_RETRIES,
    LLM_RETRY_DELAY,
    RERANKER_TOP_K,
)

T = TypeVar("T", bound=BaseModel)

_async_client: AsyncOpenAI | None = None


def get_async_client() -> AsyncOpenAI:
    global _async_client
    if _async_client is None:
        key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise EnvironmentError("Set GROQ_API_KEY in config.py or as an environment variable.")
        _async_client = AsyncOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=key,
        )
    return _async_client


def _clean_parse(raw: str) -> Any:
    raw = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    for sc, ec in [('{', '}'), ('[', ']')]:
        s = raw.find(sc)
        e = raw.rfind(ec)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(raw[s:e + 1])
            except json.JSONDecodeError:
                pass
    raise json.JSONDecodeError("All parse strategies failed", raw, 0)


async def call_llm_async(system: str,user:   str,schema: Type[T],label:  str = "",) -> T:
    client = get_async_client()
    delay  = LLM_RETRY_DELAY
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            resp = await client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                max_tokens=2048,
                temperature=0.0,
            )
            raw = resp.choices[0].message.content or ""
            return schema.model_validate(_clean_parse(raw))
        except Exception:
            if attempt < LLM_MAX_RETRIES:
                await asyncio.sleep(delay)
                delay *= 2
    return schema() 

JD_SYSTEM = """
You are a precise job-requirements parser. Extract every distinct skill,
tool, platform, certification, or competency demanded by the job description
and classify each as REQUIRED or BONUS. The job may be technical (software
engineering, data, DevOps) OR non-technical (HR, marketing, sales, finance,
operations, design, etc.) — extract whatever this specific JD actually asks
for.

CLASSIFICATION RULES:
- "required" -> under headings "Must Have", "Required", "Responsibilities",
  "What We Are Looking For", "Main Focus", or phrased as "proficiency",
  "strong expertise", "hands-on experience", "you will", "we need".
- "bonus"    -> under "Nice to Have", "Bonus", "Preferred", or phrased as
  "familiarity", "knowledge of", "exposure to", "is a plus".
- When ambiguous, prefer "required".

PROSE-FORMAT JDs: Many JDs are written as paragraphs, not bullet lists.
Extract skills from ALL prose, even if buried in sentences like "we need
someone with strong .NET experience" or "you will work with Entity Framework".
Do not skip skills just because they appear mid-sentence.

CANONICAL NAMING -- use EXACTLY these strings for these items:
  Java               -> "Java Programming Language"
  C# / .NET / .NET Core / .NET Framework -> ".NET Core / .NET Framework"
  Spring Boot        -> "Spring Boot"
  Python             -> "Python Programming Language"
  React              -> "React"
  TypeScript         -> "TypeScript"
  Docker             -> "Docker Containerization"
  Kubernetes / K8s   -> "Kubernetes Container Orchestration"
  AWS (generic)      -> "Amazon Web Services (AWS)"
  EKS / AWS EKS      -> "AWS EKS (Elastic Kubernetes Service)"
  ECS / AWS ECS      -> "AWS ECS (Elastic Container Service)"
  Lambda / AWS Lambda-> "AWS Lambda (Serverless Functions)"
  CloudFormation     -> "AWS CloudFormation"
  RDS / AWS RDS      -> "AWS RDS (Relational Database Service)"
  PostgreSQL         -> "PostgreSQL Relational Database"
  Redis              -> "Redis In-Memory Database"
  Microservices      -> "Microservices Architecture"
  Event-driven       -> "Event-Driven Architecture"
  GitHub Actions     -> "GitHub Actions CI/CD"
  Jenkins            -> "Jenkins CI/CD"
  Terraform          -> "Terraform Infrastructure as Code"
  GraphQL            -> "GraphQL API"
  Prometheus         -> "Prometheus"
  Grafana            -> "Grafana"
  Entity Framework   -> "Entity Framework"
  SQL Server / MSSQL / MS SQL -> "SQL Server"
  MySQL                      -> "MySQL"
  MariaDB                    -> "MariaDB"
  OAuth / OAuth2     -> "OAuth2 Authentication"
  SAML               -> "SAML Authentication"
  Auth0              -> "Auth0"
  Keycloak           -> "Keycloak"
  Maven              -> "Maven"
  Gradle             -> "Gradle"
  Camunda / BPMN / workflow engine / form builder / report builder -> "BPMN / Workflow Engine"
  IIS                -> "IIS (Internet Information Services)"
  Elasticsearch / ELK-> "Elasticsearch / ELK Stack"

For any skill NOT in the canonical table, use its clear standard name as
commonly written — e.g. "REST API design", "SQL query optimization",
"stakeholder management", "Power BI".

STRICT RULES:
- No duplicates. No years-of-experience entries.
- Generic soft-skill filler ("team player", "fast learner", "good communicator")
  → exclude. But named methodologies, frameworks, tools, and certifications
  (e.g. "Scrum", "OKR framework", "SHRM-CP", "Maven") → include.
- Architectural mindset descriptors are NOT extractable skills — exclude:
  "systems thinking", "modular thinking", "problem solving", "analytical thinking",
  "attention to detail", "ownership mindset", "growth mindset", "critical thinking",
  "you consider operability", "long term maintenance", "simplification".
  These describe a working style, not a tool or competency that can be learned
  from a course or verified on a resume.
- Never emit bare acronyms for items in the canonical table above.
- Return ONLY valid JSON, no prose, no markdown fences.

{
  "required": ["skill name", ...],
  "bonus":    ["skill name", ...]
}
""".strip()


GAP_SYSTEM = """
You are a strict resume gap analyst for professional roles across ANY field —
software engineering, data, HR, marketing, finance, operations, and beyond.
Your job is to act as a NOISE FILTER and SOURCE-OF-TRUTH verifier.

You will receive:
  1. RAW RESUME TEXT — the candidate's full resume as plain text.
  2. REQUIRED SKILLS — skills demanded by the job (may be technical OR
     non-technical — treat both with equal rigor).
  3. POTENTIAL KEYWORDS — raw tokens my keyword-matcher found in the resume.

TECHNOLOGY EQUIVALENCE TABLE — treat these as direct matches:
  "Camunda" on resume  ↔  "BPMN / Workflow Engine" in JD
  "Quartz" on resume  ↔  "job scheduler" / "scheduling" in JD
  "workflow engine" in JD  →  check resume for Camunda, Quartz, Activiti, Zeebe
  "C#" or ".NET" on resume  ↔  ".NET Core / .NET Framework" in JD
  "Auth0" or "Keycloak" on resume  ↔  "OAuth2 Authentication" in JD
  "Auth0" on resume  ↔  "Auth0" in JD
  "Keycloak" on resume  ↔  "Keycloak" in JD
  "Camunda" on resume  ↔  "BPMN / Workflow Engine" in JD
  "Quartz" on resume  ↔  "job scheduler" / "scheduling" in JD
  "GitHub Actions" or "GitLab CI" on resume  ↔  "CI/CD" in JD
  "MSSQL" or "SQL Server" on resume  ↔  "SQL Server" in JD
  "MySQL" or "PostgreSQL" on resume  ↔  "SQL" in JD
  "Elasticsearch" or "ELK" on resume  ↔  "Elasticsearch / ELK Stack" in JD
  "Grafana" on resume  ↔  "Grafana" in JD
  "unittest" or "pytest" or "Cypress" on resume  ↔  "automated testing" in JD
  Spring Boot projects always imply Maven unless Gradle is explicitly stated.

YOUR TASKS:
──────────────────────────────────────────────────────────────────────────────
TASK A — Verify "Potential Keywords" against the resume.
  For each item in POTENTIAL_KEYWORDS, decide:
  • KEEP   → genuine skill, tool, platform, certification, or competency
             clearly used/possessed in ANY field.
  • REMOVE → any of the following:
               - Company/product name used only as employer, not as a skill
                 (e.g. "Stripe" as a company, "Enspct", "PayPal").
               - Generic soft-skill filler with no concrete competency behind it
                 ("team player", "fast learner", "hard worker").
               - Partial name fragment with no real skill mapping.
               - Education entry (university name, degree, GPA).
  Only KEPT items count as "matched" skills.

TASK B — Check every skill in REQUIRED SKILLS.
  For each skill:
  • MATCHED → candidate clearly possesses it via direct evidence, unambiguous
    wording, a specific tool/framework/project, OR via the equivalence table
    above. This applies equally to technical and non-technical skills.
  • MISSING → skill is absent, or only present via company name, hedged
    language ("basic", "some exposure", "familiar with"), or education-only
    listing.

ADDITIONAL RULES:
  • Apply the TECHNOLOGY EQUIVALENCE TABLE — if resume says "C#" and JD
    requires ".NET Core / .NET Framework", that is a MATCH, not a gap.
  • "Basic", "familiar", "some experience", "exposure to" → GAP.
  • Skills only in education course listing → GAP (unless also in experience).
  • Copy skill names EXACTLY from the REQUIRED SKILLS list.
  • A skill in POTENTIAL_KEYWORDS but flagged as noise → GAP.
  • Named methodologies/frameworks/certifications are real skills when the
    resume shows concrete use — do not discard as soft skills.

OUTPUT FORMAT — return ONLY valid JSON, no prose, no markdown:
{
  "matched": ["exact skill name from REQUIRED SKILLS list", ...],
  "missing": ["exact skill name from REQUIRED SKILLS list", ...]
}

Every skill from REQUIRED SKILLS must appear in exactly one of the two lists.
""".strip()


RERANKER_SYSTEM = """
You are a Senior Technical Recruiter and Learning & Development advisor with
deep expertise in engineering career paths. Your task is to review a shortlist
of online courses retrieved for a specific skill gap and select the BEST {top_k}
courses for THIS particular candidate applying to THIS particular role.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SELECTION CRITERIA (apply in this order of priority)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. CONTEXTUAL FIT
   Match the course focus to what the job description actually demands.
   • If the JD emphasises Cloud-Native (EKS, Lambda, Kubernetes), prefer
     courses that teach AWS-specific or Kubernetes-specific content over
     generic "Intro to Cloud" courses.
   • If the JD requires a specific framework (e.g. Spring Boot), prefer
     courses on that framework rather than general Java courses.

2. REDUNDANCY AVOIDANCE
   Maximise the coverage of distinct sub-topics.
   • If the top-10 contains 2+ courses with nearly identical titles
     (e.g. "Intro to SQL", "SQL for Beginners", "SQL Fundamentals"),
     select AT MOST ONE of them and use the remaining slot(s) for courses
     covering complementary sub-topics (e.g. "SQL Performance Tuning",
     "Advanced PostgreSQL", "NoSQL vs SQL").
   • Prefer breadth over repetition.

3. LEVEL APPROPRIATENESS
   Infer the candidate's experience level from the resume and select
   courses that are challenging but achievable.
   • Junior (0–2 yrs) → prefer foundational to intermediate courses.
   • Mid-level (2–5 yrs) → prefer intermediate to advanced courses.
   • Senior (5+ yrs) → prefer advanced and specialised courses.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Return ONLY valid JSON with no prose or markdown fences:
{{
  "selected_indices": [<0-based int>, ...],
  "rationale": "<one sentence>"
}}

Rules:
• selected_indices must contain exactly {top_k} values (or fewer if the
  candidate list has fewer entries).
• Indices are 0-based (first course = index 0).
• Never output an index that is out of range for the provided list.
• No duplicates in selected_indices.
""".strip()