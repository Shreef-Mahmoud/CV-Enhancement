from __future__ import annotations

from collections import defaultdict

from schemas import JDSkillsResponse, SkillResult, SkillStatus
from skill_normalizer import canonicalize

def build_ats_block(patched_ats:           dict,llm_matched_required:  list[str],llm_missing_required:  list[str],) -> str:
    score    = patched_ats["ats_score"]
    verdict  = patched_ats["verdict"]
    profile  = patched_ats.get("role_profile", "general").capitalize()
    semantic = patched_ats.get("semantic_alignment", 0)
    keyword  = patched_ats["keyword_fulfillment"]
    sections = ", ".join(patched_ats.get("identified_sections", []))

    matched_str = ", ".join(llm_matched_required) if llm_matched_required else "None detected"
    missing_str = ", ".join(llm_missing_required) if llm_missing_required else "None — great coverage!"

    if score > 70:
        recommendation = "✅  Strong candidate. Proceed to interview."
    elif score > 45:
        recommendation = "⚠️   Moderate match. Add the missing skills below to strengthen your resume."
    else:
        recommendation = "❌  Weak match. Resume needs significant realignment with this job description."

    SEP  = "─" * 56
    SEP2 = "═" * 56

    return("")

def build_full_report( jd_skills:       JDSkillsResponse,skill_results:   list[SkillResult],recommendations: list[dict],llm_matched:     list[str],llm_missing:     list[str],ats_block:       str = "",ats_score:       int = -1,) :
    required_gaps = [r for r in skill_results
                     if r.priority == "Required" and r.status == SkillStatus.GAP]
    bonus_gaps    = [r for r in skill_results
                     if r.priority == "Bonus"    and r.status == SkillStatus.GAP]
    partial       = [r for r in skill_results if r.status == SkillStatus.PARTIAL]
    direct        = [r for r in skill_results if r.status == SkillStatus.DIRECT]

    SEP  = "─" * 56
    SEP2 = "═" * 56
    lines: list[str] = []

    if ats_block:
        lines.append(ats_block)
        lines.append("")

    lines += [
        SEP2,
        "  SKILL GAP ANALYSIS REPORT",
        SEP2,
        f"  Required skills in JD  : {len(jd_skills.required)}",
        f"  Bonus skills in JD     : {len(jd_skills.bonus)}",
        f"  Direct matches         : {len(direct)}",
        f"  Partial matches        : {len(partial)}",
        f"  Required gaps          : {len(required_gaps)}",
        f"  Bonus gaps             : {len(bonus_gaps)}",
        "",
    ]

    lines += [SEP, f"  ✅  SKILLS FOUND  ({len(llm_matched)})", SEP]
    if llm_matched:
        for i, s in enumerate(llm_matched, 1):
            lines.append(f"  {i:>2}. {canonicalize(s)}")
    else:
        lines.append("  (none confirmed by LLM)")
    lines.append("")

    lines += [SEP, f"  ❌  REQUIRED SKILLS YOU ARE MISSING  ({len(required_gaps)})", SEP]
    if required_gaps:
        for i, r in enumerate(required_gaps, 1):
            lines.append(f"  {i:>2}. {r.skill}")
    else:
        lines.append("  ✅  All required skills are covered!")
    lines.append("")

    lines += [SEP, f"  ⚠️   BONUS SKILLS YOU ARE MISSING  ({len(bonus_gaps)})", SEP]
    if bonus_gaps:
        for i, r in enumerate(bonus_gaps, 1):
            lines.append(f"  {i:>2}. {r.skill}")
    else:
        lines.append("  ✅  All bonus skills are covered!")
    lines.append("")

    if partial:
        lines += [SEP, f"  🔶  SKILLS TO DEEPEN  ({len(partial)})", SEP]
        for r in partial:
            tag = "REQ" if r.priority == "Required" else "BON"
            lines.append(
                f"  [{tag}] {r.skill}"
                f"  ←  you have: {r.matched_skill}"
            )
        lines.append("")

    if recommendations:
        lines += [SEP, f"  📚  COURSE RECOMMENDATIONS  ({len(recommendations)} courses)", SEP]
        by_skill: dict = defaultdict(list)
        for rec in recommendations:
            by_skill[rec["Missing Skill"]].append(rec)

        for skill, courses in by_skill.items():
            lines.append(f"\n  Skill: {skill}")
            lines.append(
                f"  Status: {courses[0]['Skill Status']}  |  Priority: {courses[0]['Priority']}"
            )
            for c in courses:
                url = c.get("URL", "")
                lines.append(
                    f"    • [{c['Platform']}]  {c['Recommended Course']}"
                    f"  (score={c['Semantic Score']:.2f})"
                )
                if url and url not in ("nan", ""):
                    lines.append(f"      🔗  {url}")
        lines.append("")
    else:
        lines += [SEP, "  📚  No course recommendations could be generated.", ""]

    lines.append(SEP2)

    if ats_score >= 0:
        lines.append(f"ATS_SCORE:{ats_score}")

    return "\n".join(lines)
