from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

PRACTICAL_BUFFER_MULTIPLIER = 1.2  

PLATFORM_AVG_HOURS: dict[str, float] = {
    "Udemy":    12.0,
    "Coursera": 20.0,
    "DataCamp": 8.0,
    "edX":      24.0,
    "LinkedIn": 6.0,
}
DEFAULT_COURSE_HOURS = 12.0          


DEPENDENCY_MAP: dict[str, list[str]] = {
    "Docker":      ["Python"],
    "Kubernetes":  ["Docker"],
    "AWS ECS":     ["Docker", "Amazon Web Services"],
    "AWS EKS":     ["Docker", "Kubernetes", "Amazon Web Services"],
    "AWS Lambda":  ["Amazon Web Services"],
    "AWS RDS":     ["PostgreSQL", "Amazon Web Services"],
    "AWS CloudFormation": ["Amazon Web Services"],
    "Terraform":   ["Amazon Web Services"],
    "Pulumi":      ["Amazon Web Services"],
    "Celery Task Queue": ["Python", "Redis In-Memory Database"],
    "Apache Kafka":      ["Python", "Celery Task Queue"],
    "Spring Boot": ["Java"],
    "FastAPI":     ["Python"],
    "Django":      ["Python"],
    "Apache Airflow": ["Python", "Docker"],
    "GraphQL API": ["REST"],
    "TypeScript":  ["JavaScript"],
    "React":       ["JavaScript"],
    "Grafana":     ["Prometheus"],
    "Microservices Architecture": ["Docker"],
    "Event-Driven Architecture":  ["Microservices Architecture"],
}

PHASE_MAP: dict[str, int] = {
    "Python":        1,
    "Java":          1,
    "JavaScript":    1,
    "TypeScript":    1,
    "SQL":           1,
    "PostgreSQL":    1,
    "Redis":         1,
    "Git":           1,
    "Linux":         1,
    "React":         2,
    "Spring Boot":   2,
    "FastAPI":       2,
    "Django":        2,
    "Docker":        2,
    "Kubernetes":    2,  
    "ECS":           2,
    "EKS":           2,
    "GraphQL":       2,
    "CI/CD":         2,
    "GitHub Actions":2,
    "Jenkins":       2,
    "Celery":        2,
    "Microservices": 2,
    "Event-Driven":  2,
    "PyTorch":       2,
    "TensorFlow":    2,
    "MLflow":        2,
    "DVC":           2,
    "Apache Spark":  2,
    "Spark":         2,
    "Apache Kafka":  2,
    "Kafka":         2,
    "Apache Airflow":2,
    "Airflow":       2,
    "dbt":           2,
    "Elasticsearch": 2,
    "Amazon Web Services": 3,
    "AWS":           3,
    "Terraform":     3,
    "Pulumi":        3,
    "Prometheus":    3,
    "Grafana":       3,
    "CloudFormation":3,
    "Lambda":        3,
}

PHASE_LABELS = {
    1: "Phase 1 — Foundations",
    2: "Phase 2 — Core Stack",
    3: "Phase 3 — Advanced / Cloud",
}

SEMANTIC_BOOST_PER_SKILL = 0.04


@dataclass
class CourseEntry:
    name:        str
    platform:    str
    url:         str
    hours:       float = 0.0          

    def effective_hours(self) -> float:
        if self.hours > 0:
            return self.hours
        return PLATFORM_AVG_HOURS.get(self.platform, DEFAULT_COURSE_HOURS)


@dataclass
class SkillNode:
    skill:         str
    priority:      str                 
    status:        str               
    courses:       list[CourseEntry]
    phase:         int   = 0           
    prerequisites: list[str] = field(default_factory=list)

    def primary_course_hours(self) -> float:
        if not self.courses:
            return DEFAULT_COURSE_HOURS
        return self.courses[0].effective_hours()

    def total_course_hours(self) -> float:
        return self.primary_course_hours()

    def buffered_hours(self) -> float:
        return math.ceil(self.primary_course_hours() * PRACTICAL_BUFFER_MULTIPLIER)

    def weeks_to_complete(self, study_hours_per_week: float) -> float:
        if study_hours_per_week <= 0:
            return float("inf")
        return self.buffered_hours() / study_hours_per_week


@dataclass
class PhaseBlock:
    phase:  int
    label:  str
    skills: list[SkillNode] = field(default_factory=list)

    def total_buffered_hours(self) -> float:
        return sum(s.buffered_hours() for s in self.skills)

    def weeks_to_complete(self, study_hours_per_week: float) -> float:
        if study_hours_per_week <= 0:
            return float("inf")
        return self.total_buffered_hours() / study_hours_per_week


@dataclass
class CareerRoadmap:
    phases:              list[PhaseBlock]
    total_buffered_hours: float
    total_weeks:         float
    study_hours_per_week: float


@dataclass
class SimulatedScore:
    original_ats:      float
    original_semantic: float
    original_keyword:  float
    simulated_ats:     float
    simulated_semantic: float
    simulated_keyword: float   
    skills_acquired:   int


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════

def _phase_for_skill(skill: str) -> int:
    skill_upper = skill.upper()
    for fragment, phase in PHASE_MAP.items():
        if fragment.upper() in skill_upper:
            return phase
    return 2  


def _prerequisites_for_skill(skill: str) -> list[str]:
    skill_upper = skill.upper()
    seen: list[str] = []
    for dep_fragment, req_fragments in DEPENDENCY_MAP.items():
        if dep_fragment.upper() in skill_upper:
            for frag in req_fragments:
                if frag not in seen:
                    seen.append(frag)
    return seen


def _course_from_dict(d: dict) -> CourseEntry:
    return CourseEntry(
        name=d.get("Recommended Course") or d.get("Course Name") or "Unnamed Course",
        platform=d.get("Platform", "Unknown"),
        url=d.get("URL") or d.get("Link") or "",
        hours=float(
            d.get("Estimated Hours") or d.get("hours") or d.get("Hours") or 0
        ),
    )


def _group_courses_by_skill(recommendations: list[dict]) -> dict[str, list[CourseEntry]]:
    grouped: dict[str, list[CourseEntry]] = {}
    for row in recommendations:
        skill = row.get("Missing Skill") or row.get("skill") or ""
        if not skill:
            continue
        entry = _course_from_dict(row)
        grouped.setdefault(skill, [])
        if len(grouped[skill]) < 3:  
            grouped[skill].append(entry)
    return grouped


def _match_courses_for_skill(skill: str, course_map: dict[str, list[CourseEntry]]) -> list[CourseEntry]:
    if skill in course_map:
        return course_map[skill]

    skill_upper = skill.upper()

    for key, courses in course_map.items():
        key_upper = key.upper()
        if skill_upper in key_upper or key_upper in skill_upper:
            return courses

    _GENERIC = {
        "DATABASE", "SERVICE", "TOOL", "LANGUAGE", "IN-MEMORY", "RELATIONAL",
        "CONTAINER", "ORCHESTRATION", "SERVERLESS", "FUNCTIONS", "ENGINEERING",
        "ANALYTICS", "SEARCH", "MANAGEMENT", "PLATFORM", "FRAMEWORK",
    }
    skill_words = {w for w in skill_upper.split() if len(w) > 3 and w not in _GENERIC}
    if not skill_words:
        return []

    min_overlap = 1 if len(skill_words) == 1 else 2
    for key, courses in course_map.items():
        key_words = {w for w in key.upper().split() if len(w) > 3 and w not in _GENERIC}
        if len(skill_words & key_words) >= min_overlap:
            return courses

    return []


class RoadmapGenerator:

    def __init__(self,skill_results:        list[dict],recommendations:      list[dict],ats_results:          dict,study_hours_per_week: float = 10.0,) -> None:
        self.skill_results        = skill_results
        self.recommendations      = recommendations
        self.ats_results          = ats_results
        self.study_hours_per_week = max(study_hours_per_week, 0.5)

        self._roadmap: Optional[CareerRoadmap] = None
        self._nodes:   list[SkillNode]         = []


    def _build_nodes(self) -> list[SkillNode]:
        course_map = _group_courses_by_skill(self.recommendations)

        seen: dict[str, SkillNode] = {}
        for row in self.skill_results:
            skill    = row.get("Missing Skill") or row.get("skill") or ""
            priority = row.get("Priority", "Required")
            status   = row.get("Skill Status") or row.get("status", "gap")
            if not skill or skill in seen:
                continue

            status_lower = str(status).lower()
            is_gap     = "gap" in status_lower
            is_partial = "partial" in status_lower
            if not (is_gap or is_partial):
                continue
            status_lower = "gap" if (is_gap and not is_partial) else "partial"

            courses = _match_courses_for_skill(skill, course_map)
            node = SkillNode(
                skill=skill,
                priority=priority,
                status=status_lower,
                courses=courses,
                phase=_phase_for_skill(skill),
                prerequisites=_prerequisites_for_skill(skill),
            )
            seen[skill] = node

        return list(seen.values())

    def _sort_nodes(self, nodes: list[SkillNode]) -> list[SkillNode]:
        def _find_node(fragment: str) -> Optional[SkillNode]:
            frag_upper = fragment.upper()
            for n in nodes:
                if frag_upper in n.skill.upper() or n.skill.upper() in frag_upper:
                    return n
            return None

        changed = True
        while changed:
            changed = False
            for node in nodes:
                for prereq_frag in node.prerequisites:
                    prereq_node = _find_node(prereq_frag)
                    if prereq_node is None:
                        continue
                    required_phase = prereq_node.phase + 1
                    if node.phase < required_phase:
                        node.phase = required_phase
                        changed = True 

        priority_key = {"Required": 0, "Bonus": 1}
        return sorted(
            nodes,
            key=lambda n: (
                n.phase,
                priority_key.get(n.priority, 2),
                n.skill,
            ),
        )

    def _build_phases(self, sorted_nodes: list[SkillNode]) -> list[PhaseBlock]:
        phase_dict: dict[int, PhaseBlock] = {}
        for node in sorted_nodes:
            p = node.phase
            if p not in phase_dict:
                phase_dict[p] = PhaseBlock(
                    phase=p,
                    label=PHASE_LABELS.get(p, f"Phase {p}"),
                )
            phase_dict[p].skills.append(node)
        return [phase_dict[k] for k in sorted(phase_dict)]

    def build(self) -> CareerRoadmap:
        nodes        = self._build_nodes()
        sorted_nodes = self._sort_nodes(nodes)
        phases       = self._build_phases(sorted_nodes)

        total_buffered = sum(p.total_buffered_hours() for p in phases)
        total_weeks    = (
            total_buffered / self.study_hours_per_week
            if self.study_hours_per_week > 0
            else float("inf")
        )

        self._nodes   = sorted_nodes
        self._roadmap = CareerRoadmap(
            phases=phases,
            total_buffered_hours=total_buffered,
            total_weeks=total_weeks,
            study_hours_per_week=self.study_hours_per_week,
        )
        return self._roadmap

    def simulate_ats_score(self) -> SimulatedScore:
        if self._roadmap is None:
            self.build()

        orig_semantic = self.ats_results.get("semantic_alignment", 0) / 100
        orig_keyword  = self.ats_results.get("keyword_fulfillment", 0) / 100
        orig_ats      = self.ats_results.get("ats_score", 0)

        required_gaps = [
            n for n in self._nodes
            if n.priority == "Required" and ("gap" in n.status or "partial" in n.status)
        ]
        n_skills = len(required_gaps)

        sim_semantic = min(1.0, orig_semantic + n_skills * SEMANTIC_BOOST_PER_SKILL)
        sim_keyword  = 1.0
        sim_ats      = round((0.4 * sim_semantic + 0.6 * sim_keyword) * 100)

        return SimulatedScore(
            original_ats=orig_ats,
            original_semantic=round(orig_semantic * 100, 1),
            original_keyword=round(orig_keyword * 100, 1),
            simulated_ats=sim_ats,
            simulated_semantic=round(sim_semantic * 100, 1),
            simulated_keyword=100.0,
            skills_acquired=n_skills,
        )

    def print_roadmap(self) -> None:
        if self._roadmap is None:
            self.build()

        roadmap  = self._roadmap
        sim      = self.simulate_ats_score()

        _hr  = lambda ch="═", w=72: print(ch * w)
        _sep = lambda: print("─" * 72)

        _hr()
        print("  🗺   COURSE-BASED CAREER ROADMAP")
        print(f"  Study pace : {roadmap.study_hours_per_week:.0f} h / week")
        print(f"  Total ETA  : {math.ceil(roadmap.total_weeks)} weeks  "
              f"({roadmap.total_buffered_hours:.0f} h incl. 20 % practice buffer)")
        _hr()

        print()
        print("  📊  ATS SCORE SIMULATION")
        _sep()
        _score_bar = lambda v: "█" * int(v // 5) + "░" * (20 - int(v // 5))
        print(f"  Current   ATS : {sim.original_ats:5.1f}%  [{_score_bar(sim.original_ats)}]")
        print(f"  Projected ATS : {sim.simulated_ats:5.1f}%  [{_score_bar(sim.simulated_ats)}]")
        print(f"  Keyword Match  : {sim.original_keyword:.0f}% → 100%  "
              f"(+{100 - sim.original_keyword:.0f} pp)")
        print(f"  Semantic Align : {sim.original_semantic:.1f}% → "
              f"{sim.simulated_semantic:.1f}%  "
              f"(+{sim.simulated_semantic - sim.original_semantic:.1f} pp, "
              f"{sim.skills_acquired} skills × {SEMANTIC_BOOST_PER_SKILL*100:.0f}%)")
        print()

        running_semantic = sim.original_semantic
        running_keyword  = sim.original_keyword
        required_total   = len([n for n in self._nodes
                                 if n.priority == "Required"
                                 and ("gap" in n.status or "partial" in n.status)])
        acquired_so_far  = 0
        cumulative_weeks = 0.0

        for phase in roadmap.phases:
            _hr("═")
            print(f"  {phase.label.upper()}")
            print(f"  Phase duration : "
                  f"{math.ceil(phase.weeks_to_complete(roadmap.study_hours_per_week))} weeks  "
                  f"({phase.total_buffered_hours():.0f} h)")
            _hr("═")

            for node in phase.skills:
                skill_weeks = node.weeks_to_complete(roadmap.study_hours_per_week)
                cumulative_weeks += skill_weeks
                if node.priority == "Required" and ("gap" in node.status or "partial" in node.status):
                    acquired_so_far  += 1
                    running_semantic  = min(100.0,
                        running_semantic + SEMANTIC_BOOST_PER_SKILL * 100)
                    running_keyword   = min(100.0,
                        running_keyword + (100 - sim.original_keyword) /
                        max(required_total, 1))
                    milestone_ats = round(0.4 * running_semantic / 100
                                          + 0.6 * running_keyword / 100, 4) * 100
                    milestone_str = f"~{milestone_ats:.1f}%"
                else:
                    milestone_str = "N/A (bonus skill)"

                priority_tag = "🔴 Required" if node.priority == "Required" else "🟡 Bonus"
                if node.status == "gap":
                    status_tag   = "❌ MISSING"
                    status_label = "You are missing this skill entirely"
                else:
                    status_tag   = "🔶 TO DEEPEN"
                    status_label = "You have a related skill — deepen this area"

                print()
                print(f"  ▸ {node.skill}")
                print(f"    Priority : {priority_tag}  |  Status : {status_tag}  "
                      f"|  Phase {node.phase}")
                print(f"    ℹ  {status_label}")
                if node.prerequisites:
                    unique_prereqs = []
                    for p in node.prerequisites:
                        p_clean = p.strip()
                        if p_clean and p_clean not in unique_prereqs:
                            unique_prereqs.append(p_clean)
                    print(f"    Prereqs  : {', '.join(unique_prereqs)}")
                print(f"    ⏱  Est. time : {node.buffered_hours():.0f} h  "
                      f"({math.ceil(skill_weeks)} weeks)  "
                      f"[cumulative: {math.ceil(cumulative_weeks)} wk]")
                print(f"    📈 ATS after this milestone : {milestone_str}")

                if not node.courses:
                    print("    ⚠  No courses found for this skill.")
                else:
                    course = node.courses[0]
                    hrs = course.effective_hours()
                    hrs_label = f"~{hrs:.0f} h" + ("" if course.hours > 0 else " (platform avg)")
                    url = course.url or "URL not available"
                    print(f"    📚 Recommended Course:")
                    print(f"       [{course.platform}]  {course.name}")
                    print(f"       {hrs_label}  |  {url}")

                _sep()

        req_gaps    = [n for n in self._nodes if n.priority == "Required" and n.status == "gap"]
        req_deepen  = [n for n in self._nodes if n.priority == "Required" and n.status == "partial"]
        bon_gaps    = [n for n in self._nodes if n.priority == "Bonus"    and n.status == "gap"]
        bon_deepen  = [n for n in self._nodes if n.priority == "Bonus"    and n.status == "partial"]

        _hr()
        print()
        print("  ✅  ROADMAP SUMMARY")
        _sep()
        print(f"  Total items in roadmap     : {len(self._nodes)}")
        print(f"  ❌ Required skills missing : {len(req_gaps)}")
        print(f"  🔶 Required skills to deepen : {len(req_deepen)}")
        print(f"  🟡 Bonus skills missing    : {len(bon_gaps)}")
        print(f"  🟡 Bonus skills to deepen  : {len(bon_deepen)}")
        print(f"  Study pace                 : {roadmap.study_hours_per_week:.0f} h / week")
        print(f"  Total hours (incl. buffer) : {roadmap.total_buffered_hours:.0f} h")
        print(f"  Estimated completion       : {math.ceil(roadmap.total_weeks)} weeks  "
              f"≈ {math.ceil(roadmap.total_weeks / 4.3):.0f} months")
        print()
        print(f"  ATS : {sim.original_ats:.1f}%  →  {sim.simulated_ats:.1f}%  "
              f"(+{sim.simulated_ats - sim.original_ats:.1f} pp projected gain)")
        print()
        _hr()


def build_roadmap(skill_results:        list[dict],recommendations:      list[dict],ats_results:          dict,study_hours_per_week: float = 10.0,print_output:         bool  = True,) -> tuple[CareerRoadmap, SimulatedScore]:
    gen     = RoadmapGenerator(skill_results, recommendations, ats_results,
                               study_hours_per_week)
    roadmap = gen.build()
    sim     = gen.simulate_ats_score()
    if print_output:
        gen.print_roadmap()
    return roadmap, sim