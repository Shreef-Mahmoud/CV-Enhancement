from __future__ import annotations

import math
import os
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

try:
    from career_roadmap import (
        PLATFORM_AVG_HOURS,
        PRACTICAL_BUFFER_MULTIPLIER,
        SEMANTIC_BOOST_PER_SKILL,
        CareerRoadmap,
        RoadmapGenerator,
        SimulatedScore,
    )
except ImportError:
    RoadmapGenerator = None  

class _P:
    NAVY        = colors.HexColor("#0D1B2A")   # page header / footer bg
    TEAL        = colors.HexColor("#1B9AAA")   # phase banners, accent lines
    TEAL_LIGHT  = colors.HexColor("#D6F0F3")   # phase banner background
    CORAL       = colors.HexColor("#E84855")   # required / gap badges
    AMBER       = colors.HexColor("#F4A261")   # bonus / partial badges
    GREEN       = colors.HexColor("#2EC4B6")   # ATS projected score
    SLATE       = colors.HexColor("#4A5568")   # body text
    SMOKE       = colors.HexColor("#F7FAFC")   # alternating row tint
    WHITE       = colors.white
    RULE        = colors.HexColor("#CBD5E0")   # hairline separators
    GOLD        = colors.HexColor("#F6C90E")   # star / highlight accent

def _build_styles() -> dict:
    base = getSampleStyleSheet()

    def _s(name, **kw) -> ParagraphStyle:
        return ParagraphStyle(name, **kw)

    return {
        "cover_title": _s(
            "cover_title",
            fontName="Helvetica-Bold",
            fontSize=30,
            textColor=_P.WHITE,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "cover_sub": _s(
            "cover_sub",
            fontName="Helvetica",
            fontSize=13,
            textColor=colors.HexColor("#A0AEC0"),
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "cover_meta": _s(
            "cover_meta",
            fontName="Helvetica",
            fontSize=10,
            textColor=colors.HexColor("#718096"),
            alignment=TA_CENTER,
        ),
        "section_heading": _s(
            "section_heading",
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=_P.WHITE,
            backColor=_P.TEAL,
            alignment=TA_LEFT,
            leftIndent=8,
            spaceAfter=0,
            spaceBefore=10,
            leading=20,
        ),
        "phase_label": _s(
            "phase_label",
            fontName="Helvetica-Bold",
            fontSize=13,
            textColor=_P.NAVY,
            backColor=_P.TEAL_LIGHT,
            alignment=TA_LEFT,
            leftIndent=10,
            spaceBefore=14,
            spaceAfter=4,
            leading=22,
        ),
        "skill_name": _s(
            "skill_name",
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=_P.NAVY,
            spaceBefore=6,
            spaceAfter=2,
        ),
        "body": _s(
            "body",
            fontName="Helvetica",
            fontSize=9,
            textColor=_P.SLATE,
            leading=13,
            spaceAfter=2,
        ),
        "body_bold": _s(
            "body_bold",
            fontName="Helvetica-Bold",
            fontSize=9,
            textColor=_P.SLATE,
            leading=13,
            spaceAfter=2,
        ),
        "course_name": _s(
            "course_name",
            fontName="Helvetica-Oblique",
            fontSize=9,
            textColor=_P.NAVY,
            leading=13,
            spaceAfter=1,
        ),
        "url": _s(
            "url",
            fontName="Helvetica",
            fontSize=8,
            textColor=_P.TEAL,
            leading=11,
            spaceAfter=3,
        ),
        "small_grey": _s(
            "small_grey",
            fontName="Helvetica",
            fontSize=8,
            textColor=colors.HexColor("#A0AEC0"),
            leading=11,
        ),
        "footer": _s(
            "footer",
            fontName="Helvetica",
            fontSize=8,
            textColor=colors.HexColor("#718096"),
            alignment=TA_CENTER,
        ),
        "summary_key": _s(
            "summary_key",
            fontName="Helvetica-Bold",
            fontSize=9,
            textColor=_P.SLATE,
        ),
        "summary_val": _s(
            "summary_val",
            fontName="Helvetica",
            fontSize=9,
            textColor=_P.SLATE,
        ),
        "ats_score_big": _s(
            "ats_score_big",
            fontName="Helvetica-Bold",
            fontSize=22,
            textColor=_P.TEAL,
            alignment=TA_CENTER,
        ),
        "ats_label": _s(
            "ats_label",
            fontName="Helvetica",
            fontSize=9,
            textColor=_P.SLATE,
            alignment=TA_CENTER,
        ),
    }


class _RoadmapCanvas:

    def __init__(self, candidate: str, job_title: str, total_pages_ref: list):
        self._candidate    = candidate
        self._job_title    = job_title
        self._total_ref    = total_pages_ref 

    def first_page(self, canvas, doc):
        canvas.saveState()
        w, h = A4

        canvas.setFillColor(_P.NAVY)
        canvas.rect(0, 0, w, h, fill=1, stroke=0)

        canvas.setFillColor(_P.TEAL)
        canvas.rect(0, h - 18 * mm, w, 5 * mm, fill=1, stroke=0)

        canvas.rect(0, 10 * mm, w, 3 * mm, fill=1, stroke=0)

        canvas.restoreState()

    def later_pages(self, canvas, doc):
        canvas.saveState()
        w, h = A4

        canvas.setFillColor(_P.NAVY)
        canvas.rect(0, h - 14 * mm, w, 14 * mm, fill=1, stroke=0)

        canvas.setFont("Helvetica-Bold", 9)
        canvas.setFillColor(_P.WHITE)
        canvas.drawString(14 * mm, h - 9 * mm, "CAREER ROADMAP")

        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor("#A0AEC0"))
        right_text = self._candidate or self._job_title or ""
        if right_text:
            canvas.drawRightString(w - 14 * mm, h - 9 * mm, right_text)

        canvas.setStrokeColor(_P.TEAL)
        canvas.setLineWidth(1.5)
        canvas.line(0, h - 14 * mm, w, h - 14 * mm)

        canvas.setStrokeColor(_P.RULE)
        canvas.setLineWidth(0.5)
        canvas.line(14 * mm, 12 * mm, w - 14 * mm, 12 * mm)

        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#718096"))
        canvas.drawString(14 * mm, 8 * mm,
                          f"Generated {datetime.now().strftime('%d %b %Y')}  |  "
                          "AI-Driven Resume Optimizer & Skill Gap Analyzer")
        canvas.drawRightString(w - 14 * mm, 8 * mm,
                               f"Page {doc.page}")

        canvas.restoreState()


def _score_bar_table(label: str, pct: float, color: colors.Color,styles: dict) -> Table:
    BAR_W = 90 * mm
    filled = BAR_W * (pct / 100)
    empty  = BAR_W - filled

    bar_data = [[
        Paragraph(f"<b>{label}</b>", styles["body_bold"]),
        Paragraph(f"<b>{pct:.0f}%</b>", styles["body_bold"]),
    ]]

    bar_tbl = Table(bar_data, colWidths=[100 * mm, 20 * mm])
    bar_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))

    track_data = [[""]]
    track = Table(track_data, colWidths=[BAR_W], rowHeights=[5 * mm])
    track.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), _P.RULE),
        ("LINEABOVE",     (0, 0), (-1, -1), 0, colors.white),
        ("LINEBELOW",     (0, 0), (-1, -1), 0, colors.white),
        ("ROUNDEDCORNERS", [3]),
    ]))

    fill_data  = [[""]]
    fill_table = Table(fill_data,
                       colWidths=[max(filled, 0.1)],
                       rowHeights=[5 * mm])
    fill_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), color),
        ("LINEABOVE",     (0, 0), (-1, -1), 0, colors.white),
        ("LINEBELOW",     (0, 0), (-1, -1), 0, colors.white),
    ]))

    wrapper = Table(
        [[bar_tbl], [track], [fill_table]],
        colWidths=[BAR_W + 30 * mm],
    )
    wrapper.setStyle(TableStyle([
        ("TOPPADDING",    (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
        ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
    ]))
    return wrapper


def _badge(text: str, bg: colors.Color, fg: colors.Color = _P.WHITE) -> Table:
    cell = Table(
        [[Paragraph(f"<b>{text}</b>",
                    ParagraphStyle("badge",
                                   fontName="Helvetica-Bold",
                                   fontSize=7.5,
                                   textColor=fg,
                                   leading=10))]],
        colWidths=[len(text) * 4.2 + 10],
        rowHeights=[13],
    )
    cell.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (0, 0), bg),
        ("TOPPADDING",    (0, 0), (0, 0), 2),
        ("BOTTOMPADDING", (0, 0), (0, 0), 2),
        ("LEFTPADDING",   (0, 0), (0, 0), 5),
        ("RIGHTPADDING",  (0, 0), (0, 0), 5),
        ("ROUNDEDCORNERS", [3]),
    ]))
    return cell


def _build_cover(
    styles: dict,
    sim: SimulatedScore,
    candidate: str,
    job_title: str,
    total_weeks: int,
    total_hours: float,
    study_pace: float,
) -> list:
    story = []
    s = styles

    story.append(Spacer(1, 52 * mm))

    story.append(Paragraph("CAREER ROADMAP", s["cover_title"]))
    story.append(Spacer(1, 3 * mm))

    if job_title:
        story.append(Paragraph(job_title, s["cover_sub"]))
    if candidate:
        story.append(Paragraph(candidate, s["cover_sub"]))

    story.append(Spacer(1, 10 * mm))

    ats_data = [
        [
            Paragraph(f"{sim.original_ats:.0f}%", s["ats_score_big"]),
            Paragraph("&#x2192;", ParagraphStyle(
                "arrow", fontName="Helvetica-Bold", fontSize=22,
                textColor=colors.HexColor("#4A5568"), alignment=TA_CENTER)),
            Paragraph(f"{sim.simulated_ats:.0f}%",
                      ParagraphStyle("ats_proj", fontName="Helvetica-Bold",
                                     fontSize=22, textColor=_P.GREEN,
                                     alignment=TA_CENTER)),
        ],
        [
            Paragraph("Current ATS", s["ats_label"]),
            Paragraph("", s["ats_label"]),
            Paragraph("Projected ATS", s["ats_label"]),
        ],
    ]
    ats_tbl = Table(ats_data, colWidths=[50 * mm, 20 * mm, 50 * mm])
    ats_tbl.setStyle(TableStyle([
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW",     (0, 0), (-1, 0), 0.5, colors.HexColor("#2D3748")),
    ]))
    story.append(ats_tbl)
    story.append(Spacer(1, 10 * mm))

    stats = [
        ["Total Hours", f"{total_hours:.0f} h"],
        ["Estimated Weeks", f"{total_weeks} wk"],
        ["Study Pace", f"{study_pace:.0f} h / wk"],
        ["Practice Buffer", "20%"],
    ]
    stats_tbl = Table(stats, colWidths=[45 * mm, 45 * mm])
    stats_tbl.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",      (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("TEXTCOLOR",     (0, 0), (-1, -1), colors.HexColor("#A0AEC0")),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1),
         [colors.HexColor("#1A2535"), colors.HexColor("#141D2B")]),
    ]))
    story.append(stats_tbl)
    story.append(Spacer(1, 14 * mm))

    story.append(Paragraph(
        f"Generated on {datetime.now().strftime('%d %B %Y')}",
        s["cover_meta"],
    ))
    story.append(Paragraph(
        "AI-Driven Resume Optimizer &amp; Skill Gap Analyzer",
        s["cover_meta"],
    ))

    story.append(PageBreak())
    return story


def _build_ats_page(styles: dict, sim: SimulatedScore) -> list:
    story = []
    s = styles

    story.append(Paragraph("ATS SCORE SIMULATION", s["section_heading"]))
    story.append(Spacer(1, 5 * mm))

    score_data = [[
        Table(
            [[Paragraph(f"{sim.original_ats:.0f}%",
                        ParagraphStyle("ats_curr", fontName="Helvetica-Bold",
                                       fontSize=28, textColor=_P.CORAL,
                                       alignment=TA_CENTER))],
             [Paragraph("CURRENT ATS SCORE",
                        ParagraphStyle("ats_cl", fontName="Helvetica",
                                       fontSize=8, textColor=_P.SLATE,
                                       alignment=TA_CENTER))]],
            colWidths=[70 * mm],
        ),
        Table(
            [[Paragraph(f"{sim.simulated_ats:.0f}%",
                        ParagraphStyle("ats_proj2", fontName="Helvetica-Bold",
                                       fontSize=28, textColor=_P.GREEN,
                                       alignment=TA_CENTER))],
             [Paragraph("PROJECTED ATS SCORE",
                        ParagraphStyle("ats_pl", fontName="Helvetica",
                                       fontSize=8, textColor=_P.SLATE,
                                       alignment=TA_CENTER))]],
            colWidths=[70 * mm],
        ),
        Table(
            [[Paragraph(
                f"+{sim.simulated_ats - sim.original_ats:.0f} pp",
                ParagraphStyle("ats_gain", fontName="Helvetica-Bold",
                               fontSize=22, textColor=_P.TEAL,
                               alignment=TA_CENTER))],
             [Paragraph("PROJECTED GAIN",
                        ParagraphStyle("ats_gl", fontName="Helvetica",
                                       fontSize=8, textColor=_P.SLATE,
                                       alignment=TA_CENTER))]],
            colWidths=[48 * mm],
        ),
    ]]

    score_outer = Table(score_data, colWidths=[70 * mm, 70 * mm, 48 * mm])
    score_outer.setStyle(TableStyle([
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("BOX",           (0, 0), (0, 0), 0.5, _P.RULE),
        ("BOX",           (1, 0), (1, 0), 0.5, _P.RULE),
        ("BOX",           (2, 0), (2, 0), 0.5, _P.RULE),
        ("BACKGROUND",    (0, 0), (0, 0), colors.HexColor("#FFF5F5")),
        ("BACKGROUND",    (1, 0), (1, 0), colors.HexColor("#F0FFF4")),
        ("BACKGROUND",    (2, 0), (2, 0), _P.TEAL_LIGHT),
    ]))
    story.append(score_outer)
    story.append(Spacer(1, 6 * mm))

    metrics = [
        ["Metric", "Before", "After", "Change"],
        ["Keyword Fulfillment",
         f"{sim.original_keyword:.0f}%", "100%",
         f"+{100 - sim.original_keyword:.0f} pp"],
        ["Semantic Alignment",
         f"{sim.original_semantic:.1f}%",
         f"{sim.simulated_semantic:.1f}%",
         f"+{sim.simulated_semantic - sim.original_semantic:.1f} pp"],
        ["Skills to Acquire",
         "—", str(sim.skills_acquired),
         f"{sim.skills_acquired} skills x {SEMANTIC_BOOST_PER_SKILL*100:.0f}% each"],
    ]
    m_tbl = Table(metrics, colWidths=[65 * mm, 30 * mm, 30 * mm, 58 * mm])
    m_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), _P.NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), _P.WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("TEXTCOLOR",     (0, 1), (-1, -1), _P.SLATE),
        ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_P.SMOKE, _P.WHITE]),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("GRID",          (0, 0), (-1, -1), 0.4, _P.RULE),
    ]))
    story.append(m_tbl)
    story.append(Spacer(1, 4 * mm))

    return story


def _build_skill_card(node,cumulative_weeks: float,milestone_ats: str,styles: dict,study_hours_per_week: float,) -> list:
    s      = styles
    story  = []

    skill_weeks = node.weeks_to_complete(study_hours_per_week)

    priority_color = _P.CORAL  if node.priority == "Required" else _P.AMBER
    status_color   = _P.CORAL  if node.status   == "gap"      else _P.AMBER
    status_text    = "MISSING"                 if node.status == "gap" else "TO DEEPEN"
    priority_text  = node.priority.upper()

    badge_row = Table(
        [[_badge(priority_text, priority_color),
          Spacer(3 * mm, 1),
          _badge(status_text, status_color),
          Spacer(3 * mm, 1),
          _badge(f"Phase {node.phase}", _P.NAVY)]],
        colWidths=[None, 3 * mm, None, 3 * mm, None],
    )
    badge_row.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
    ]))

    prereqs_line = ""
    if node.prerequisites:
        unique_prereqs = []
        for p in node.prerequisites:
            pc = p.strip()
            if pc and pc not in unique_prereqs:
                unique_prereqs.append(pc)
        prereqs_line = "Prerequisites: " + ", ".join(unique_prereqs)

    time_str = (
        f"{node.buffered_hours():.0f} h  "
        f"({math.ceil(skill_weeks)} weeks)  "
        f"[cumulative: {math.ceil(cumulative_weeks)} wk]"
    )

    course_rows = []
    if node.courses:
        c = node.courses[0]
        hrs = c.effective_hours()
        hrs_label = f"~{hrs:.0f} h" + ("" if c.hours > 0 else " (platform avg)")
        course_rows = [
            [Paragraph(f"[{c.platform}]  {c.name}", s["course_name"]),
             Paragraph(hrs_label, s["small_grey"])],
            [Paragraph(c.url or "URL not available", s["url"]),
             Paragraph("", s["small_grey"])],
        ]
    else:
        course_rows = [[Paragraph("No course found for this skill.", s["body"]),
                        Paragraph("", s["small_grey"])]]

    course_tbl = Table(course_rows, colWidths=[130 * mm, 45 * mm])
    course_tbl.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING",    (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
        ("BACKGROUND",    (0, 0), (-1, -1), _P.TEAL_LIGHT),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))

    card_content = [
        Paragraph(f"&#x25B8; {node.skill}", s["skill_name"]),
        badge_row,
        Spacer(1, 2 * mm),
    ]
    if prereqs_line:
        card_content.append(Paragraph(prereqs_line, s["body"]))
    card_content += [
        Paragraph(f"Est. time: {time_str}", s["body"]),
        Paragraph(f"ATS after this milestone: {milestone_ats}", s["body_bold"]),
        Spacer(1, 2 * mm),
        Paragraph("Recommended Course:", s["body_bold"]),
        course_tbl,
        Spacer(1, 2 * mm),
        HRFlowable(width="100%", thickness=0.5, color=_P.RULE, spaceAfter=4),
    ]

    story.append(KeepTogether(card_content))
    return story


def _build_summary(
    styles: dict,
    nodes: list,
    roadmap: CareerRoadmap,
    sim: SimulatedScore,
) -> list:
    story = []
    s = styles

    story.append(Paragraph("ROADMAP SUMMARY", s["section_heading"]))
    story.append(Spacer(1, 5 * mm))

    req_gaps   = [n for n in nodes if n.priority == "Required" and n.status == "gap"]
    req_deepen = [n for n in nodes if n.priority == "Required" and n.status == "partial"]
    bon_gaps   = [n for n in nodes if n.priority == "Bonus"    and n.status == "gap"]
    bon_deepen = [n for n in nodes if n.priority == "Bonus"    and n.status == "partial"]

    rows = [
        ["Metric", "Value"],
        ["Total skills in roadmap",         str(len(nodes))],
        ["Required skills to acquire",       str(len(req_gaps))],
        ["Required skills to deepen",        str(len(req_deepen))],
        ["Bonus skills to acquire",          str(len(bon_gaps))],
        ["Bonus skills to deepen",           str(len(bon_deepen))],
        ["Study pace",                       f"{roadmap.study_hours_per_week:.0f} h / week"],
        ["Total hours (incl. 20% buffer)",   f"{roadmap.total_buffered_hours:.0f} h"],
        ["Estimated completion",
         f"{math.ceil(roadmap.total_weeks)} weeks  "
         f"(~{math.ceil(roadmap.total_weeks / 4.3)} months)"],
        ["ATS score improvement",
         f"{sim.original_ats:.0f}% → {sim.simulated_ats:.0f}%  "
         f"(+{sim.simulated_ats - sim.original_ats:.0f} pp)"],
    ]

    tbl = Table(rows, colWidths=[110 * mm, 73 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), _P.NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), _P.WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME",      (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",      (1, 1), (1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("TEXTCOLOR",     (0, 1), (-1, -1), _P.SLATE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [_P.SMOKE, _P.WHITE]),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("GRID",          (0, 0), (-1, -1), 0.4, _P.RULE),
    ]))
    story.append(tbl)
    return story


def generate_pdf(
    generator: "RoadmapGenerator", # type: ignore 
    output_path: str = "career_roadmap.pdf",candidate_name: str = "",job_title: str = "",) -> str:
    if generator._roadmap is None:
        generator.build()

    roadmap = generator._roadmap
    sim     = generator.simulate_ats_score()
    nodes   = generator._nodes
    styles  = _build_styles()

    output_path = str(Path(output_path).resolve())

    MARGIN = 14 * mm
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="Career Roadmap",
        author=candidate_name or "AI Resume Optimizer",
        subject=f"Career Roadmap — {job_title}" if job_title else "Career Roadmap",
    )

    total_pages_ref: list[int] = [0]
    cb = _RoadmapCanvas(candidate_name, job_title, total_pages_ref)

    story: list = []

    story += _build_cover(
        styles=styles,
        sim=sim,
        candidate=candidate_name,
        job_title=job_title,
        total_weeks=math.ceil(roadmap.total_weeks),
        total_hours=roadmap.total_buffered_hours,
        study_pace=roadmap.study_hours_per_week,
    )

    story += _build_ats_page(styles, sim)
    story.append(Spacer(1, 6 * mm))

    running_semantic = sim.original_semantic
    running_keyword  = sim.original_keyword
    required_total   = len([n for n in nodes
                             if n.priority == "Required"
                             and ("gap" in n.status or "partial" in n.status)])
    cumulative_weeks = 0.0

    for phase in roadmap.phases:
        story.append(Paragraph(
            f"{phase.label.upper()}  —  "
            f"{math.ceil(phase.weeks_to_complete(roadmap.study_hours_per_week))} weeks  "
            f"({phase.total_buffered_hours():.0f} h)",
            styles["phase_label"],
        ))
        story.append(HRFlowable(
            width="100%", thickness=2, color=_P.TEAL, spaceAfter=4
        ))

        for node in phase.skills:
            skill_weeks       = node.weeks_to_complete(roadmap.study_hours_per_week)
            cumulative_weeks += skill_weeks

            if (node.priority == "Required"
                    and ("gap" in node.status or "partial" in node.status)):
                running_semantic = min(100.0,
                    running_semantic + SEMANTIC_BOOST_PER_SKILL * 100)
                running_keyword  = min(100.0,
                    running_keyword + (100 - sim.original_keyword)
                    / max(required_total, 1))
                milestone_ats = (0.4 * running_semantic / 100
                                 + 0.6 * running_keyword / 100) * 100
                milestone_str = f"~{milestone_ats:.1f}%"
            else:
                milestone_str = "N/A (bonus skill)"

            story += _build_skill_card(
                node=node,
                cumulative_weeks=cumulative_weeks,
                milestone_ats=milestone_str,
                styles=styles,
                study_hours_per_week=roadmap.study_hours_per_week,
            )

    story.append(PageBreak())
    story += _build_summary(styles, nodes, roadmap, sim)

    doc.build(
        story,
        onFirstPage=cb.first_page,
        onLaterPages=cb.later_pages,
    )

    return output_path