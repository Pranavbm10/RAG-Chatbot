"""
Stress-fixture generator for the DOCX ingestion pipeline.

Produces ~10 diverse .docx files under `dummy_data/DOCX/` that target specific
edge cases: extreme size, deep heading nesting, huge tables, many small tables,
long bullet lists, unicode/multi-language, repeated headers (dedupe stress),
and mixed-density content.

Each stress file is prefixed `stress_NN_` so they group together in listings
and are trivially identifiable in test output.

Run:
    python _generate_docx_stress_fixtures.py
"""
from __future__ import annotations
from pathlib import Path

from docx import Document
from docx.shared import Pt

OUT_DIR = Path(__file__).parent / "dummy_data" / "DOCX"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    for run in p.runs:
        run.font.size = Pt(11)


def _table(doc: Document, header: list[str], rows: list[list[str]]) -> None:
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            t.rows[r_idx].cells[c_idx].text = val


# ── Stress 01: Giant narrative (~500 paragraphs, ~150 KB text) ───────────────
def stress_giant_narrative():
    d = Document()
    d.add_heading("Stress 01 — Giant Narrative", 0)
    d.add_heading("Overview", 1)
    _para(d, "This document contains 500 dense narrative paragraphs to stress "
              "the chunking pipeline with a single long body.")
    for i in range(500):
        _para(d,
              f"Paragraph {i:03d}. Enterprise cloud modernisation programmes "
              f"typically follow a wave-based approach in which the highest-risk "
              f"workloads are migrated first, followed by mid-risk applications, "
              f"and finally the long tail of legacy systems. Item variant number "
              f"{i} discusses considerations around cost, latency, compliance, "
              f"and organisational readiness for the corresponding wave.")
    d.save(OUT_DIR / "stress_01_giant_narrative.docx")


# ── Stress 02: Deep heading hierarchy (6 levels) ─────────────────────────────
def stress_deep_headings():
    d = Document()
    d.add_heading("Stress 02 — Deep Heading Hierarchy", 0)
    for i in range(1, 4):
        d.add_heading(f"{i} Top-level Section", 1)
        _para(d, f"Content under top-level section {i}.")
        for j in range(1, 3):
            d.add_heading(f"{i}.{j} Sub-section", 2)
            _para(d, f"Content under {i}.{j}.")
            for k in range(1, 3):
                d.add_heading(f"{i}.{j}.{k} Sub-sub-section", 3)
                _para(d, f"Content under {i}.{j}.{k}.")
                d.add_heading(f"{i}.{j}.{k}.1 Level 4", 4)
                _para(d, "Level-4 content.")
                d.add_heading(f"{i}.{j}.{k}.1.1 Level 5", 5)
                _para(d, "Level-5 content.")
                d.add_heading(f"{i}.{j}.{k}.1.1.1 Level 6", 6)
                _para(d, "Level-6 content — the deepest heading.")
    d.save(OUT_DIR / "stress_02_deep_headings.docx")


# ── Stress 03: Single huge table (50 rows × 8 cols) ──────────────────────────
def stress_huge_table():
    d = Document()
    d.add_heading("Stress 03 — Single Huge Table", 0)
    _para(d, "A 50-row by 8-column table stresses table-partition and "
              "metadata-extraction paths.")
    header = ["Row", "Service", "Region", "Owner", "Cost/mo (USD)",
              "SLA", "Status", "Notes"]
    rows = [
        [str(i), f"Service-{i:02d}", ["us-east-1", "eu-west-1", "ap-south-1"][i % 3],
         ["Alice", "Bob", "Carol"][i % 3], str(1000 + i * 47),
         f"{99.0 + (i % 10) * 0.1:.2f} %",
         ["Active", "Deprecated", "Pilot"][i % 3],
         f"Notes for row {i}."]
        for i in range(50)
    ]
    _table(d, header, rows)
    d.save(OUT_DIR / "stress_03_huge_table.docx")


# ── Stress 04: Many small tables (15 × 3×3) ──────────────────────────────────
def stress_many_tables():
    d = Document()
    d.add_heading("Stress 04 — Many Small Tables", 0)
    for i in range(15):
        d.add_heading(f"Table {i+1}", 2)
        _table(d,
               ["Metric", "Value", "Trend"],
               [["Latency", f"{50 + i * 3} ms", "↑"],
                ["Throughput", f"{1000 + i * 25} req/s", "↑"],
                ["Errors", f"{i} / 10000", "↓"]])
        _para(d, f"Commentary paragraph after table {i+1}.")
    d.save(OUT_DIR / "stress_04_many_tables.docx")


# ── Stress 05: Long bullet list (100 items) ──────────────────────────────────
def stress_long_bullets():
    d = Document()
    d.add_heading("Stress 05 — Long Bullet List", 0)
    _para(d, "A single list of 100 bullets stresses the ListItem detection path.")
    for i in range(100):
        d.add_paragraph(
            f"Bullet {i:03d}: Migration checklist item covering account setup, "
            f"IAM roles, network peering, secret rotation, and validation.",
            style="List Bullet",
        )
    d.save(OUT_DIR / "stress_05_long_bullets.docx")


# ── Stress 06: Nested bullet lists (3 levels) ────────────────────────────────
def stress_nested_lists():
    d = Document()
    d.add_heading("Stress 06 — Nested Lists", 0)
    _para(d, "Nested bullets test how unstructured handles indent levels.")
    for i in range(5):
        d.add_paragraph(f"Top-level item {i+1}", style="List Bullet")
        for j in range(3):
            p = d.add_paragraph(f"  Level-2 item {i+1}.{j+1}", style="List Bullet 2")
            for k in range(2):
                d.add_paragraph(f"    Level-3 item {i+1}.{j+1}.{k+1}",
                                style="List Bullet 3")
    d.save(OUT_DIR / "stress_06_nested_lists.docx")


# ── Stress 07: Unicode / multi-language ──────────────────────────────────────
def stress_unicode_multilang():
    d = Document()
    d.add_heading("Stress 07 — Unicode & Multi-language", 0)
    _para(d, "English: Enterprise RAG platforms unify document ingestion.")
    _para(d, "Français: Les plateformes RAG unifient l'ingestion documentaire.")
    _para(d, "Deutsch: RAG-Plattformen vereinheitlichen die Dokumentenaufnahme.")
    _para(d, "Español: Las plataformas RAG unifican la ingesta documental.")
    _para(d, "Русский: Платформы RAG объединяют приём документов.")
    _para(d, "日本語: RAGプラットフォームは文書取り込みを統合します。")
    _para(d, "中文: RAG平台统一文档摄取流程。")
    _para(d, "한국어: RAG 플랫폼은 문서 수집을 통합합니다.")
    _para(d, "العربية: توحد منصات RAG عملية استيعاب المستندات.")
    _para(d, "हिन्दी: RAG प्लेटफ़ॉर्म दस्तावेज़ ग्रहण को एकीकृत करते हैं।")
    _para(d, "Emoji: 📄 → 🔍 → 🧠 → 💬")
    _para(d, "Math: ∀ε>0, ∃δ>0 : |x-a|<δ ⇒ |f(x)-f(a)|<ε")
    d.save(OUT_DIR / "stress_07_unicode_multilang.docx")


# ── Stress 08: Repeated headers (dedupe stress) ──────────────────────────────
def stress_repeat_headers():
    """Simulates a document whose every page repeats the same running-header
    text — this is what makes dup-rate spike on real PDFs. python-docx cannot
    trigger DOCX headers per-page the way Word does, but we can approximate
    by inserting the same header-styled paragraph 40 times to stress
    _dedupe_and_drop_furniture()."""
    d = Document()
    d.add_heading("Stress 08 — Repeated Header Paragraphs", 0)
    for i in range(40):
        d.add_paragraph("CONFIDENTIAL — Do not distribute — Draft v0.9",
                         style="Header")
        d.add_heading(f"Section {i+1}", 2)
        _para(d, f"Body content of section {i+1}. Migration guidance follows.")
    d.save(OUT_DIR / "stress_08_repeat_headers.docx")


# ── Stress 09: Dense mixed content ───────────────────────────────────────────
def stress_mixed_dense():
    d = Document()
    d.add_heading("Stress 09 — Mixed Dense Content", 0)
    _para(d, "This document blends every structural element type in a "
              "realistic enterprise layout.")
    for section in range(4):
        d.add_heading(f"Section {section + 1}", 1)
        _para(d, f"Section {section + 1} opens with a narrative paragraph "
                  "describing the business context and technical scope.")
        d.add_heading("Objectives", 2)
        for i in range(5):
            d.add_paragraph(f"Objective {i+1}: measurable outcome.", style="List Bullet")
        d.add_heading("Approach", 2)
        _para(d, "Long-form paragraph explaining the approach in detail. " * 6)
        d.add_heading("Metrics", 2)
        _table(d, ["Metric", "Target", "Actual"],
               [[f"Metric {j}", f"{80+j}%", f"{75+j}%"] for j in range(4)])
        _para(d, "Closing commentary paragraph for this section.")
    d.save(OUT_DIR / "stress_09_mixed_dense.docx")


# ── Stress 10: Micro-elements burst (many single-line paragraphs) ────────────
def stress_micro_elements():
    d = Document()
    d.add_heading("Stress 10 — Micro-elements Burst", 0)
    _para(d, "60 single-line paragraphs — stresses chunker's handling of "
              "small elements (they should be merged by chunking_strategy).")
    for i in range(60):
        _para(d, f"L{i}")
    d.save(OUT_DIR / "stress_10_micro_elements.docx")


# ── Stress 11: Unicode / emoji / RTL FILENAME + content (R10 fix) ────────────
# The unicode-multilang fixture above tests unicode CONTENT. This fixture
# tests unicode FILENAMES — a separate failure mode (path handling, filesystem
# encoding, metadata round-trip). Filename mixes emoji, Arabic (RTL), Chinese,
# and Hindi.
def stress_unicode_filename():
    d = Document()
    d.add_heading("Stress 11 — Unicode Filename Round-Trip", 0)
    _para(d, "This file's NAME contains emoji + Arabic + CJK + Hindi. "
              "If it survives ingestion and appears in the vector store's "
              "metadata under 'filename', the pipeline handles unicode paths "
              "correctly on this OS + filesystem.")
    _para(d, "Body content is deliberately identifiable so retrieval can be "
              "attributed: unicode-filename round-trip probe alpha bravo charlie.")
    # Cross-platform safe unicode filename: NFKC-normalised, no reserved chars.
    name = "stress_11_📄_مرحبا_你好_नमस्ते.docx"
    d.save(OUT_DIR / name)


if __name__ == "__main__":
    generators = [
        stress_giant_narrative,
        stress_deep_headings,
        stress_huge_table,
        stress_many_tables,
        stress_long_bullets,
        stress_nested_lists,
        stress_unicode_multilang,
        stress_repeat_headers,
        stress_mixed_dense,
        stress_micro_elements,
        stress_unicode_filename,
    ]
    for g in generators:
        g()
        print(f"  wrote {g.__name__}")
    print(f"\nStress fixtures written to: {OUT_DIR}")
    docx_files = sorted(OUT_DIR.glob("*.docx"))
    print(f"Total .docx files in {OUT_DIR.name}: {len(docx_files)}")
    for p in docx_files:
        print(f"  {p.stat().st_size/1024:6.1f} KB  {p.name}")
