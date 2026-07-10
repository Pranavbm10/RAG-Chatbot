"""
One-shot generator for realistic DOCX fixtures used to exercise the
`load_docx_documents()` pipeline.

Creates two enterprise-flavoured Word documents under `dummy_data/DOCX/`:
  1. Statement_of_Work_AWS_Migration.docx   — SOW-style: headings, paragraphs,
                                              a scope table, deliverables list.
  2. Technical_Design_Azure_OpenAI_Rollout.docx — TDD-style: heading hierarchy,
                                              dense paragraphs, an architecture
                                              table, bullet list, footer.

Run once:  python _generate_docx_fixtures.py
"""
from __future__ import annotations
import os
from pathlib import Path

from docx import Document
from docx.shared import Pt


OUT_DIR = Path(__file__).parent / "dummy_data" / "DOCX"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def _add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    for run in p.runs:
        run.font.size = Pt(11)


def _add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def _add_table(doc: Document, header: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(header))
    table.style = "Light Grid Accent 1"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(header):
        hdr_cells[i].text = h
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.rows[r_idx].cells[c_idx].text = val


# ── Document 1: SOW ──────────────────────────────────────────────────────────
def build_sow() -> Path:
    doc = Document()
    _add_heading(doc, "Statement of Work — AWS Cloud Migration Programme", 0)
    _add_para(doc,
        "This Statement of Work (SOW) sets out the scope, deliverables, "
        "timeline, and commercial terms for the migration of the client's "
        "on-premises data platform to Amazon Web Services (AWS). It is "
        "issued under the Master Services Agreement dated 12 March 2025.")

    _add_heading(doc, "1. Background", 1)
    _add_para(doc,
        "The client currently operates a hybrid analytics platform running "
        "on a mix of VMware and legacy Hadoop clusters. Growth in data "
        "volume (measured at 42 % YoY) and the impending end-of-life of "
        "the underlying hardware have made a cloud-native replatforming "
        "programme necessary. AWS was selected via a competitive RFP in "
        "Q4 2024.")

    _add_heading(doc, "2. Scope of Work", 1)
    _add_heading(doc, "2.1 In-Scope Workloads", 2)
    _add_para(doc,
        "The following workloads are included in the migration scope. "
        "Each workload will be assessed, replatformed, cut over, and "
        "operated under a 30-day hypercare period before hand-off to the "
        "client's platform team.")
    _add_table(
        doc,
        header=["Workload", "Current Platform", "Target AWS Service", "Priority"],
        rows=[
            ["Analytics ETL", "Hadoop 2.7 on VMware", "AWS Glue + S3", "P1"],
            ["Reporting API", "IIS on Windows Server 2016", "ECS Fargate", "P1"],
            ["Model Training", "Bare-metal GPU cluster", "SageMaker", "P2"],
            ["Log Aggregation", "Splunk on-prem", "OpenSearch Service", "P2"],
            ["Warehouse", "Teradata", "Redshift", "P1"],
        ],
    )

    _add_heading(doc, "2.2 Out of Scope", 2)
    _add_para(doc,
        "The following are explicitly excluded from this SOW and, if "
        "required, will be handled under separate change orders:")
    _add_bullets(doc, [
        "Application code refactoring beyond containerisation.",
        "End-user retraining and organisational change management.",
        "Network circuit provisioning between client sites and AWS regions.",
        "Data classification and PII discovery workstreams.",
    ])

    _add_heading(doc, "3. Deliverables", 1)
    _add_bullets(doc, [
        "Migration Assessment Report (Week 4).",
        "Target-State Architecture Document (Week 6).",
        "Landing Zone deployed in AWS us-east-1 and eu-west-1 (Week 8).",
        "Cut-over runbooks for each in-scope workload (Weeks 10–18).",
        "Post-migration Hypercare Report (Week 22).",
    ])

    _add_heading(doc, "4. Commercial Terms", 1)
    _add_para(doc,
        "The engagement is delivered under a fixed-price model for a total "
        "consideration of USD 1,850,000, invoiced monthly against the "
        "milestones above. Reasonable travel expenses are billed at cost "
        "with prior written approval. AWS infrastructure charges are the "
        "client's responsibility and are not included.")

    out = OUT_DIR / "Statement_of_Work_AWS_Migration.docx"
    doc.save(out)
    return out


# ── Document 2: TDD ──────────────────────────────────────────────────────────
def build_tdd() -> Path:
    doc = Document()
    _add_heading(doc, "Technical Design Document — Azure OpenAI Enterprise Rollout", 0)
    _add_para(doc,
        "This Technical Design Document (TDD) describes the reference "
        "architecture, security controls, and operating model for the "
        "enterprise-wide rollout of Azure OpenAI Service across the "
        "client's Microsoft 365 tenant. It supersedes the draft dated "
        "18 January 2026.")

    _add_heading(doc, "1. Architecture Overview", 1)
    _add_para(doc,
        "The solution provisions a dedicated Azure OpenAI resource per "
        "region of operation (East US, West Europe, Australia East), "
        "each behind a private endpoint attached to the client's hub-and-"
        "spoke virtual network. All inference traffic terminates inside "
        "the client's tenant boundary; no data is sent to Microsoft "
        "training pipelines and content-filter events are logged to a "
        "central Log Analytics workspace.")

    _add_heading(doc, "1.1 Component Inventory", 2)
    _add_table(
        doc,
        header=["Component", "Azure Service", "Purpose", "Owner"],
        rows=[
            ["LLM inference", "Azure OpenAI (gpt-4o)", "Chat & completion APIs", "AI Platform"],
            ["Embeddings", "Azure OpenAI (text-embedding-3-large)", "Semantic search", "AI Platform"],
            ["Vector store", "Cognitive Search (vector)", "Retrieval index", "Data Platform"],
            ["Orchestration", "Azure Functions", "RAG chain execution", "AI Platform"],
            ["Observability", "Log Analytics + App Insights", "Prompt / cost telemetry", "SRE"],
        ],
    )

    _add_heading(doc, "2. Security Controls", 1)
    _add_para(doc,
        "The design enforces defence-in-depth aligned with the client's "
        "internal Cloud Security Baseline v3.2. Highlights of the control "
        "posture are summarised below; the full control mapping is held "
        "in the accompanying Security Control Matrix workbook.")
    _add_bullets(doc, [
        "Private endpoints on all Azure OpenAI resources — no public network path.",
        "Managed-identity-only authentication; no key-based auth permitted.",
        "Customer-managed keys (CMK) via Azure Key Vault for at-rest encryption.",
        "Content-filter set to 'Medium' on all deployments with human review workflow.",
        "Per-user token budgets enforced via APIM rate-limit policies.",
    ])

    _add_heading(doc, "3. Operating Model", 1)
    _add_para(doc,
        "The service is operated under a shared-responsibility model. "
        "The AI Platform team owns model lifecycle (deployment, "
        "deprecation, prompt-template governance). The SRE team owns "
        "availability, capacity, and cost. Business units own the "
        "applications built on top and are responsible for data quality, "
        "retrieval corpus curation, and user-acceptance testing.")

    _add_heading(doc, "3.1 SLOs", 2)
    _add_table(
        doc,
        header=["Metric", "Target", "Measurement Window"],
        rows=[
            ["API Availability", "99.9 %", "Rolling 30 days"],
            ["p95 chat latency", "≤ 2.5 s", "Rolling 7 days"],
            ["Content-filter false positive", "≤ 1 %", "Rolling 30 days"],
            ["Cost per active user / month", "≤ USD 18", "Calendar month"],
        ],
    )

    _add_heading(doc, "4. Rollout Timeline", 1)
    _add_para(doc,
        "The rollout follows a three-wave approach. Wave 1 covers 200 "
        "pilot users in the Corporate Functions unit; Wave 2 expands to "
        "5 000 users across Sales & Marketing; Wave 3 completes the "
        "rollout to the remaining 22 000 employees. Each wave includes a "
        "two-week stabilisation period during which incident rates and "
        "cost metrics are compared against SLO targets before proceeding.")

    out = OUT_DIR / "Technical_Design_Azure_OpenAI_Rollout.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    p1 = build_sow()
    p2 = build_tdd()
    print(f"Wrote: {p1.relative_to(Path(__file__).parent)}")
    print(f"Wrote: {p2.relative_to(Path(__file__).parent)}")
