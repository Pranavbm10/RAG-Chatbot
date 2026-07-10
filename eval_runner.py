"""
eval_runner.py
──────────────
Offline evaluation harness for the RAG chatbot. Loads the existing ChromaDB
index (built by the Streamlit app) and runs each test case from test.jsonl.

Metrics computed per query
  • LLM-as-judge score  (1–5 integer, via Groq)
  • Keyword recall      (fraction of expected keywords present in the answer)
  • Chunk relevance     (LLM binary 0/1 or fast keyword-match, for MRR/NDCG)

Aggregate metrics written to eval_summary.json:
  • MRR   – Mean Reciprocal Rank over the retrieved chunk lists
  • NDCG@k – Normalised Discounted Cumulative Gain at rank k
  • avg_judge_score, avg_keyword_recall, score_distribution

Per-query detail written to eval_results.jsonl.

Usage
-----
  python eval_runner.py --fast-relevance          # recommended for free-tier Groq
  python eval_runner.py --fast-relevance --delay 20  # extra caution on 8K TPM limit
  python eval_runner.py --k 8                    # retrieve 8 chunks
  python eval_runner.py --quiet                  # suppress per-query output

Free-tier Groq limits (openai/gpt-oss-120b)
  30 RPM  |  1 000 RPD  |  8 000 TPM  |  200 000 TPD

  With --fast-relevance: 2 LLM calls/question (~1 950 tokens).
  Default --delay 20 keeps token rate ≈ 1 950 tokens/20 s = 5 850 TPM  ✓

  Without --fast-relevance: 7 LLM calls/question (~5 000 tokens).
  Use --delay 40 to stay safely under 8 000 TPM.
"""

import os
import sys
import json
import math
import time
import argparse
from datetime import datetime, timedelta

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

# Import pure-Python helpers from the project modules
# (no Streamlit calls happen at import time)
from ingestion import CHROMA_DIR, classify_client
from rag import detect_clients_in_query, retrieve_chunks, build_prompt

load_dotenv()

# ── File paths ────────────────────────────────────────────────────────────────
TEST_FILE    = "test.jsonl"
RESULTS_FILE = "eval_results.jsonl"
SUMMARY_FILE = "eval_summary.json"
DEFAULT_K    = 5

# ── Free-tier Groq rate-limit defaults ───────────────────────────────────────
# default ≈ 1 950 tokens/question → safe at 20 s/question = 5 850 TPM (well under 8K).
DEFAULT_DELAY_FAST = 20   # seconds between questions in fast-relevance mode
DEFAULT_DELAY_LLM  = 40   # seconds between questions in full LLM mode


# ── RAG loader (no Streamlit dependency) ──────────────────────────────────────

def _load_vs_and_llm() -> tuple:
    """Load the existing ChromaDB vector store and LLM for evaluation."""
    if not os.path.exists(CHROMA_DIR):
        print(
            f"[ERROR] ChromaDB not found at '{CHROMA_DIR}'.\n"
            "Run the Streamlit app once first to build the index:\n"
            "  streamlit run streamlit_app.py",
            file=sys.stderr,
        )
        sys.exit(1)

    embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
        query_instruction="Represent this sentence for searching relevant passages: ",
    )
    vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    llm = ChatGroq(
        model_name="openai/gpt-oss-120b", temperature=0.0, streaming=False
    )
    return vs, llm


# ── Rate-limit-aware LLM invoke ──────────────────────────────────────────────

def _llm_invoke(llm, prompt: str, max_retries: int = 4) -> str:
    """
    Call llm.invoke(prompt) with automatic retry on 429 rate-limit errors.
    Sleeps 65 s on the first 429 (resets the 1-minute TPM window), then backs off.
    Returns the response text, or raises on non-rate-limit errors.
    """
    import re as _re
    wait = 65  # seconds – enough to let the TPM window fully reset
    for attempt in range(1, max_retries + 1):
        try:
            result = llm.invoke(prompt)
            if isinstance(result.content, str):
                return result.content
            return "".join(
                i.get("text", "") for i in result.content if isinstance(i, dict)
            )
        except Exception as exc:
            msg = str(exc)
            is_rate_limit = "429" in msg or "rate_limit" in msg.lower() or "RateLimitError" in type(exc).__name__
            if is_rate_limit and attempt < max_retries:
                # Try to extract the suggested wait time from the error message
                m = _re.search(r"try again in ([\d.]+)s", msg)
                suggested = int(float(m.group(1))) + 2 if m else wait
                actual_wait = max(suggested, wait)
                print(f"         [429] Rate limit hit – waiting {actual_wait}s then retrying "
                      f"(attempt {attempt}/{max_retries})…")
                time.sleep(actual_wait)
            else:
                raise
    raise RuntimeError("_llm_invoke: exceeded max retries")  # unreachable


# ── Answer generation (non-streaming for batch eval) ─────────────────────────

def _generate_answer(llm, prompt: str) -> str:
    try:
        return _llm_invoke(llm, prompt)
    except Exception as e:
        return f"[Generation error: {e}]"


# ── LLM judge ─────────────────────────────────────────────────────────────────

def _llm_judge_answer(llm, question: str, reference: str, rag_answer: str) -> dict:
    """
    Ask the LLM to score the RAG answer against the reference on a 1–5 scale.
    Returns {"score": int, "reasoning": str}.
    """
    prompt = f"""You are an objective evaluator for a RAG-based enterprise chatbot.

QUESTION: {question}

REFERENCE ANSWER:
{reference}

RAG ANSWER:
{rag_answer}

Score the RAG answer strictly on a 1-to-5 scale:
  5 = Fully correct, complete, and factually consistent with the reference.
  4 = Mostly correct with minor omissions or slightly different phrasing.
  3 = Partially correct — captures the main idea but misses important details.
  2 = Mostly incorrect or incomplete, but contains some relevant information.
  1 = Completely wrong, irrelevant, or states it has no information.

Respond with ONLY valid JSON — no markdown fences, no extra text:
{{"score": <integer 1-5>, "reasoning": "<one concise sentence>"}}"""

    raw = ""   # initialised here so the except block can always reference it
    try:
        raw = _llm_invoke(llm, prompt)
        # Strip markdown code fences if the model adds them
        text = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        parsed = json.loads(text)
        return {
            "score": max(1, min(5, int(parsed["score"]))),
            "reasoning": str(parsed.get("reasoning", "")),
        }
    except Exception as e:
        return {"score": 0, "reasoning": f"Judge parse error: {e}  raw={raw[:200]}"}


# ── Chunk relevance ───────────────────────────────────────────────────────────

def _llm_chunk_relevance(llm, question: str, chunk_text: str) -> int:
    """Return 1 if the chunk is relevant to the question (LLM-based)."""
    prompt = (
        "Is the following document chunk directly relevant to answering the question?\n\n"
        f"QUESTION: {question}\n\n"
        f"CHUNK (first 600 chars):\n{chunk_text[:600]}\n\n"
        "Reply with ONLY the digit 1 (relevant) or 0 (not relevant). No other text."
    )
    try:
        text = _llm_invoke(llm, prompt)
        return 1 if text.strip()[:1] == "1" else 0
    except Exception:
        return 0


def _keyword_chunk_relevance(question: str, chunk_text: str, keywords: list) -> int:
    """
    Fast keyword-based relevance proxy (no LLM call).
    A chunk is relevant if it contains at least one query word or keyword.
    """
    q_words = set(question.lower().split())
    kw_words = set(w.lower() for kw in keywords for w in kw.split())
    targets = q_words | kw_words
    chunk_lower = chunk_text.lower()
    return 1 if any(w in chunk_lower for w in targets if len(w) > 3) else 0


# ── Metric computations ───────────────────────────────────────────────────────

def compute_mrr(relevance_lists: list) -> float:
    """Mean Reciprocal Rank across all queries."""
    if not relevance_lists:
        return 0.0
    rr_sum = 0.0
    for rel in relevance_lists:
        for rank, r in enumerate(rel, start=1):
            if r == 1:
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(relevance_lists)


def compute_ndcg(relevance_lists: list, k: int) -> float:
    """NDCG@k averaged over all queries (binary relevance)."""
    if not relevance_lists:
        return 0.0

    def dcg(rels: list) -> float:
        return sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))

    def ideal_dcg(rels: list) -> float:
        return dcg(sorted(rels, reverse=True)[:k])

    scores = []
    for rel in relevance_lists:
        idcg = ideal_dcg(rel)
        scores.append(dcg(rel) / idcg if idcg > 0 else 0.0)
    return sum(scores) / len(scores)


def compute_keyword_recall(answer: str, keywords: list) -> float:
    """Fraction of expected keywords present in the answer (case-insensitive)."""
    if not keywords:
        return 1.0
    answer_lower = answer.lower()
    found = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return found / len(keywords)


# ── Main evaluation loop ──────────────────────────────────────────────────────

def run_eval(
    k: int = DEFAULT_K,
    verbose: bool = True,
    fast_relevance: bool = False,
    delay: int | None = None,
    test_file: str = TEST_FILE,
) -> tuple:
    """
    Run the full evaluation. Returns (summary_dict, results_list).
    Results are also written to RESULTS_FILE and SUMMARY_FILE.

    delay: seconds to sleep between questions (rate-limit guard for free-tier Groq).
           Defaults to DEFAULT_DELAY_FAST (15 s) or DEFAULT_DELAY_LLM (40 s).
    """
    if delay is None:
        delay = DEFAULT_DELAY_FAST if fast_relevance else DEFAULT_DELAY_LLM

    if verbose:
        mode = "keyword-match" if fast_relevance else "LLM"
        print(f"[eval] Loading RAG pipeline (chunk relevance: {mode})…")

    vs, llm = _load_vs_and_llm()

    # Load test cases
    test_cases = []
    with open(test_file, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                test_cases.append(json.loads(line))

    if verbose:
        est_secs = len(test_cases) * delay
        est_str  = str(timedelta(seconds=est_secs))
        calls_q  = (k + 2) if not fast_relevance else 2
        print(
            f"[eval] {len(test_cases)} test cases  |  k={k}  |  "
            f"delay={delay}s/question  |  ~{calls_q} LLM calls/question\n"
            f"[eval] Estimated run time: {est_str}  "
            f"(Groq free tier: 8K TPM / 30 RPM)\n"
        )

    results = []
    relevance_lists = []

    for i, tc in enumerate(test_cases, start=1):
        qid       = tc["id"]
        question  = tc["question"]
        reference = tc["reference_answer"]
        keywords  = tc.get("relevant_keywords", [])
        client    = tc.get("client", "")

        if verbose:
            print(f"  [{i:02d}/{len(test_cases)}] {qid}  {question[:55]}…")

        # ── Retrieval ─────────────────────────────────────────────────────────
        auto_filter   = detect_clients_in_query(question)
        client_filter = [client] if client else (auto_filter or None)
        chunks        = retrieve_chunks(vs, question, k, client_filter)

        # ── Chunk relevance labels (for MRR / NDCG) ───────────────────────────
        if fast_relevance:
            rel_scores = [
                _keyword_chunk_relevance(question, c.page_content, keywords)
                for c in chunks
            ]
        else:
            rel_scores = [
                _llm_chunk_relevance(llm, question, c.page_content)
                for c in chunks
            ]
        relevance_lists.append(rel_scores)

        # ── Answer generation ─────────────────────────────────────────────────
        context_parts = []
        for idx, doc in enumerate(chunks, start=1):
            fpath       = doc.metadata.get("source", "Unknown")
            fname       = doc.metadata.get("filename", os.path.basename(fpath))
            slide       = doc.metadata.get("slide", "")
            client_meta = doc.metadata.get("client", classify_client(fpath))
            context_parts.append(
                f"[{idx}] Source: {fname} (Slide {slide}) | Client: {client_meta}\n"
                f"{doc.page_content}\n"
            )

        context_str = "\n---\n".join(context_parts) or "(no relevant chunks found)"
        prompt      = build_prompt([], context_str, question)
        rag_answer  = _generate_answer(llm, prompt)

        # ── Scoring ───────────────────────────────────────────────────────────
        judge      = _llm_judge_answer(llm, question, reference, rag_answer)
        kw_recall  = compute_keyword_recall(rag_answer, keywords)

        result = {
            "id"               : qid,
            "question"         : question,
            "reference_answer" : reference,
            "rag_answer"       : rag_answer,
            "judge_score"      : judge["score"],
            "judge_reasoning"  : judge["reasoning"],
            "keyword_recall"   : round(kw_recall, 4),
            "keywords_found"   : [kw for kw in keywords if kw.lower() in rag_answer.lower()],
            "keywords_missing" : [kw for kw in keywords if kw.lower() not in rag_answer.lower()],
            "chunk_relevances" : rel_scores,
            "retrieved_sources": [
                {
                    "filename": c.metadata.get("filename", ""),
                    "slide"   : c.metadata.get("slide", ""),
                    "client"  : c.metadata.get("client", ""),
                }
                for c in chunks
            ],
            "client"  : tc.get("client", ""),
            "category": tc.get("category", ""),
        }
        results.append(result)

        if verbose:
            rel_str = f"{sum(rel_scores)}/{len(rel_scores)}"
            print(
                f"         judge={judge['score']}/5  "
                f"kw_recall={kw_recall:.0%}  "
                f"rel_chunks={rel_str}"
            )

        # ── Rate-limit guard ──────────────────────────────────────────────────
        if i < len(test_cases):   # no sleep after the last question
            if verbose:
                print(f"         ⏳ waiting {delay}s (rate-limit guard)…")
            time.sleep(delay)

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    valid_scores = [r["judge_score"] for r in results if r["judge_score"] > 0]

    summary = {
        "run_at"             : datetime.now().isoformat(),
        "n_queries"          : len(results),
        "k"                  : k,
        "relevance_mode"     : "keyword" if fast_relevance else "llm",
        "mrr"                : round(compute_mrr(relevance_lists), 4),
        "ndcg_at_k"          : round(compute_ndcg(relevance_lists, k), 4),
        "avg_judge_score"    : round(sum(valid_scores) / len(valid_scores), 4) if valid_scores else 0,
        "avg_keyword_recall" : round(
            sum(r["keyword_recall"] for r in results) / len(results), 4
        ) if results else 0,
        "score_distribution" : {
            str(s): sum(1 for r in results if r["judge_score"] == s)
            for s in range(1, 6)
        },
        "per_category": _per_category_stats(results),
    }

    # ── Write outputs ─────────────────────────────────────────────────────────
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(SUMMARY_FILE, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    if verbose:
        _print_summary(summary, k)

    return summary, results


def _per_category_stats(results: list) -> dict:
    """Compute average judge score and keyword recall grouped by category."""
    cats: dict = {}
    for r in results:
        cat = r.get("category") or "Uncategorised"
        cats.setdefault(cat, {"scores": [], "kw_recalls": []})
        if r["judge_score"] > 0:
            cats[cat]["scores"].append(r["judge_score"])
        cats[cat]["kw_recalls"].append(r["keyword_recall"])
    return {
        cat: {
            "avg_judge"   : round(sum(v["scores"]) / len(v["scores"]), 3) if v["scores"] else 0,
            "avg_kw_recall": round(sum(v["kw_recalls"]) / len(v["kw_recalls"]), 3),
            "n"           : len(v["kw_recalls"]),
        }
        for cat, v in cats.items()
    }


def _print_summary(summary: dict, k: int) -> None:
    sep = "─" * 52
    print(f"\n{sep}")
    print(f"  Queries evaluated : {summary['n_queries']}")
    print(f"  Chunks retrieved  : k={k}")
    print(f"  Relevance mode    : {summary['relevance_mode']}")
    print(sep)
    print(f"  MRR               : {summary['mrr']:.4f}")
    print(f"  NDCG@{k:<2}           : {summary['ndcg_at_k']:.4f}")
    print(f"  Avg Judge Score   : {summary['avg_judge_score']:.2f} / 5")
    print(f"  Avg Keyword Recall: {summary['avg_keyword_recall']:.1%}")
    print(sep)
    dist = summary["score_distribution"]
    bar = "  Score distribution: " + "  ".join(
        f"{s}★={'█' * dist.get(str(s), 0)}({dist.get(str(s), 0)})"
        for s in range(1, 6)
    )
    print(bar)
    print(sep)
    print(f"  Results → {RESULTS_FILE}")
    print(f"  Summary → {SUMMARY_FILE}")


# ── CLI entry-point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run offline evaluation of the RAG chatbot.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--k", type=int, default=DEFAULT_K,
        help="Number of chunks to retrieve per query.",
    )
    parser.add_argument(
        "--fast-relevance", action="store_true",
        help="Use keyword matching instead of LLM calls for chunk relevance (recommended "
             "for free-tier Groq: saves 5 LLM calls and ~3 000 tokens per question).",
    )
    parser.add_argument(
        "--delay", type=int, default=None,
        help=f"Seconds to sleep between questions (default: {DEFAULT_DELAY_FAST}s in "
             f"fast-relevance mode, {DEFAULT_DELAY_LLM}s in LLM mode). "
             "Set 0 to disable (only if you have a paid Groq plan).",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-query progress output.",
    )
    parser.add_argument(
        "--test-file", default=TEST_FILE,
        help="Path to the JSONL test file.",
    )
    args = parser.parse_args()

    if not args.fast_relevance:
        print(
            "[WARN] Running in full LLM relevance mode.\n"
            "       This uses ~5 000 tokens/question on the free Groq tier (8K TPM limit).\n"
            "       Consider --fast-relevance for a faster, token-efficient run.\n"
        )

    run_eval(
        k=args.k,
        verbose=not args.quiet,
        fast_relevance=args.fast_relevance,
        delay=args.delay,
        test_file=args.test_file,
    )
