"""
rag.py
──────
Pure RAG logic: client detection, MMR retrieval, query rewriting,
prompt construction, streaming, export, and source badge styles.
No Streamlit UI code lives here.
"""

import os
from datetime import datetime
import unicodedata

from ingestion import CLIENT_LABELS, classify_client, COMPANY_TO_CLIENT


# R27 fix (2026-07): unicode-homoglyph guard.
# Some visually-identical characters have different codepoints (e.g. Cyrillic
# "а" U+0430 vs Latin "a" U+0061). A user typing a normal ASCII query would
# NEVER match a spoofed brand name in the corpus, and an attacker could seed
# the corpus with lookalike text that only fires on lookalike queries.
# NFKC normalisation folds visually-equivalent codepoints into a canonical
# form BEFORE the query hits the embedder. Cheap, standard, non-lossy for
# real natural-language input.

def normalise_query(query: str) -> str:
    """R27: NFKC-normalise a user query so unicode-homoglyph attacks can't
    smuggle a spoofed retrieval past the embedder."""
    if not query:
        return query
    return unicodedata.normalize("NFKC", query)


# ── Auto client detection from query ─────────────────────────────────────────

def _build_client_aliases(client_labels: dict[str, str],
                          company_to_client: dict[str, str]) -> dict[str, str]:
    """Auto-generate query-detection aliases from the discovered client labels and company names."""
    aliases: dict[str, str] = {}
    for folder_key, label in client_labels.items():
        label_lower = label.lower()
        aliases[folder_key] = label                        # e.g. "client_alpha"
        aliases[folder_key.replace("_", " ")] = label     # e.g. "client alpha"
        aliases[label_lower] = label                       # e.g. "client alpha"
        words = [w for w in label_lower.split() if w not in ("r&d",)]
        if words:
            aliases[f" {words[-1]}"] = label              # e.g. " alpha"
    # Add company-level aliases so "apple" → "Strategic Accounts", etc.
    for company_name, client_label in company_to_client.items():
        aliases[f" {company_name}"] = client_label        # e.g. " apple"
        # Also add without trailing short tokens like "ge", "aws", "gcp"
        words = company_name.split()
        if len(words) > 1 and len(words[-1]) <= 3:
            short = " ".join(words[:-1])
            aliases[f" {short}"] = client_label           # e.g. " general electric"
    return aliases


_CLIENT_ALIASES: dict[str, str] = _build_client_aliases(CLIENT_LABELS, COMPANY_TO_CLIENT)


def detect_clients_in_query(query: str) -> list[str]:
    """Return client labels explicitly mentioned in the query (deduplicated, order-preserved)."""
    q = " " + query.lower()
    found: list[str] = []
    for alias, label in _CLIENT_ALIASES.items():
        if alias in q and label not in found:
            found.append(label)
    return found


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve_chunks(vs, query: str, k: int, client_filter: list[str] | None):
    """
    MMR (Maximal Marginal Relevance) retrieval to prevent near-duplicate chunks
    dominating the result set. Optionally restricts results to selected clients
    using Chroma metadata filtering.
    """
    # R27 fix: NFKC-normalise the query so unicode homoglyphs / compatibility
    # forms can't slip past the embedder as a distinct token.
    query = normalise_query(query)

    chroma_filter = None
    if client_filter:
        chroma_filter = ({"client": client_filter[0]} if len(client_filter) == 1
                         else {"client": {"$in": client_filter}})

    try:
        return vs.max_marginal_relevance_search(
            query,
            k=k,
            fetch_k=max(k * 5, 25),
            lambda_mult=0.75,
            filter=chroma_filter,
        )
    except Exception:
        return vs.similarity_search(query, k=k, filter=chroma_filter)


# ── Query rewriting ───────────────────────────────────────────────────────────

def rewrite_query(llm, history: list, user_message: str) -> str:
    """
    Convert a context-dependent follow-up like 'what about its budget?' into a
    standalone retrieval query like 'what is Project Overdrive's budget?'.
    Only triggered when history exists and the message looks like a follow-up.
    """
    if not history:
        return user_message
    history_str = "\n".join(
        f"{t['role'].capitalize()}: {t['content']}" for t in history[-4:]
    )
    prompt = (
        "Given the chat history below, rewrite the user's latest message as a "
        "FULLY STANDALONE search query that contains all necessary context "
        "(replace pronouns like 'it', 'that', 'they' with their referents). "
        "If the message is already standalone, return it unchanged. "
        "Respond with ONLY the rewritten query, no preamble.\n\n"
        f"Chat history:\n{history_str}\n\n"
        f"Latest message: {user_message}\n\nRewritten query:"
    )
    try:
        result = llm.invoke(prompt)
        text = result.content if isinstance(result.content, str) else "".join(
            i.get("text", "") for i in result.content if isinstance(i, dict)
        )
        rewritten = text.strip().strip('"').strip("'")
        return rewritten if 0 < len(rewritten) < 400 else user_message
    except Exception:
        return user_message


# ── Conversation export ───────────────────────────────────────────────────────

def export_conversation_md(messages: list) -> str:
    """Serialise the whole chat (with sources) to a clean Markdown file."""
    lines = [
        "# Brillio Conversation Export",
        f"_Exported {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
    ]
    for m in messages:
        role = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append(m["content"])
        for src in m.get("sources", []) or []:
            slide = f" · Slide {src['slide']}" if src.get("slide") else ""
            lines.append(f"> Source: **{src['filename']}**{slide}")
        lines.append("")
    return "\n".join(lines)


# ── Streaming generator ───────────────────────────────────────────────────────

def response_stream(llm, prompt: str):
    got_any = False
    try:
        for chunk in llm.stream(prompt):
            if isinstance(chunk.content, list):
                for item in chunk.content:
                    if isinstance(item, dict) and "text" in item:
                        got_any = True
                        yield item["text"]
            elif chunk.content:
                got_any = True
                yield chunk.content
    except Exception as e:
        yield f"\n\n**Error generating response:** {type(e).__name__}: {e}"
        return
    if not got_any:
        yield (
            "The model returned an empty response. "
            "This usually means the model name is invalid, the API key is missing/expired, "
            "or the request was blocked by safety filters."
        )


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_prompt(history: list, context_str: str, user_message: str,
                 client_scope: list[str] | None = None) -> str:
    history_str = "".join(
        f"{t['role'].capitalize()}: {t['content']}\n" for t in history[-5:]
    )
    scope_block = ""
    if client_scope:
        scope_list = ", ".join(client_scope)
        scope_block = f"""━━━ SCOPE CONSTRAINT ━━━
The user is asking specifically about: {scope_list}.
IMPORTANT: Only use chunks whose metadata shows Client: {scope_list}.
If a retrieved chunk belongs to a DIFFERENT client, do NOT include its content in your \
answer — treat it as if it were not retrieved.

"""
    return f"""You are a knowledgeable corporate assistant with access to internal company \
documents. Your job is to give complete, accurate answers grounded in those documents.

{scope_block}━━━ HOW TO USE THE CONTEXT ━━━
Each retrieved chunk below is labelled with a number like [1], [2], [3]…
• Broad / overview questions (e.g. "tell me about Client Alpha") → synthesise ALL \
relevant information across the retrieved chunks into a coherent overview.
• Specific / factual questions → answer precisely from the most relevant chunks.
• Comparison questions → use a markdown table covering all dimensions found.
• Follow-up / conversational → answer from conversation history alone.
• Greeting / small talk → respond naturally, no document references needed.
• ONLY say "I don't have information about that in my documents." when the retrieved \
chunks contain ZERO relevant content after genuine review.

━━━ CITATION RULES ━━━
When you use information from a chunk, cite it INLINE with its number in square \
brackets like [1] or [2][3]. Place citations directly after the sentence or fact \
they support. Do NOT list sources at the end — only inline.

━━━ RESPONSE FORMAT ━━━
• Let question complexity drive length — never truncate a detailed answer prematurely.
• Use markdown (## headers, **bold**, bullet lists, tables) wherever it aids clarity.

━━━ CONVERSATION HISTORY ━━━
{history_str}
━━━ RETRIEVED DOCUMENT CHUNKS ━━━
{context_str}
━━━ USER MESSAGE ━━━
{user_message}"""


# ── Fallback keywords (suppress source citations when not needed) ─────────────

FALLBACK = [
    "don't have information about that",
    "do not have information about that",
    "do not have any information",
    "i don't know",
    "i do not know",
]


# ── Client badge colour mapping ───────────────────────────────────────────────

_BADGE_PALETTE = [
    ("#1E5A8A", "#D4E6F4"),  # blue
    ("#7A3E1E", "#F4E0CC"),  # amber
    ("#2D6A4F", "#D4EFDD"),  # green
    ("#5B2D6A", "#EDD4EF"),  # purple
    ("#1A5C5C", "#D4EEEE"),  # teal
    ("#6A4A1A", "#F4EBD4"),  # gold
]

CLIENT_BADGE_STYLE: dict[str, tuple[str, str]] = {
    label: _BADGE_PALETTE[i % len(_BADGE_PALETTE)]
    for i, label in enumerate(CLIENT_LABELS.values())
}
CLIENT_BADGE_STYLE["Other"] = ("#555", "#E5E5E5")
