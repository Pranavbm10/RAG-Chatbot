import os
import chainlit as cl
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_core.documents import Document
from pptx import Presentation
# Updated the deprecated import
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


# ---------------------------------------------------------------------------
# Robust PPTX loader — preserves reading order, tables, bullet hierarchy
# ---------------------------------------------------------------------------

def _extract_table_as_text(table) -> str:
    """Serialize a PPTX table into markdown-style rows so row/column context is preserved."""
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        rows.append(" | ".join(cells))
    if not rows:
        return ""
    header = rows[0]
    separator = " | ".join(["---"] * len(table.columns))
    body = "\n".join(rows[1:])
    return f"{header}\n{separator}\n{body}".strip()


def _shapes_in_reading_order(slide):
    """Return slide shapes sorted top-to-bottom, left-to-right (reading order)."""
    return sorted(slide.shapes, key=lambda s: (s.top if s.top is not None else 0,
                                               s.left if s.left is not None else 0))


def load_pptx_documents(data_dir: str) -> list:
    """
    Extract text from every PPTX slide into one Document per slide.

    - Shapes are processed in reading order (top→bottom, left→right).
    - First non-empty text shape becomes the slide title, prefixed on every
      chunk so retrieved snippets are never title-less.
    - Table shapes are serialised as markdown tables so row/column
      relationships survive embedding.
    - Bullet hierarchy is preserved via paragraph indentation level.
    - Speaker notes are appended when present.
    """
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    pptx_docs = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if fname.lower().endswith(".pptx") and not fname.startswith("~"):
                fpath = os.path.join(root, fname)
                try:
                    prs = Presentation(fpath)
                    for slide_num, slide in enumerate(prs.slides, start=1):
                        parts = []
                        slide_title = None

                        for shape in _shapes_in_reading_order(slide):
                            # --- Tables ---
                            if shape.shape_type == MSO_SHAPE_TYPE.TABLE:
                                table_text = _extract_table_as_text(shape.table)
                                if table_text:
                                    parts.append(f"[Table]\n{table_text}")

                            # --- Text frames (titles, body, text boxes) ---
                            elif shape.has_text_frame:
                                tf = shape.text_frame
                                lines = []
                                for para in tf.paragraphs:
                                    line = para.text.strip()
                                    if not line:
                                        continue
                                    indent = "  " * para.level
                                    lines.append(f"{indent}{line}")
                                block = "\n".join(lines)
                                if block:
                                    if slide_title is None:
                                        slide_title = lines[0]
                                    parts.append(block)

                        body = "\n\n".join(parts)
                        if slide_title and not body.startswith(slide_title):
                            body = f"{slide_title}\n\n{body}"

                        notes_text = ""
                        if slide.has_notes_slide:
                            notes_text = slide.notes_slide.notes_text_frame.text.strip()
                        if notes_text:
                            body = f"{body}\n\nNotes: {notes_text}".strip()

                        if not body.strip():
                            body = f"[Slide {slide_num} of {fname} contains only images]"

                        pptx_docs.append(Document(
                            page_content=body,
                            metadata={
                                "source": fpath,
                                "slide": slide_num,
                                "filename": fname,
                                "slide_title": slide_title or "",
                            }
                        ))
                    print(f"  PPTX loaded: {fname} ({len(prs.slides)} slides)")
                except Exception as exc:
                    print(f"  Warning: could not load {fname}: {exc}")
    return pptx_docs


# Global variables will be initialized on server start
vectorstore = None
llm = None

@cl.on_chat_start
async def on_chat_start():
    global vectorstore, llm
    
    # We only initialize the model and vector DB once
    if vectorstore is None:
        msg = cl.Message(content="Analyzing your local documents... This may take a moment...")
        await msg.send()
        
        DATA_DIR = "./dummy_data"

        # Load non-PPTX files (txt, pdf, docx, csv, xlsx, …) via UnstructuredFileLoader
        loader = DirectoryLoader(DATA_DIR, glob="**/*.*", exclude=["**/*.pptx"],
                                 loader_cls=UnstructuredFileLoader)
        documents = loader.load()

        # Load PPTX files via the slide-aware loader (reading order, tables, notes)
        pptx_docs = load_pptx_documents(DATA_DIR)
        documents = documents + pptx_docs
        print(f"Total chunks: {len(documents)} ({len(pptx_docs)} PPTX slide chunks)")

        # Using the new updated class according to the deprecation warning
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Load or create Local VectorDB
        vectorstore = Chroma.from_documents(documents, embeddings, persist_directory="./chroma_db")
        
        # Added streaming=True to ensure the Google provider streams the response
        llm = ChatGoogleGenerativeAI(
            model="gemini-3-flash-preview", 
            temperature=0.2,
            streaming=True
        )
        
        msg.content = "I'm ready! Ask me anything about the internal documents. I'll search them if needed, or we can just chat!"
        await msg.update()
    else:
        await cl.Message(content="Welcome back! Ask me a question.").send()
        
    # Initialize connection history for memory
    cl.user_session.set("history", [])

@cl.on_message
async def main(message: cl.Message):
    # Fetch chat history for context
    history = cl.user_session.get("history")
    
    # Retrieve top documents
    docs = vectorstore.similarity_search(message.content, k=3)
    
    context_parts = []
    sources = set()
    
    for doc in docs:
        file_path = os.path.abspath(doc.metadata.get('source', 'Unknown'))
        sources.add(file_path)
        context_parts.append(f"Source: {file_path}\nContent snippet: {doc.page_content}\n")
        
    context_str = "\n".join(context_parts)
    
    history_str = ""
    if history:
        for turn in history[-5:]: # Pass the last 5 interactions to keep context limits healthy
            history_str += f"{turn['role'].capitalize()}: {turn['content']}\n"
    
    # Smarter Prompt: Instructs LLM to only use context if relevant
    prompt_template = f"""You are a helpful and intelligent corporate assistant.
You have access to internal company documents below that MIGHT be related to the user's latest query, and the previous context of the conversation.

Conversation History:
{history_str}

Company Documents Context:
{context_str}

Your task:
Respond to the user's latest message below appropriately based on the history and documents.
1. If it's a follow-up referring to the conversation history, answer based on the history.
2. If the user is asking a question and the provided context documents contain the answer, answer it clearly and cite the documents.
3. If the user's message is a greeting or general chit-chat NOT requiring documents, respond naturally WITHOUT mentioning the documents at all.
4. IMPORTANT: If the user is asking a specific question and the documents DO NOT contain the relevant answer, simply state: "I don't have information about that in my documents." Do NOT try to force a connection to the documents if they are irrelevant.

User's Latest Message: {message.content}
"""

    # Show an empty message so we can stream into it
    msg = cl.Message(content="")
    await msg.send()

    # Stream the response from Gemini
    content_text = ""
    async for chunk in llm.astream(prompt_template):
        chunk_text = ""
        # Handle parsed list formats if Gemini returns structured chunks
        if isinstance(chunk.content, list):
            for item in chunk.content:
                if isinstance(item, dict) and "text" in item:
                    chunk_text += item["text"]
        else:
            chunk_text = chunk.content
            
        content_text += chunk_text
        await msg.stream_token(chunk_text)

    # Append this interaction to the session history
    history.append({"role": "user", "content": message.content})
    history.append({"role": "assistant", "content": content_text})
    cl.user_session.set("history", history)

    # We only append source links in the UI if the LLM actually found it necessary to reference them
    # Now that we explicitly told it to output "I don't have information about that in my documents", we can check for that exact phrase
    fallback_keywords = [
        "don't have information about that", 
        "do not have information about that",
        "do not have any information",
        "i don't know",
        "i do not know",
        "hello",
        "hi ",
        "hi!"
    ]
    
    # Hide the source chips if the LLM admitted ignorance or if it's general chat
    should_hide_sources = any(kw in content_text.lower() for kw in fallback_keywords)
    
    # Create chainlit text elements for references ONLY if it actually used the documents
    if not should_hide_sources and sources:
        source_elements = []
        for s in sources:
            # Add them as downloadable/clickable elements in the Chainlit UI
            source_elements.append(cl.Text(name=os.path.basename(s), content=f"Path: {s}", display="inline"))
        
        msg.elements = source_elements
        
    await msg.update()
