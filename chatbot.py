import os
import gradio as gr
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import Document
from pptx import Presentation

# Load environment variables (API Key)
load_dotenv()

# Custom loader for PPTX files using python-pptx (avoids unstructured OCR hanging)
def _extract_table_as_text(table) -> str:
    """Serialize a PPTX table into markdown-style rows so row/column context is preserved."""
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        rows.append(" | ".join(cells))
    if not rows:
        return ""
    # Treat the first row as a header and add a separator line
    header = rows[0]
    separator = " | ".join(["---"] * len(table.columns))
    body = "\n".join(rows[1:])
    return f"{header}\n{separator}\n{body}".strip()


def _shapes_in_reading_order(slide):
    """Return slide shapes sorted top-to-bottom, left-to-right (reading order)."""
    return sorted(slide.shapes, key=lambda s: (s.top if s.top is not None else 0,
                                               s.left if s.left is not None else 0))


def load_pptx_documents(data_dir: str) -> list[Document]:
    """
    Extract text from every slide into one Document per slide.

    Strategy:
    - Shapes are processed in reading order (top→bottom, left→right).
    - The first non-empty text shape is treated as the slide title and used
      as a context prefix on every chunk so retrieved snippets are never
      title-less.
    - Table shapes are serialised as markdown tables (header | col | col …)
      so row/column relationships survive embedding.
    - Bullet hierarchy is preserved via paragraph indentation level.
    - Speaker notes are appended when present.
    """
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    pptx_docs = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if fname.lower().endswith(".pptx"):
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
                                    # Indent bullet points by their level so
                                    # hierarchy is visible in the chunk
                                    indent = "  " * para.level
                                    lines.append(f"{indent}{line}")
                                block = "\n".join(lines)
                                if block:
                                    if slide_title is None:
                                        slide_title = lines[0]  # first text = slide heading
                                    parts.append(block)

                        # Combine all parts; prefix every chunk with its title
                        # so even a partial retrieval carries context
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


# 1. Load Documents from Dummy Directory
DATA_DIR = "./dummy_data"
print(f"Loading documents from {DATA_DIR}...")
# Load non-PPTX files via UnstructuredFileLoader (handles .txt, .pdf, .docx, .csv, .xlsx, etc.)
loader = DirectoryLoader(DATA_DIR, glob="**/*.*", exclude=["**/*.pptx"], loader_cls=UnstructuredFileLoader)
documents = loader.load()
# Load PPTX files via the custom python-pptx loader (avoids unstructured OCR hanging on image slides)
pptx_documents = load_pptx_documents(DATA_DIR)
documents = documents + pptx_documents
print(f"Total documents loaded: {len(documents)} (including {len(pptx_documents)} PPTX slide chunks)")

# 2. Create Embeddings and Vector Store
# Using a local embedding model from HuggingFace
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("Building Vector Database...")
vectorstore = Chroma.from_documents(documents, embeddings, persist_directory="./chroma_db")

# 3. Define the LLM and conversational Search Function
print("Initializing Gemini LLM...")
# Replace gemini-3-flash-preview with your specific access model if needed
llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.2)

def search_documents(query):
    # Retrieve the top 3 most relevant documents
    docs = vectorstore.similarity_search(query, k=3)
    
    # Build context string with file locations
    context_parts = []
    sources = set()
    
    for doc in docs:
        file_path = os.path.abspath(doc.metadata.get('source', 'Unknown'))
        sources.add(file_path)
        context_parts.append(f"Source: {file_path}\nContent snippet: {doc.page_content}\n")
        
    context_str = "\n".join(context_parts)
    
    # Prompt the LLM
    prompt = f"""You are a helpful internal company assistant. Answer the user's question based ONLY on the provided context below.
If the information is not in the context, say you don't know based on the provided files.

Context:
{context_str}

Question: {query}
"""
    
    # Generate the response
    response = llm.invoke(prompt)
    
    # Check if response.content is a list (some LangChain versions/models behave this way)
    # If it is a list, extract just the text. Otherwise, use it directly.
    content_text = ""
    if isinstance(response.content, list):
        for item in response.content:
            if isinstance(item, dict) and "text" in item:
                content_text += item["text"]
    else:
        content_text = response.content
        
    # Format the final output combining LLM generation and exact file links
    final_output = f"**ChatBot Answer:**\n{content_text}\n\n"
    final_output += "**Referenced Files (Links):**\n"
    for s in sources:
        final_output += f"- `{s}`\n"
        
    return final_output

# 4. Gradio Frontend Interface
def chat_wrapper(message, history):
    # Wrapper to handle Gradio's ChatInterface (which passes message and history)
    # We currently run a stateless RAG, so we just pass the message.
    return search_documents(message)

if __name__ == "__main__":
    print("Starting Web Interface...")
    
    # Customizing the UI for a much more polished, enterprise look
    custom_theme = gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"]
    )
    
    demo = gr.ChatInterface(
        fn=chat_wrapper,
        chatbot=gr.Chatbot(
            height=600, 
            avatar_images=(None, "https://cdn-icons-png.flaticon.com/512/4712/4712027.png") # Bot icon
        ),
        textbox=gr.Textbox(
            placeholder="Ask about HR benefits, IT policies, projects, etc...", 
            container=False, 
            scale=7
        ),
        title="🏢 Enterprise Knowledge Assistant",
        description="Your AI-powered RAG assistant. It searches through local files to provide grounded answers with direct links to the source documents.",
        examples=[
            "What is our daily per diem for meals?",
            "How many PTO days do we get?",
            "What is the tech stack for Project X?",
            "What are the Engineering review guidelines?"
        ],
    )
    
    # Launch the web server on a local port with the theme
    demo.launch(theme=custom_theme, share=False)
