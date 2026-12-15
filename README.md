# IntelliQuiz AI

**An Intelligent RAG-Powered PDF Quiz Generation and Assessment Platform**

IntelliQuiz AI lets users upload PDF documents, indexes their content through a genuine local **Retrieval-Augmented Generation (RAG)** pipeline powered by PyMuPDF, Sentence Transformers, and persistent ChromaDB, generates **exactly five** grounded multiple-choice questions (MCQs) with Google Gemini, and grades attempts deterministically in Python with detailed answer explanations and source page citations.

---

## Problem Statement

Static study materials and long technical PDFs make active self-assessment slow and manual. Naive LLM wrappers that paste an entire document into a prompt hit context limits, suffer from "lost-in-the-middle" degradation, leak answers into client state, or hallucinate outside information.

**IntelliQuiz AI** solves this with a modular, local-first RAG pipeline:
1. Extracts and cleans page-level text while preserving page metadata and SHA-256 document fingerprints.
2. Chunks and embeds text locally using HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`) with zero paid embedding API dependency.
3. Stores and retrieves vectors in a persistent local **ChromaDB** database using strict `document_id` isolation and Maximal Marginal Relevance (MMR) for multi-section diversity.
4. Enforces strict **Pydantic** validation, semantic duplicate detection, source grounding checks, and corrective retries on Google Gemini structured JSON outputs.
5. Isolates server-side answer keys from pre-submission quiz views and computes objective scores deterministically in Python.

---

## Key Features

- **Validated PDF Ingestion**: Checks extension, MIME type, size limit, PDF magic header, encryption, blank pages, and image-only scanned PDFs via PyMuPDF (`fitz`).
- **7-Stage Processing Tracker**: Real-time visual progress across `Uploading` → `Processing PDF` → `Extracting Text` → `Generating Embeddings` → `Indexing Documents` → `Ready` (or stage-specific `Error` with retry).
- **Genuine Persistent RAG Pipeline**:
  - SHA-256 document fingerprinting prevents duplicate vector insertion for unchanged PDFs.
  - Overlapping chunking (`800` chars / `150` overlap) via `langchain-text-splitters`.
  - Cached local embeddings (`all-MiniLM-L6-v2`).
  - Persistent ChromaDB storage with `document_id` metadata filtering and MMR diversity re-ranking.
- **Strict 5-MCQ Generation & Quality Gates**:
  - Uses the official `google-genai` SDK with schema-constrained JSON output (`response_schema`).
  - Validates exact count (5 questions), 4 unique options (`A`–`D`), 1 valid answer key, unique question IDs, valid page citations, semantic non-duplication, and source grounding.
  - Automatically retries with corrective feedback if validation fails.
- **Secure Quiz & Deterministic Grading**:
  - Pre-submission UI objects (`QuizQuestionPublic`) exclude `correct_answer` and `explanation`.
  - Duplicate submissions are blocked via server-side submission locks.
  - Python calculates `Percentage = (Correct Answers / 5) × 100`.
- **Interactive Results Dashboard**: Highlights correct options in green, wrong user selections in red, displays explanations and source page badges, and supports `Retake Quiz`, `Generate New Questions`, `Upload Another PDF`, and `Reset Current Session`.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Python Streamlit (`>=1.57`), Custom SaaS CSS, Session State |
| **PDF Processing** | PyMuPDF (`fitz`) |
| **Text Splitting** | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| **Embeddings** | HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2`, local) |
| **Vector Database** | ChromaDB (`PersistentClient` with cosine similarity & metadata filtering) |
| **LLM** | Google Gemini API via official `google-genai` SDK |
| **Validation & Config** | Pydantic v2, `python-dotenv`, `hashlib` |
| **Testing** | `pytest` (offline unit tests with deterministic & mocked doubles) |

---

## Architecture

```mermaid
flowchart LR
    U[PDF Upload] --> DP[DocumentProcessor<br/>PyMuPDF + SHA-256]
    DP --> TC[TextChunker<br/>800 chars / 150 overlap]
    TC --> ES[EmbeddingService<br/>all-MiniLM-L6-v2]
    ES --> VS[(ChromaDB<br/>Persistent Vector Store)]
    VS --> RET[RAGRetriever<br/>Multi-Query + MMR + Page Diversity]
    RET --> QG[QuestionGenerator<br/>Gemini Structured JSON]
    QG --> VAL[QuizValidator<br/>Pydantic + Grounding + Dedup]
    VAL -- Retry on failure --> QG
    VAL -- Valid 5 MCQs --> AK[AnswerKeyStore<br/>Server-Side Key Isolation]
    VAL -- Public Questions Only --> UI[Streamlit Quiz UI]
    UI --> EV[QuizEvaluator<br/>Deterministic Python Scoring]
    AK --> EV
    EV --> RES[Results Dashboard<br/>Highlights + Explanations + Pages]
```

### Project Structure

```text
intelliquiz-ai/
├── app.py                        # Streamlit entry point & navigation orchestration
├── requirements.txt              # Stable Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore                    # Excludes .env, .venv, ChromaDB data, PDFs, caches
├── README.md
├── config/
│   └── settings.py               # Environment-backed Pydantic configuration
├── models/
│   └── schemas.py                # Pydantic schemas & public/private quiz separation
├── src/
│   ├── document_processor.py     # PDF validation, PyMuPDF extraction, text cleaning
│   ├── text_chunker.py           # Overlapping LangChain chunker with metadata
│   ├── embedding_service.py      # Cached local SentenceTransformer embeddings
│   ├── vector_store.py           # Persistent ChromaDB client & document isolation
│   ├── retriever.py              # Similarity search + MMR + multi-page diversity
│   ├── llm_service.py            # Official google-genai client with retries/timeouts
│   ├── quiz_validator.py         # Schema, page, grounding & semantic duplicate checks
│   ├── question_generator.py     # Corrective retry loop & AnswerKeyStore
│   └── evaluator.py              # Deterministic Python score calculation
├── ui/
│   ├── components.py             # Custom SaaS styling, stepper, sidebar, cards
│   ├── upload_page.py            # Upload, validation, 7-stage status & quiz trigger
│   ├── quiz_page.py              # Interactive 5-MCQ interface
│   └── results_page.py           # Score dashboard, option highlighting & retake/reset
├── data/
│   └── chroma_db/                # Local persistent ChromaDB storage (gitignored)
└── tests/
    ├── test_document_processor.py
    ├── test_retriever.py
    ├── test_quiz_validator.py
    └── test_evaluator.py
```

---

## Installation & Setup

### 1. Prerequisites
- Python **3.11** or newer
- A Google Gemini API key from Google AI Studio

### 2. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and set your Gemini API key:
```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
CHUNK_SIZE=800
CHUNK_OVERLAP=150
RETRIEVAL_TOP_K=10
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=data/chroma_db
MAX_FILE_SIZE_MB=20
MAX_GENERATION_ATTEMPTS=3
LLM_TIMEOUT_SECONDS=45
DUPLICATE_SIMILARITY_THRESHOLD=0.82
```

---

## Running the Application

```bash
streamlit run app.py
```

Open the local URL shown in your terminal (typically `http://localhost:8501`).

### Example Workflow
1. **Upload PDF**: Drag and drop any text-based PDF (up to 20 MB). Watch the 7-stage pipeline validate, extract, chunk, embed locally, and index into ChromaDB.
2. **Generate Quiz**: Click **Generate 5-Question Quiz**. The retriever selects diverse, page-referenced chunks via ChromaDB + MMR and asks Gemini for 5 validated MCQs.
3. **Attempt Quiz**: Select one option (`A`–`D`) per question. Answers remain hidden until submission.
4. **Review Results**: Click **Submit Quiz** to view your deterministic score (`Correct / 5 × 100%`), green/red option highlights, explanations, and source page references.
5. **Retake or Reset**: Retake the same quiz, generate a fresh set of questions from the indexed document, upload another PDF, or clear the local vector store from the sidebar.

---

## Automated Testing

Run the full unit test suite with `pytest` (no paid Gemini API calls or internet required):

```bash
pytest -v
```

Test coverage includes:
- `tests/test_document_processor.py`: Valid extraction, page metadata, invalid extension/MIME, oversized/empty/corrupted/scanned PDFs, text cleaning, overlapping chunking.
- `tests/test_retriever.py`: Local embedding generation, ChromaDB persistence, duplicate indexing prevention, cross-document isolation, MMR diversity, empty retrieval errors.
- `tests/test_quiz_validator.py`: 5-question/4-option Pydantic checks, semantic duplicate detection, source grounding validation, corrective retry loop, answer-key isolation.
- `tests/test_evaluator.py`: Exact `(Correct / 5) × 100` scoring, unanswered handling, duplicate submission blocking, session reset.

---

## Limitations & Future Improvements

- **Scanned PDFs**: Image-only PDFs without an embedded text layer are detected and rejected clearly; adding optional OCR (e.g., Tesseract or PaddleOCR) is a straightforward extension.
- **Session Scope**: Uses Streamlit server-side session state suitable for single-user local assessment; multi-tenant production deployment would back `AnswerKeyStore` with Redis or PostgreSQL.
- **Future Enhancements**: Exportable quiz/results PDF reports, topic-focused quiz filtering, and difficulty calibration analytics across attempts.

---

## Git & GitHub Push Commands

Run the following commands to initialize Git and push to your public GitHub repository (replace `<your-username>` and `<repo-name>`):

```bash
git init
git status
git add .
git commit -m "Initial commit: IntelliQuiz AI RAG-powered PDF quiz platform"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

Before pushing, verify with `git status` that `.env`, `.venv/`, `data/chroma_db/`, and private `.pdf` files are **not** staged.
