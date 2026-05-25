# Academic Chatbot RAG — UPN "Veteran" Yogyakarta

**EN:** A Retrieval-Augmented Generation (RAG) chatbot for the Informatics Department of UPN "Veteran" Yogyakarta, built with **Llama 3.1:8B** (via Ollama), **hybrid retrieval** (BM25 + semantic search), and **Streamlit**. Includes a full evaluation pipeline using RAGAs and traditional NLP metrics (BLEU, ROUGE, F1).

**ID:** Chatbot Retrieval-Augmented Generation (RAG) untuk Program Studi Informatika UPN "Veteran" Yogyakarta, dibangun dengan **Llama 3.1:8B** (via Ollama), **hybrid retrieval** (BM25 + semantic search), dan **Streamlit**. Dilengkapi pipeline evaluasi lengkap menggunakan RAGAs dan metrik NLP tradisional (BLEU, ROUGE, F1).

---

## RAG Pipeline Architecture / Arsitektur Pipeline RAG

```
┌──────────────┐    ┌───────────────┐    ┌─────────────────┐
│  PDF         │───▶│  Chunking     │───▶│  Embedding      │
│  Documents   │    │  (600 char,   │    │  (E5 Small /    │
│  (10 files)  │    │   100 overlap)│    │   MiniLM)       │
└──────────────┘    └───────────────┘    └────────┬────────┘
                                                   │
                    ┌───────────────────────────────┤
                    ▼                               ▼
           ┌───────────────┐              ┌─────────────────┐
           │  BM25 Index   │              │  Vector Store   │
           │  (weight 0.3) │              │  (weight 0.7)   │
           └───────┬───────┘              └────────┬────────┘
                   │                               │
                   └───────────┬───────────────────┘
                               ▼
                    ┌───────────────────┐
                    │  Hybrid Retrieval │
                    │  (Top-K = 10)     │
                    └────────┬──────────┘
                             ▼
                    ┌───────────────────┐
             ┌─────│  User Query       │
             │     └───────────────────┘
             ▼
    ┌─────────────────┐
    │  Context +       │
    │  Prompt Composed │
    └────────┬────────┘
             ▼
    ┌─────────────────┐
    │  Llama 3.1:8B   │
    │  (Ollama)       │
    └────────┬────────┘
             ▼
    ┌─────────────────┐
    │  Streamed        │
    │  Response        │
    └─────────────────┘
```

### Retrieval Details / Detail Retrieval
| Component / Komponen | Detail |
|---|---|
| **Embedding Model** | `intfloat/multilingual-e5-small` (384 dims) |
| **Fallback Model** | `paraphrase-multilingual-MiniLM-L12-v2` |
| **BM25 Weight** | 0.3 |
| **Semantic Weight** | 0.7 |
| **Chunk Size** | 600 characters |
| **Chunk Overlap** | 100 characters |
| **Top-K Retrieval** | 10 |

---

## Prerequisites / Prasyarat

| Requirement | Notes / Catatan |
|---|---|
| **Python** | 3.9+ (tested on 3.12.6) |
| **Ollama** | Download from [ollama.ai](https://ollama.ai) |
| **Model LLM** | `llama3.1:8b` (auto-downloaded by `setup.py`) |
| **RAM** | 16GB+ recommended / direkomendasikan (32GB for full evaluation) |
| **GPU** | Optional — CUDA-capable GPU with 8GB+ VRAM |

---

## Installation / Instalasi

```bash
# 1. Clone repository
git clone <repo-url>
cd llama_models

# 2. Create & activate virtual environment
python -m venv venv

# Windows (PowerShell):
venv\Scripts\Activate.ps1

# Linux/macOS:
source venv/bin/activate

# 3. Run setup (installs dependencies, downloads models, checks Ollama)
python setup.py

# 4. Ensure Ollama is running with llama3.1:8b
ollama serve       # in separate terminal
ollama pull llama3.1:8b

# 5. Run the Streamlit app
streamlit run app.py
```

---

## Usage / Penggunaan

The app has three pages accessible from the sidebar:

### 1. Chat 💬
- Ask academic questions about UPN Informatika in natural language
- Streaming responses with performance metrics (retrieval time, generation time)
- Response caching for repeated queries

### 2. Evaluasi 📊
- Run RAGAs evaluation: faithfulness, answer relevancy, context precision, context recall
- Traditional metrics: BLEU, ROUGE-1/2/L, token-level F1
- Export evaluation reports and visualizations

### 3. Dokumen 📄
- View uploaded PDF documents and their metadata
- Document processing status and chunk statistics

---

## Directory Structure / Struktur Folder

```
llama_models/
├── app.py                  # Main Streamlit application
├── chatbot.py              # LLM chat logic (Ollama + Llama 3.1)
├── config.py               # Configuration & settings
├── data_processing.py      # PDF processing & metadata extraction
├── document_store.py       # Hybrid retrieval (BM25 + semantic)
├── evaluation.py           # RAGAs + traditional metrics evaluation
├── generate_bab3_data.py   # Thesis data generation script
├── run_simulation.py        # Full simulation runner
├── save_model.py           # Downloads embedding models from HuggingFace
├── setup.py                # One-click setup script
├── simulation_analyzer.py  # Simulation result analyzer
├── simulation_logger.py    # Simulation event logger
├── requirements.txt        # Python dependencies
└── data/                   # Knowledge base (10 PDF files)
```

---

## Evaluation Metrics / Metrik Evaluasi

| Metric | Description |
|---|---|
| **Faithfulness** | Whether the answer is grounded in retrieved context |
| **Answer Relevancy** | How relevant the answer is to the question |
| **Context Precision** | Precision of retrieved context chunks |
| **Context Recall** | Recall of relevant context chunks |
| **BLEU** | N-gram overlap between generated and reference answer |
| **ROUGE-1/2/L** | Recall-oriented overlap metrics |
| **F1 Token** | Token-level precision/recall balance |

---

## Knowledge Base / Basis Pengetahuan

The chatbot is trained on 10 academic documents from UPN "Veteran" Yogyakarta, sourced from publicly available open data:

- Faculty information / Informasi Fakultas
- Informatics curriculum / Kurikulum Informatika
- Academic regulations / Peraturan Akademik
- Student regulations / Peraturan Kemahasiswaan
- Internship & thesis guidelines / Panduan Kerja Praktik & Tugas Akhir
- Study program details / Informasi Program Studi

---

## Notes / Catatan

- The `models/` directory (embedding models) is excluded from git. Models are downloaded automatically by `setup.py` or `save_model.py` from HuggingFace.
- Cache, logs, evaluation results, and simulation data are generated at runtime and excluded from version control.
- Ollama must be running locally on port `11434` before starting the chatbot.

