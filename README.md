<div align="center">

  <img src="https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.26%2B-FF4B4B?style=flat-square&logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Ollama-Local%20LLM-000000?style=flat-square" alt="Ollama">
  <img src="https://img.shields.io/badge/Llama%203.1-8B-8A2BE2?style=flat-square" alt="Llama 3.1">
  <img src="https://img.shields.io/badge/RAGAs-Evaluation-green?style=flat-square" alt="RAGAs">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="License">

  <h1> Academic Chatbot RAG for UPN "Veteran" Yogyakarta</h1>

  <p><b>EN:</b> A Retrieval-Augmented Generation (RAG) chatbot built for the <b>Informatics Department</b> of UPN "Veteran" Yogyakarta. Powered by <b>Llama 3.1:8B</b> (via Ollama), <b>Hybrid Retrieval</b> (BM25 + semantic search), and <b>Streamlit</b>. Includes a full evaluation pipeline with <b>RAGAs</b> and traditional NLP metrics.</p>

  <p><b>ID:</b> Chatbot Retrieval-Augmented Generation (RAG) dibangun untuk <b>Program Studi Informatika</b> UPN "Veteran" Yogyakarta. Ditenagai oleh <b>Llama 3.1:8B</b> (via Ollama), <b>Hybrid Retrieval</b> (BM25 + semantic search), dan <b>Streamlit</b>. Dilengkapi pipeline evaluasi lengkap dengan <b>RAGAs</b> dan metrik NLP tradisional.</p>

</div>

---

## 📑 Table of Contents / Daftar Isi

- [🎯 Overview / Gambaran Umum](#-overview--gambaran-umum)
- [🏗️ RAG Pipeline Architecture / Arsitektur Pipeline RAG](#%EF%B8%8F-rag-pipeline-architecture--arsitektur-pipeline-rag)
- [⚙️ Features / Fitur](#%EF%B8%8F-features--fitur)
- [📋 Prerequisites / Prasyarat](#-prerequisites--prasyarat)
- [🚀 Installation & Quick Start / Instalasi & Mulai Cepat](#-installation--quick-start--instalasi--mulai-cepat)
- [🖥️ Usage / Penggunaan](#%EF%B8%8F-usage--penggunaan)
- [📁 Directory Structure / Struktur Folder](#-directory-structure--struktur-folder)
- [📊 Evaluation Metrics / Metrik Evaluasi](#-evaluation-metrics--metrik-evaluasi)
- [⚙️ Configuration / Konfigurasi](#%EF%B8%8F-configuration--konfigurasi)
- [🛠️ Troubleshooting / Pemecahan Masalah](#%EF%B8%8F-troubleshooting--pemecahan-masalah)
- [🤝 Contributing / Berkontribusi](#-contributing--berkontribusi)
- [📝 License / Lisensi](#-license--lisensi)
- [📚 Citation / Sitasi](#-citation--sitasi)

---

## 🎯 Overview / Gambaran Umum

This project implements a **complete end-to-end RAG (Retrieval-Augmented Generation)** system designed specifically for academic inquiries about the Informatics Department at UPN "Veteran" Yogyakarta.

Proyek ini mengimplementasikan sistem **RAG (Retrieval-Augmented Generation) end-to-end** yang dirancang khusus untuk pertanyaan akademik tentang Program Studi Informatika UPN "Veteran" Yogyakarta.

### 🔑 Key Highlights / Poin Utama

| Aspect / Aspek | Detail / Detail |
|---|---|
| **LLM Engine** | Llama 3.1:8B via Ollama (local, no API keys) |
| **Retrieval** | Hybrid: BM25 (keyword) + Semantic (dense vector) |
| **Embedding** | Multilingual E5 Small (384-dim) + MiniLM fallback |
| **Framework** | Streamlit for the web UI |
| **Evaluation** | RAGAs + BLEU + ROUGE-1/2/L + Token F1 |
| **Language** | Optimized for Bahasa Indonesia + English |

---

## 🏗️ RAG Pipeline Architecture / Arsitektur Pipeline RAG

```
┌──────────────────────────────────────────────────────────────────┐
│                     📥 INGESTION PHASE                           │
│  ┌──────────────┐    ┌───────────────┐    ┌─────────────────┐   │
│  │  PDF Docs    │───▶│  Chunking     │───▶│  Embedding      │   │
│  │  (10 files)  │    │  600 chars    │    │  E5 Small       │   │
│  │  ~2 MB total │    │  100 overlap  │    │  384-dim        │   │
│  └──────────────┘    └───────────────┘    └────────┬────────┘   │
└────────────────────────────────────────────────────┼────────────┘
                                                     │
                        ┌────────────────────────────┼────────────┐
                        ▼                            ▼            │
┌──────────────────────────────────────────────────────────────────┐
│                   🔍 RETRIEVAL PHASE                             │
│  ┌───────────────┐              ┌─────────────────┐              │
│  │  BM25 Index   │              │  Vector Store   │              │
│  │  weight: 0.3  │              │  weight: 0.7    │              │
│  │  Sparse       │              │  Dense          │              │
│  └───────┬───────┘              └────────┬────────┘              │
│          │                               │                      │
│          └───────────┬───────────────────┘                      │
│                      ▼                                          │
│           ┌───────────────────┐                                 │
│           │  Hybrid Fusion    │                                 │
│           │  Top-K = 10       │                                 │
│           └────────┬──────────┘                                 │
└────────────────────┼─────────────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────────────────┐
│                   🤖 GENERATION PHASE                            │
│  ┌───────────────────┐    ┌─────────────────┐    ┌──────────┐   │
│  │  User Query       │───▶│  Context +      │───▶│  Llama   │   │
│  │  (Indonesian /   │    │  Prompt Build   │    │  3.1:8B  │   │
│  │   English)        │    │                 │    │  Ollama  │   │
│  └───────────────────┘    └─────────────────┘    └────┬─────┘   │
│                                                       │         │
│  ┌────────────────────────────────────────────────────┘         │
│  ▼                                                               │
│  ┌───────────────────┐                                          │
│  │  Streamed Response│                                          │
│  │  + Performance    │                                          │
│  │    Metrics        │                                          │
│  └───────────────────┘                                          │
└──────────────────────────────────────────────────────────────────┘
```

### ⚙️ Hybrid Retrieval Weights / Bobot Hybrid Retrieval

| Component / Komponen | Weight | Type |
|---|---|---|
| BM25 (Keyword) | 0.3 | Sparse Retrieval |
| Semantic (Dense) | 0.7 | Dense Vector Retrieval |

> **EN:** The system dynamically balances lexical matching (BM25) with semantic understanding (dense vectors) to maximize retrieval accuracy.
>
> **ID:** Sistem secara dinamis menyeimbangkan pencocokan leksikal (BM25) dengan pemahaman semantik (vektor dense) untuk memaksimalkan akurasi retrieval.

---

## ⚙️ Features / Fitur

### 💬 1. Interactive Chat
- **EN:** Natural language Q&A about UPN Informatika. Streaming responses with real-time performance metrics (retrieval time, generation time, total latency).
- **ID:** Tanya jawab bahasa alami tentang Informatika UPN. Respons streaming dengan metrik performa real-time (waktu retrieval, waktu generasi, total latensi).

### 📊 2. Comprehensive Evaluation Dashboard
- **EN:** Run automated evaluations using RAGAs metrics and traditional NLP benchmarks. Visualize results with charts and export detailed reports.
- **ID:** Jalankan evaluasi otomatis menggunakan metrik RAGAs dan benchmark NLP tradisional. Visualisasi hasil dengan grafik dan ekspor laporan detail.

### 📄 3. Document Management
- **EN:** Browse uploaded PDFs, view metadata, chunk statistics, and processing status.
- **ID:** Telusuri PDF yang diunggah, lihat metadata, statistik chunk, dan status pemrosesan.

### ⚡ 4. Performance Optimizations
- **EN:** Response caching (100 entries), dynamic memory management, GPU acceleration when available, and batch processing.
- **ID:** Cache respons (100 entri), manajemen memori dinamis, akselerasi GPU saat tersedia, dan pemrosesan batch.

---

## 📋 Prerequisites / Prasyarat

| Requirement / Kebutuhan | Minimum | Recommended / Direkomendasikan |
|---|---|---|
| **Python** | 3.9 | 3.12 |
| **RAM** | 8 GB | 32 GB |
| **GPU** | CPU only | CUDA 8GB+ VRAM |
| **Disk Space** | 5 GB | 10 GB |
| **Ollama** | Required / Wajib | Latest / Terbaru |

### 🖥️ Platform Support

| OS | Status |
|---|---|
| Windows 10/11 | ✅ Fully Supported |
| Linux | ✅ Fully Supported |
| macOS | ⚠️ Compatible (CPU mode) |

---

## 🚀 Installation & Quick Start / Instalasi & Mulai Cepat

### Step 1: Clone Repository

```bash
git clone <your-repo-url>
cd llama_models
```

### Step 2: Create Virtual Environment / Buat Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
venv\Scripts\Activate.ps1

# Activate (Windows CMD)
venv\Scripts\activate.bat

# Activate (Linux/macOS)
source venv/bin/activate
```

### Step 3: Run Setup Script / Jalankan Script Setup

```bash
python setup.py
```

This will:
- Install all dependencies from `requirements.txt`
- Download NLTK data (tokenizers)
- Download the embedding model from HuggingFace
- Check Ollama installation
- Download the Llama 3.1:8B model (if not already present)
- Create necessary directories

Ini akan:
- Menginstal semua dependensi dari `requirements.txt`
- Mengunduh data NLTK (tokenizer)
- Mengunduh model embedding dari HuggingFace
- Memeriksa instalasi Ollama
- Mengunduh model Llama 3.1:8B (jika belum ada)
- Membuat direktori yang diperlukan

### Step 4: Start Ollama / Jalankan Ollama

In a separate terminal, run:

```bash
ollama serve
```

Then pull the model (if not done by setup):

```bash
ollama pull llama3.1:8b
```

### Step 5: Run the Application / Jalankan Aplikasi

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`

Aplikasi akan terbuka otomatis di `http://localhost:8501`

---

## 🖥️ Usage / Penggunaan

### 🏠 Main Interface / Antarmuka Utama

The application provides three main pages through the sidebar navigation:

Aplikasi menyediakan tiga halaman utama melalui navigasi sidebar:

| Page / Halaman | Description / Deskripsi |
|---|---|
| **💬 Chat** | Ask questions in Indonesian or English about academic topics (curriculum, regulations, faculty, etc.) |
| **📊 Evaluasi** | Run full evaluation suite: RAGAs + BLEU + ROUGE + F1. View charts and export reports. |
| **📄 Dokumen** | View all uploaded PDFs, their metadata, chunk distribution, and processing statistics. |

### 💡 Example Queries / Contoh Pertanyaan

```text
"Apa saja mata kuliah semester 1 Informatika?"
"Bagaimana prosedur pengajuan Kerja Praktik?"
"Berapa SKS minimal untuk lulus?"
"Siapa saja dosen di Program Studi Informatika?"
"What are the requirements for the final thesis?"
```

---

## 📁 Directory Structure / Struktur Folder

```
llama_models/
│
├── 📄 app.py                    # Main Streamlit application
├── 🤖 chatbot.py                # LLM integration logic (Ollama + Llama 3.1)
├── ⚙️ config.py                 # System configuration & hyperparameters
├── 📑 data_processing.py        # PDF parsing, chunking, metadata extraction
├── 🔍 document_store.py         # Hybrid retrieval (BM25 + dense vectors)
├── 📊 evaluation.py             # RAGAs + traditional NLP metrics evaluation
├── 📈 generate_bab3_data.py     # Thesis (Bab 3) data generation
├── 🧪 run_simulation.py         # Full simulation runner
├── 💾 save_model.py             # Embedding model downloader (HuggingFace)
├── 🔧 setup.py                  # One-click setup & bootstrap script
├── 📉 simulation_analyzer.py    # Simulation results analyzer
├── 📝 simulation_logger.py      # Event logging for simulations
├── 📋 requirements.txt          # Python dependencies
│
├── 📁 data/                     # Knowledge base (10 academic PDFs)
├── 📁 models/                   # Downloaded embedding models (excluded from git)
├── 📁 cache/                    # Serialized BM25 index & embeddings (generated)
├── 📁 logs/                     # Application logs (generated)
├── 📁 evaluation/               # Evaluation results & visualizations (generated)
└── 📁 simulation_logs/          # Simulation data & reports (generated)
```

---

## 📊 Evaluation Metrics / Metrik Evaluasi

Our evaluation framework covers both **LLM-based** (RAGAs) and **traditional NLP** metrics:

Framework evaluasi kami mencakup metrik **berbasis LLM** (RAGAs) dan **NLP tradisional**:

### 🤖 RAGAs Metrics / Metrik RAGAs

| Metric | Description (EN) | Deskripsi (ID) |
|---|---|---|
| **Faithfulness** | Measures if the answer is factually grounded in retrieved context | Mengukur apakah jawaban berdasarkan fakta pada konteks yang diambil |
| **Answer Relevancy** | Measures how relevant the generated answer is to the question | Mengukur seberapa relevan jawaban yang dihasilkan dengan pertanyaan |
| **Context Precision** | Precision of retrieved chunks (how many are relevant) | Presisi chunk yang diambil (berapa banyak yang relevan) |
| **Context Recall** | Recall of relevant chunks (did we miss any relevant info) | Recall chunk yang relevan (apakah kita melewatkan info penting) |

### 📏 Traditional NLP Metrics / Metrik NLP Tradisional

| Metric | Description (EN) | Deskripsi (ID) |
|---|---|---|
| **BLEU** | N-gram overlap between generated and reference answer | Overlap n-gram antara jawaban yang dihasilkan dan referensi |
| **ROUGE-1** | Unigram overlap | Overlap unigram |
| **ROUGE-2** | Bigram overlap | Overlap bigram |
| **ROUGE-L** | Longest common subsequence | Subsekuensi umum terpanjang |
| **Token F1** | Token-level precision/recall harmonic mean | Rata-rata harmonik precision/recall pada level token |

---

## ⚙️ Configuration / Konfigurasi

All hyperparameters are centralized in `config.py`:

Semua hyperparameter dikelola di `config.py`:

| Parameter | Value | Description / Deskripsi |
|---|---|---|
| `CHUNK_SIZE` | 600 | Characters per text chunk / Karakter per chunk teks |
| `CHUNK_OVERLAP` | 100 | Overlap between consecutive chunks / Overlap antar chunk |
| `TOP_K` | 10 | Number of chunks retrieved / Jumlah chunk yang diambil |
| `BM25_WEIGHT` | 0.3 | Weight for BM25 retrieval / Bobot untuk retrieval BM25 |
| `SEMANTIC_WEIGHT` | 0.7 | Weight for dense retrieval / Bobot untuk retrieval dense |
| `EMBEDDING_BATCH_SIZE` | 128 | Batch size for embedding computation / Ukuran batch untuk komputasi embedding |
| `CACHE_SIZE` | 100 | Number of cached responses / Jumlah respons yang di-cache |
| `LLM_MODEL` | `llama3.1:8b` | Local LLM model / Model LLM lokal |
| `LLM_TIMEOUT` | 300s | Maximum generation timeout / Batas waktu generasi maksimum |
| `DEVICE` | `cuda` / `cpu` | Automatic GPU detection / Deteksi GPU otomatis |

> **EN:** The system automatically detects available RAM and GPU VRAM to optimize batch sizes and memory usage.
>
> **ID:** Sistem secara otomatis mendeteksi RAM dan VRAM GPU yang tersedia untuk mengoptimalkan ukuran batch dan penggunaan memori.

---

## 🛠️ Troubleshooting / Pemecahan Masalah

### ❌ Ollama Not Found / Ollama Tidak Ditemukan

```text
Error: Ollama is not installed
```

**Solution / Solusi:** Download and install Ollama from [ollama.ai/download](https://ollama.ai/download), then run `ollama serve`.

### ❌ Model Not Downloaded / Model Belum Diunduh

```text
Error: llama3.1:8b not found
```

**Solution / Solusi:** Run `ollama pull llama3.1:8b` in your terminal.

### ❌ CUDA Out of Memory / CUDA Kehabisan Memori

```text
torch.cuda.OutOfMemoryError
```

**Solution / Solusi:** The system will automatically fall back to CPU mode. To force CPU:

```python
# In config.py or environment variable:
USE_CUDA = False
DEVICE = "cpu"
```

### ❌ Module Not Found / Modul Tidak Ditemukan

```text
ModuleNotFoundError: No module named 'streamlit'
```

**Solution / Solusi:** Ensure virtual environment is activated, then run:

```bash
pip install -r requirements.txt
```

### ❌ Port Already in Use / Port Sudah Digunakan

```text
Port 8501 is already in use
```

**Solution / Solusi:** Use a different port:

```bash
streamlit run app.py --server.port 8502
```

---

## 🤝 Contributing / Berkontribusi

Contributions are welcome! / Kontribusi sangat diterima!

1. Fork the repository / Fork repository ini
2. Create a feature branch / Buat branch fitur (`git checkout -b feature/amazing-feature`)
3. Commit your changes / Commit perubahan Anda (`git commit -m 'Add amazing feature'`)
4. Push to the branch / Push ke branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request / Buka Pull Request

---

## 📝 License / Lisensi

This project is licensed under the **MIT License**. See `LICENSE` file for details.

Proyek ini dilisensikan di bawah **MIT License**. Lihat file `LICENSE` untuk detail.

---

## 📚 Citation / Sitasi

If you use this project in your research, please cite:

Jika Anda menggunakan proyek ini dalam penelitian Anda, mohon sitasi:

```bibtex
@software{academic_chatbot_rag_upn,
  title = {Academic Chatbot RAG for UPN "Veteran" Yogyakarta},
  author = {[Your Name]},
  year = {2025},
  url = {https://github.com/yourusername/your-repo}
}
```

---

<div align="center">

  <p>Built with ❤️ for UPN "Veteran" Yogyakarta</p>
  <p><i>Dibangun dengan ❤️ untuk UPN "Veteran" Yogyakarta</i></p>

</div>
