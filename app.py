"""
Streamlit application for the UPN Yogyakarta Informatika Chatbot.
Optimized version with memory efficiency improvements for laptop performance.
"""

import os
import traceback
import torch
from pathlib import Path
import numpy as np
os.environ['STREAMLIT_WATCHER_DISABLED_MODULES'] = 'torch,torch._C,torch.classes'
os.environ['STREAMLIT_DISABLE_WATCHER_RELOADER'] = '1'  # Disable file watcher to avoid PyTorch path issues
import time
import streamlit as st
import pandas as pd
import json
import re
import gc
from pathlib import Path
from datetime import datetime
import random
from typing import Dict, Any, List, Optional 

from document_store import DocumentStore
from chatbot import AcademicChatbot
from evaluation import ChatbotEvaluator
from config import config

import logging
import traceback
import time
import random
from typing import Optional
from datetime import datetime

# Configure logging
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="ChatBot Informatika UPN Yogyakarta",
    page_icon="🤖",
    layout="wide",
)

@st.cache_resource
def initialize_ollama():
    """Initialize Ollama server only once per app session"""
    import subprocess
    import requests
    
    try:
        # Check if already running
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            # Pre-warm the model
            dummy_request = {
                "model": "llama3.1:8b",
                "prompt": "test",
                "stream": False,
                "options": {"num_predict": 1}
            }
            requests.post("http://localhost:11434/api/generate", 
                         json=dummy_request, timeout=15)
            return True
    except:
        # Try to start Ollama
        try:
            subprocess.Popen(['ollama', 'serve'], 
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            time.sleep(5)
            
            # Pre-warm after starting
            dummy_request = {
                "model": "llama3.1:8b",
                "prompt": "test",
                "stream": False,
                "options": {"num_predict": 1}
            }
            requests.post("http://localhost:11434/api/generate",
                         json=dummy_request, timeout=15)
            return True
        except:
            return False

# Initialize Ollama once
if "ollama_ready" not in st.session_state:
    with st.spinner("Memulai server Ollama..."):
        st.session_state.ollama_ready = initialize_ollama()
        if st.session_state.ollama_ready:
            st.success("✓ Server Ollama siap!", icon="✅")
            time.sleep(1)
            st.rerun()

# Minimal styling for status indicators only
st.markdown("""
<style>
.status-indicator {
    display: inline-flex;
    align-items: center;
    padding: 0.25rem 0.75rem;
    border-radius: 0.5rem;
    font-size: 0.875rem;
    margin-bottom: 0.5rem;
}

.status-success {
    background-color: rgba(52, 211, 153, 0.2);
    color: rgb(52, 211, 153);
}

.status-error {
    background-color: rgba(239, 68, 68, 0.2);
    color: rgb(239, 68, 68);
}

.status-warning {
    background-color: rgba(251, 191, 36, 0.2);
    color: rgb(251, 191, 36);
}

.metrics-container {
    padding: 10px;
    background-color: rgba(240, 242, 246, 0.4);
    border-radius: 5px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state with memory management optimizations
if "messages" not in st.session_state:
    st.session_state.messages = []

if "response_times" not in st.session_state:
    st.session_state.response_times = []

if "initialized" not in st.session_state:
    st.session_state.initialized = False
    st.session_state.document_store = None
    st.session_state.chatbot = None
    st.session_state.evaluation_results = None
    st.session_state.system_metrics = {
        "avg_response_time": 0,
        "total_queries": 0,
        "cache_hits": 0
    }

# Simple header function without logo
def render_header():
    """Render a simple header with title."""
    st.title("ChatBot Layanan Akademik Informatika UPN Yogyakarta")
    st.caption("Implementasi dengan Large Language Model Llama 3.1 dan Retrieval-Augmented Generation")

# Performance metrics display
def display_performance_metrics():
    """Display system performance metrics in the sidebar."""
    if st.session_state.initialized and hasattr(st.session_state.document_store, 'get_stats'):
        stats = st.session_state.document_store.get_stats()
        
        st.sidebar.subheader("Metrik Performa")
        
        # Display in a clean metrics container
        st.sidebar.markdown('<div class="metrics-container">', unsafe_allow_html=True)
        
        # Document stats
        st.sidebar.markdown("**Dokumen:**")
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Total Chunks", f"{stats.get('total_chunks', 0)}")
        col2.metric("Total Dokumen", f"{stats.get('total_documents', 0)}")
        
        # Retrieval stats
        st.sidebar.markdown("**Retrieval:**")
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Total Queries", f"{stats.get('retrieval_calls', 0)}")
        col2.metric("Cache Hits", f"{stats.get('cache_hits', 0)}")
        
        # Response time
        avg_time = stats.get('avg_retrieval_time', 0)
        if st.session_state.response_times:
            app_avg_time = sum(st.session_state.response_times) / len(st.session_state.response_times)
        else:
            app_avg_time = 0
            
        col1, col2 = st.sidebar.columns(2)
        col1.metric("Waktu Retrieval", f"{avg_time:.2f}s")
        col2.metric("Waktu Respons", f"{app_avg_time:.2f}s")
        
        st.sidebar.markdown('</div>', unsafe_allow_html=True)

# Memory optimization function
def optimize_memory():
    """Perform memory optimization when needed."""
    # Trim chat history if too long
    if len(st.session_state.messages) > config.MAX_HISTORY_LENGTH:
        st.session_state.messages = st.session_state.messages[-config.MAX_HISTORY_LENGTH:]
    
    # Trim response times array
    if len(st.session_state.response_times) > config.MAX_HISTORY_LENGTH:
        st.session_state.response_times = st.session_state.response_times[-config.MAX_HISTORY_LENGTH:]
        
    # Garbage collection
    if config.GARBAGE_COLLECTION_ENABLED:
        gc.collect()

# Chat interface using native Streamlit components
def display_chat_interface():
    """Display a simplified chat interface using native Streamlit components."""
    render_header()
    
    # Memory optimization
    optimize_memory()
    
    # Display chat history using Streamlit's built-in chat message components
    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.write(message["content"])
        else:
            with st.chat_message("assistant"):
                st.write(message["content"])
                
                # Display sources if available
                if "sources" in message and message["sources"]:
                    st.caption("**Sumber Informasi:**")
                    for source in message["sources"]:
                        st.caption(f"- {source}")
                
                # Display response time if available
                if "response_time" in message:
                    st.caption(f"*Waktu respons: {message['response_time']:.2f} detik*")
    
    # Chat input
    if prompt := st.chat_input("Tanyakan sesuatu tentang Informatika UPN..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Force a rerun to display the user message immediately
        st.rerun()

# Response generation function with memory optimization
def handle_response_generation():
    """Process the latest user query and generate a streaming response."""
    # Check if there's a user message that needs a response
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        prompt = st.session_state.messages[-1]["content"]
        
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            if st.session_state.initialized:
                start_time = time.time()
                
                # Detect if this is a listing query for enhanced retrieval
                is_listing = "daftar" in prompt.lower() or "list" in prompt.lower() or "siapa saja" in prompt.lower()
                is_faculty = "dosen" in prompt.lower() or "pengajar" in prompt.lower() or "staff" in prompt.lower()
                
                with st.spinner("Mencari informasi..."):
                    # Get relevant chunks
                    if is_listing and is_faculty and hasattr(st.session_state.document_store, '_get_relevant_chunks_for_listing'):
                        relevant_chunks = st.session_state.document_store._get_relevant_chunks_for_listing(prompt)
                    else:
                        relevant_chunks = st.session_state.document_store.get_relevant_chunks(prompt)
                
                # Container for sources
                sources_container = st.container()
                
                try:
                    # Stream response from LLM
                    response_generator = st.session_state.chatbot.generate_streaming_response(prompt, relevant_chunks)
                    
                    final_sources = []
                    # Process each chunk
                    for text_chunk in response_generator:
                        if isinstance(text_chunk, tuple):
                            # Final return value with sources
                            full_response, final_sources = text_chunk
                            break
                        else:
                            # Regular text chunk
                            full_response += text_chunk
                            # Update displayed message with blinking cursor
                            message_placeholder.markdown(full_response + "▌")
                            # Small delay for animation effect
                            time.sleep(0.01)
                    
                    # Final update without cursor
                    message_placeholder.markdown(full_response)
                    
                    # Display sources if available
                    if final_sources:
                        with sources_container:
                            st.caption("**Sumber Informasi:**")
                            for source in final_sources:
                                st.caption(f"- {source}")
                    
                    # Calculate and display response time
                    response_time = time.time() - start_time
                    st.caption(f"*Waktu respons: {response_time:.2f} detik*")
                    
                    # Add to history
                    st.session_state.response_times.append(response_time)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response,
                        "sources": final_sources,
                        "response_time": response_time
                    })
                    
                    # Memory cleanup
                    del relevant_chunks
                    if config.GARBAGE_COLLECTION_ENABLED:
                        gc.collect()
                        
                except Exception as e:
                    error_message = f"Terjadi kesalahan: {str(e)}\n\nPastikan Ollama berjalan."
                    message_placeholder.markdown(error_message)
                    response_time = time.time() - start_time
                    
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_message,
                        "sources": [],
                        "response_time": response_time
                    })
                
                # Optimize memory
                optimize_memory()
                
            else:
                error_message = "Maaf, sistem belum siap. Silakan periksa status sistem di sidebar."
                message_placeholder.error(error_message)
                
                # Add error message to chat history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": error_message,
                    "sources": []
                })

# Enhanced sidebar with performance metrics
def render_sidebar():
    """Render an enhanced sidebar with performance monitoring."""
    st.sidebar.title("Navigasi")
    
    # Use simple radio buttons for navigation
    options = ["Chat", "Evaluasi", "Dokumen"]
    selected_page = st.sidebar.radio(
        "Pilih halaman:",  # Proper label instead of empty string
        options,
        label_visibility="collapsed"  # Hide the label but keep it for accessibility
    )
    
    # Add separator
    st.sidebar.divider()
    
    # Status section
    st.sidebar.subheader("Status Sistem")
    
    # Check if data directory exists and contains files
    if not os.path.exists(config.DATA_DIR):
        st.sidebar.markdown('<div class="status-indicator status-error">❌ Folder data/ tidak ditemukan</div>', unsafe_allow_html=True)
        os.makedirs(config.DATA_DIR, exist_ok=True)
    elif not any(file.endswith('.pdf') for file in os.listdir(config.DATA_DIR)):
        st.sidebar.markdown('<div class="status-indicator status-error">❌ Tidak ada file PDF di folder data/</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-indicator status-success">✅ Data PDF tersedia</div>', unsafe_allow_html=True)
    
    # Show document store status
    if hasattr(st.session_state, 'document_store') and st.session_state.document_store and hasattr(st.session_state.document_store, 'document_chunks'):
        doc_count = len(st.session_state.document_store.document_chunks) if st.session_state.document_store.document_chunks else 0
        if doc_count > 0:
            st.sidebar.markdown(f'<div class="status-indicator status-success">✅ Dokumen dimuat ({doc_count} bagian)</div>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown('<div class="status-indicator status-error">❌ Tidak ada dokumen yang dimuat</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-indicator status-error">❌ Document store belum diinisialisasi</div>', unsafe_allow_html=True)
    
    # Show Ollama status
    if hasattr(st.session_state, 'chatbot') and st.session_state.chatbot:
        if st.session_state.chatbot.is_connected:
            st.sidebar.markdown(f'<div class="status-indicator status-success">✅ Llama 3.1 siap</div>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown('<div class="status-indicator status-error">❌ Ollama tidak terhubung</div>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="status-indicator status-error">❌ Chatbot belum diinisialisasi</div>', unsafe_allow_html=True)
    
    # Add separator
    st.sidebar.divider()
    
    # Add performance metrics if initialized
    if st.session_state.initialized:
        display_performance_metrics()
    
    # Add separator
    st.sidebar.divider()
    
    # Control buttons
    st.sidebar.subheader("Aksi")
    
    # Add memory usage info
    if st.sidebar.button("📊 Cek Memori"):
        # Simple memory usage estimation
        import psutil
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024
        st.sidebar.info(f"Penggunaan memori: {memory_mb:.1f} MB")
    
    if st.sidebar.button("🔄 Reload Data"):
        with st.spinner("Memuat ulang dokumen..."):
            # Clear cache
            import shutil
            for item in os.listdir(config.CACHE_DIR):
                item_path = os.path.join(config.CACHE_DIR, item)
                if os.path.isfile(item_path):
                    os.unlink(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                
            # Reinitialize document store
            st.session_state.document_store = DocumentStore()
            
            # Force garbage collection
            if config.GARBAGE_COLLECTION_ENABLED:
                gc.collect()
                
            st.rerun()
    
    if st.sidebar.button("🧪 Test Ollama"):
        with st.spinner("Memeriksa koneksi Ollama..."):
            if st.session_state.chatbot:
                st.session_state.chatbot.is_connected = st.session_state.chatbot._test_connection()
                if st.session_state.chatbot.is_connected:
                    st.sidebar.success("✅ Koneksi ke Ollama berhasil")
                else:
                    st.sidebar.error("❌ Tidak dapat terhubung ke Ollama")
                    st.sidebar.info(f"Pastikan Ollama berjalan dengan 'ollama serve'")
    
    if st.sidebar.button("🗑️ Hapus Riwayat Chat"):
        st.session_state.messages = []
        st.session_state.response_times = []
        if st.session_state.chatbot:
            st.session_state.chatbot.clear_conversation_history()
            if hasattr(st.session_state.document_store, 'clear_caches'):
                st.session_state.document_store.clear_caches()
        st.sidebar.success("✅ Riwayat chat dihapus")
        # Force garbage collection
        if config.GARBAGE_COLLECTION_ENABLED:
            gc.collect()
    
    return selected_page

# Document management function
def display_document_management():
    """Display document management interface with native Streamlit components."""
    render_header()
    st.header("Manajemen Dokumen")
    
    # Show available documents
    st.subheader("Dokumen yang Tersedia")
    
    doc_files = []
    if os.path.exists(config.DATA_DIR):
        doc_files = [f for f in os.listdir(config.DATA_DIR) if f.lower().endswith('.pdf')]
    
    if not doc_files:
        st.warning("Tidak ada dokumen PDF yang tersedia. Upload dokumen baru untuk mulai.")
    else:
        # Create a simple dataframe with document info
        doc_data = []
        for filename in doc_files:
            file_path = config.DATA_DIR / filename
            size_kb = os.path.getsize(file_path) / 1024
            mod_time = datetime.fromtimestamp(os.path.getmtime(file_path)).strftime("%Y-%m-%d %H:%M")
            
            doc_data.append({
                "Nama File": filename,
                "Ukuran (KB)": f"{size_kb:.1f}",
                "Terakhir Diubah": mod_time
            })
        
        # Use Streamlit's native dataframe
        doc_df = pd.DataFrame(doc_data)
        st.dataframe(doc_df, use_container_width=True)
    
    # Upload new documents
    st.subheader("Upload Dokumen Baru")
    
    uploaded_files = st.file_uploader("Upload file PDF", type=["pdf"], accept_multiple_files=True)
    
    if uploaded_files:
        uploaded_count = 0
        for uploaded_file in uploaded_files:
            # Save uploaded file
            save_path = config.DATA_DIR / uploaded_file.name
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            uploaded_count += 1
        
        if uploaded_count > 0:
            st.success(f"{uploaded_count} file berhasil diupload")
            
            if st.button("🔄 Reload Dokumen"):
                # Reinitialize document store
                with st.spinner("Memuat ulang dokumen..."):
                    st.session_state.document_store = DocumentStore()
                    # Force garbage collection
                    if config.GARBAGE_COLLECTION_ENABLED:
                        gc.collect()
                    st.rerun()

# Evaluation interface
def display_evaluation_page():
    """
    Menampilkan seluruh antarmuka untuk halaman evaluasi.
    Menggabungkan logika untuk menjalankan evaluasi dan menampilkan hasil.
    """
    render_header()
    st.header("📊 Evaluasi Performa Chatbot")

    st.markdown("---")
    st.subheader("📈 Hasil Evaluasi Terakhir")

    latest_results_path = config.EVALUATION_DIR / "latest_results.json"
    
    results_to_display = None
    if st.session_state.get("evaluation_results"):
        results_to_display = st.session_state.evaluation_results
    elif latest_results_path.exists():
        try:
            with open(latest_results_path, "r", encoding="utf-8") as f:
                results_to_display = json.load(f)
        except Exception as e:
            st.error(f"Gagal memuat hasil evaluasi dari file: {e}")
    
    if results_to_display:
        display_evaluation_results(results_to_display)
    else:
        st.info("🔍 Belum ada hasil evaluasi. Jalankan evaluasi baru untuk melihat metrik.")
    
    st.markdown("---")
    
    st.subheader("🚀 Jalankan Evaluasi Baru")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        num_test_cases = 0
        # FIXED: Use .get() to safely access session_state attributes
        evaluator_instance = st.session_state.get("evaluator")
        if st.session_state.get("initialized") and evaluator_instance:
            num_test_cases = len(evaluator_instance.test_cases)

        max_test_cases = st.selectbox(
            "Jumlah Test Case untuk Dijalankan",
            options=[5, 10, 15, None],
            format_func=lambda x: f"Semua ({num_test_cases})" if x is None else str(x),
            index=0,
            key="eval_test_cases_selector",
            help=f"Pilih jumlah dari {num_test_cases} test case yang tersedia."
        )
        
        if st.button("🚀 Jalankan Evaluasi", type="primary", use_container_width=True):
            run_new_evaluation(max_test_cases)
    
    with col2:
        st.info(
            """
            **Metrik yang Diukur oleh RAGAs:**
            - **Faithfulness:** Apakah jawaban sesuai dengan fakta dari konteks?
            - **Context Precision & Recall:** Keseimbangan antara kelengkapan dan kebersihan konteks.
            - **Answer Relevancy:** Apakah jawaban relevan untuk menjawab pertanyaan?
            
            **Estimasi Waktu:** Proses ini intensif karena setiap metrik memanggil LLM sebagai penilai.
            """
        )
    

def run_new_evaluation(max_test_cases: Optional[int]):
    """
    Fungsi terpisah untuk menjalankan proses evaluasi.
    UPDATED to handle new evaluation system with better error handling.
    """
    if not st.session_state.get("initialized"):
        st.error("❌ Sistem belum diinisialisasi. Silakan muat ulang aplikasi.")
        return
    
    evaluator = st.session_state.get("evaluator")
    if not evaluator or not evaluator.test_cases:
        st.error("❌ Komponen evaluator atau test case tidak ditemukan.")
        return

    num_to_run = max_test_cases if max_test_cases is not None else len(evaluator.test_cases)
    
    # Create progress indicators
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    with st.spinner(f"⚡ Menjalankan evaluasi RAGAs untuk {num_to_run} test case..."):
        try:
            # Clear previous results
            evaluator.clean_evaluation_cache()
            
            # Update progress
            progress_bar.progress(0.1)
            status_text.text("🔄 Memulai evaluasi...")
            
            # Run evaluation with progress tracking
            results = evaluator.run_evaluation(
                st.session_state.chatbot, 
                st.session_state.document_store, 
                max_test_cases
            )
            
            # Update progress
            progress_bar.progress(1.0)
            status_text.text("✅ Evaluasi selesai!")
            
            # Store results
            st.session_state.evaluation_results = results
            
            # Success message with details
            if results and 'detailed_results' in results:
                num_processed = len(results['detailed_results'])
                st.success(f"✅ Evaluasi selesai! {num_processed} test case berhasil diproses.")
                
                # Show quick metrics summary
                if 'metrics' in results:
                    metrics = results['metrics']
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        if 'faithfulness' in metrics:
                            st.metric("Faithfulness", f"{metrics['faithfulness']['mean']:.3f}")
                    
                    with col2:
                        if 'answer_relevancy' in metrics:
                            st.metric("Answer Relevancy", f"{metrics['answer_relevancy']['mean']:.3f}")
                    
                    with col3:
                        if 'token_f1' in metrics:
                            st.metric("Token F1", f"{metrics['token_f1']['mean']:.3f}")
                    
                    with col4:
                        if 'response_time' in metrics:
                            st.metric("Avg Response Time", f"{metrics['response_time']['mean']:.2f}s")
            else:
                st.warning("⚠️ Evaluasi selesai tetapi tidak ada hasil yang dihasilkan.")
                
            # Clean up progress indicators
            progress_bar.empty()
            status_text.empty()
            
            # Force rerun to show results
            st.rerun()
            
        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Evaluasi gagal: {str(e)}")
            
            # Show detailed error in expander
            with st.expander("🔍 Detail Error"):
                st.code(traceback.format_exc())
                
            # Suggest solutions
            st.info("""
            **Kemungkinan Solusi:**
            1. Pastikan Ollama berjalan dengan `ollama serve`
            2. Periksa apakah model Llama 3.1 sudah ter-pull
            3. Periksa koneksi internet untuk download model embedding
            4. Restart aplikasi jika masalah berlanjut
            """)

def display_evaluation_results(results: Dict[str, Any]):
    """
    Menampilkan hasil evaluasi yang terstruktur dengan baik.
    UPDATED to handle new result structure.
    """
    try:
        # Extract timestamp and basic info
        timestamp_str = results.get('timestamp', 'N/A')
        try:
            timestamp = datetime.fromisoformat(timestamp_str).strftime('%d %B %Y, %H:%M:%S')
        except (ValueError, TypeError):
            timestamp = timestamp_str

        # Header with summary
        st.success(f"✅ **Hasil Evaluasi:** {timestamp}")
        
        # Quick stats
        total_cases = results.get('test_cases', 0)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Test Cases", total_cases)
        
        with col2:
            # Calculate success rate
            detailed_results = results.get('detailed_results', [])
            if detailed_results:
                success_count = sum(1 for r in detailed_results if r.get('metrics', {}).get('faithfulness', 0) > 0)
                success_rate = success_count / len(detailed_results) * 100
                st.metric("Success Rate", f"{success_rate:.1f}%")
        
        with col3:
            # Average response time
            metrics = results.get('metrics', {})
            if 'response_time' in metrics:
                avg_time = metrics['response_time']['mean']
                st.metric("Avg Response Time", f"{avg_time:.2f}s")
        
        # Main content tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Ringkasan Metrik", "📈 Visualisasi", "📋 Detail per Test Case", "📁 Unduh"])

        with tab1:
            display_metrics_summary(metrics)
            
        with tab2:
            display_visualizations()
            
        with tab3:
            display_detailed_results(results.get('detailed_results', []))
            
        with tab4:
            display_download_options(results)

    except Exception as e:
        st.error("❌ Terjadi kesalahan saat menampilkan hasil evaluasi.")
        with st.expander("🔍 Detail Error"):
            st.code(traceback.format_exc())

def display_metrics_summary(metrics: Dict[str, Any]):
    """
    Menampilkan ringkasan metrik dengan tampilan yang lebih bersih tanpa delta.
    """
    st.subheader("📊 Ringkasan Metrik")
    
    # Metrik Inti RAGAs
    st.markdown("### 🎯 Metrik Kontekstual & Relevansi")
    ragas_metrics = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
    
    cols = st.columns(len(ragas_metrics))
    for i, metric in enumerate(ragas_metrics):
        if metric in metrics and metrics[metric]:
            with cols[i]:
                mean_val = metrics[metric]['mean']
                
                # Menampilkan metrik tanpa delta untuk tampilan yang lebih bersih
                st.metric(
                    label=metric.replace('_', ' ').title(),
                    value=f"{mean_val:.3f}"
                )

    # Metrik Tradisional
    st.markdown("### 📝 Metrik Akurasi Teks")
    trad_cols = st.columns(3)
    
    traditional_metrics = [
        ("token_f1", "Token F1"),
        ("bleu", "BLEU"),
        ("robustness", "Robustness")
    ]
    
    for i, (metric, label) in enumerate(traditional_metrics):
        if metric in metrics and metrics[metric]:
            with trad_cols[i]:
                mean_val = metrics[metric]['mean']
                
                # Menampilkan metrik tanpa delta
                st.metric(
                    label=label,
                    value=f"{mean_val:.3f}"
                )

    # Metrik ROUGE
    if 'rouge' in metrics and metrics['rouge']:
        st.markdown("### 🔍 ROUGE Metrics")
        rouge_cols = st.columns(3)
        
        rouge_metrics = [
            ("rouge-1", "ROUGE-1"),
            ("rouge-2", "ROUGE-2"), 
            ("rouge-l", "ROUGE-L")
        ]
        
        for i, (metric, label) in enumerate(rouge_metrics):
            if metric in metrics['rouge']:
                with rouge_cols[i]:
                    mean_val = metrics['rouge'][metric]['mean']
                    
                    # Menampilkan metrik tanpa delta
                    st.metric(
                        label=label,
                        value=f"{mean_val:.3f}"
                    )

    # Metrik Keadilan (Fairness)
    if 'fairness' in metrics and metrics['fairness']:
        st.markdown("### ⚖️ Metrik Kinerja & Konsistensi Sistem")
        fairness = metrics['fairness']
        
        fair_cols = st.columns(2)
        with fair_cols[0]:
            variance = fairness.get('fairness_variance', 0)
            st.metric("Variance Antar Kategori", f"{variance:.4f}")
        
        with fair_cols[1]:
            gap = fairness.get('min_max_gap', 0)
            st.metric("Gap Min-Max", f"{gap:.3f}")
        
        # Skor per kategori
        if 'category_scores' in fairness and fairness['category_scores']:
            st.markdown("**Performa per Kategori:**")
            category_df = pd.DataFrame([
                {"Kategori": cat, "Skor": score}
                for cat, score in fairness['category_scores'].items()
            ])
            
            # Urutkan berdasarkan skor menurun
            category_df = category_df.sort_values('Skor', ascending=False)
            
            # Tampilkan sebagai dataframe dengan gaya
            st.dataframe(
                category_df.style.format({"Skor": "{:.3f}"}),
                use_container_width=True
            )

def display_visualizations():
    """Display evaluation visualizations."""
    st.subheader("📈 Visualisasi Hasil")
    
    vis_dir = config.EVALUATION_VISUALIZATIONS_DIR
    
    # Check for available visualizations
    available_charts = []
    chart_files = [
        ("latest_ragas_metrics.png", "Metrik RAGAs"),
        ("latest_traditional_metrics.png", "Metrik Tradisional"),
        ("latest_category_performance.png", "Performa per Kategori")
    ]
    
    for filename, title in chart_files:
        chart_path = vis_dir / filename
        if chart_path.exists():
            available_charts.append((chart_path, title))
    
    if available_charts:
        # Display charts in columns
        if len(available_charts) <= 2:
            cols = st.columns(len(available_charts))
            for i, (path, title) in enumerate(available_charts):
                with cols[i]:
                    st.image(str(path), caption=title, use_container_width=True)
        else:
            # Display in rows for 3+ charts
            for i in range(0, len(available_charts), 2):
                cols = st.columns(2)
                for j in range(2):
                    if i + j < len(available_charts):
                        path, title = available_charts[i + j]
                        with cols[j]:
                            st.image(str(path), caption=title, use_container_width=True)
    else:
        st.info("📊 Visualisasi belum tersedia. Jalankan evaluasi untuk menghasilkan grafik.")

def display_detailed_results(detailed_results: List[Dict]):
    """Display detailed results per test case."""
    st.subheader("📋 Detail per Test Case")
    
    if not detailed_results:
        st.info("Tidak ada detail hasil yang tersedia.")
        return
    
    # Filter options
    col1, col2 = st.columns(2)
    
    with col1:
        # Category filter
        categories = list(set(r.get('category', 'umum') for r in detailed_results))
        selected_categories = st.multiselect(
            "Filter Kategori:",
            categories,
            default=categories
        )
    
    with col2:
        # Sort options
        sort_by = st.selectbox(
            "Urutkan berdasarkan:",
            ["faithfulness", "answer_relevancy", "token_f1", "response_time"],
            index=0
        )
    
    # Filter and sort results
    filtered_results = [
        r for r in detailed_results 
        if r.get('category', 'umum') in selected_categories
    ]
    
    if sort_by in ['faithfulness', 'answer_relevancy', 'token_f1', 'response_time']:
        filtered_results.sort(
            key=lambda x: x.get('metrics', {}).get(sort_by, 0),
            reverse=True
        )
    
    # Display results
    for i, result in enumerate(filtered_results):
        with st.expander(f"Test Case {i+1}: {result.get('query', 'N/A')[:100]}..."):
            
            # Basic info
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Kategori:** {result.get('category', 'umum')}")
                st.write(f"**Waktu Respons:** {result.get('response_time', 0):.2f}s")
            
            with col2:
                metrics = result.get('metrics', {})
                st.write(f"**Faithfulness:** {metrics.get('faithfulness', 0):.3f}")
                st.write(f"**Token F1:** {metrics.get('token_f1', 0):.3f}")
            
            # Question and answers
            st.write("**Pertanyaan:**")
            st.write(result.get('query', 'N/A'))
            
            st.write("**Jawaban yang Diharapkan:**")
            st.write(result.get('expected_answer', 'N/A'))
            
            st.write("**Jawaban yang Dihasilkan:**")
            st.write(result.get('generated_answer', 'N/A'))
            
            # Sources
            sources = result.get('sources', [])
            if sources:
                st.write("**Sumber:**")
                for source in sources:
                    st.write(f"- {source}")
            
            # Detailed metrics
            if st.checkbox(f"Tampilkan metrik detail", key=f"metrics_{i}"):
                metrics_df = pd.DataFrame([
                    {"Metrik": k, "Nilai": v}
                    for k, v in metrics.items()
                    if not isinstance(v, dict)
                ])
                st.dataframe(metrics_df)

def display_download_options(results: Dict[str, Any]):
    """Display download options for results."""
    st.subheader("📁 Unduh Hasil")
    
    # JSON download
    results_json = json.dumps(results, indent=2, ensure_ascii=False)
    st.download_button(
        label="📄 Unduh Hasil Lengkap (JSON)",
        data=results_json,
        file_name=f"evaluation_results_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
        mime="application/json"
    )
    
    # CSV download for summary
    if 'detailed_results' in results:
        # Create summary CSV
        csv_data = []
        for result in results['detailed_results']:
            metrics = result.get('metrics', {})
            csv_data.append({
                'Query': result.get('query', ''),
                'Category': result.get('category', ''),
                'Faithfulness': metrics.get('faithfulness', 0),
                'Answer_Relevancy': metrics.get('answer_relevancy', 0),
                'Token_F1': metrics.get('token_f1', 0),
                'BLEU': metrics.get('bleu', 0),
                'Response_Time': result.get('response_time', 0)
            })
        
        csv_df = pd.DataFrame(csv_data)
        csv_string = csv_df.to_csv(index=False)
        
        st.download_button(
            label="📊 Unduh Ringkasan (CSV)",
            data=csv_string,
            file_name=f"evaluation_summary_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
    
    # Visualization download
    st.markdown("**Unduh Visualisasi:**")
    vis_dir = config.EVALUATION_VISUALIZATIONS_DIR
    
    chart_files = [
        ("latest_ragas_metrics.png", "Metrik RAGAs"),
        ("latest_traditional_metrics.png", "Metrik Tradisional"),
        ("latest_category_performance.png", "Performa Kategori")
    ]
    
    for filename, title in chart_files:
        chart_path = vis_dir / filename
        if chart_path.exists():
            with open(chart_path, "rb") as f:
                st.download_button(
                    label=f"🖼️ {title}",
                    data=f.read(),
                    file_name=filename,
                    mime="image/png"
                )

def initialize_system():
    if not st.session_state.get("initialized"):
        with st.spinner("Menginisialisasi komponen sistem..."):
            try:
                if not st.session_state.get('document_store'):
                    st.session_state.document_store = DocumentStore()
                if not st.session_state.get('chatbot'):
                    st.session_state.chatbot = AcademicChatbot()
                if not st.session_state.get('evaluator'):
                    st.session_state.evaluator = ChatbotEvaluator()
                st.session_state.initialized = True
            except Exception as e:
                st.error(f"Gagal menginisialisasi sistem: {e}")
                traceback.print_exc()
                return False
    return True

# Main application logic
def main():
    # Initialize system components
    system_ready = initialize_system()
    
    # Render sidebar and get selected page
    selected_page = render_sidebar()
    
    # Display content based on selected page
    if selected_page == "Chat":
        display_chat_interface()
        # Check if we need to generate a response
        if system_ready and st.session_state.messages and st.session_state.messages[-1]["role"] == "user" and not any(msg.get("role") == "assistant" for msg in st.session_state.messages[-1:]):
            handle_response_generation()
    
    elif selected_page == "Evaluasi":
        display_evaluation_page()
    
    elif selected_page == "Dokumen":
        display_document_management()
    
    # Periodic garbage collection
    if config.GARBAGE_COLLECTION_ENABLED and random.random() < 0.1:  # 10% chance each render
        gc.collect()

if __name__ == "__main__":
    # Add import for random that we use in periodic GC
    import random
    main()