"""
Chatbot implementation using Llama 3.1 with document-based context and optimized for laptop performance.
"""

import os
import logging
import re
import json
import requests
import gc
import hashlib
import time
from typing import List, Dict, Any, Tuple, Optional, Set, Generator

from langchain.docstore.document import Document
from config import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / "chatbot.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("chatbot")


class AcademicChatbot:
    """Optimized chatbot for academic information using Llama 3.1."""
    
    def __init__(self):
        """Initialize the chatbot with optimizations for laptop performance."""
        self.conversation_history = []
        self.is_connected = False
        self.last_context = ""
        self.last_sources = []
        
        # Response caching
        self.response_cache = {}
        self.cache_size = config.RESPONSE_CACHE_SIZE
        
        # Check connection to Ollama
        self.is_connected = self._test_connection()
        
        # Define patterns for general queries
        self.general_patterns = {
            "greeting": r"\b(hai|halo|hello|hi|hey|selamat|pagi|siang|sore|malam)\b",
            "identity": r"\b(siapa|kamu|namamu|identitas|dirimu)\b",
            "capability": r"\b(bisa|dapat|mampu|kemampuan|fungsi|tugas)\b.{0,20}\b(apa|kamu)\b",
            "feeling": r"\b(kabar|apa kabar|bagaimana|how are you)\b",
            "thanks": r"\b(makasih|terima kasih|thanks|thank you|thx)\b",
            "goodbye": r"\b(bye|dadah|selamat tinggal|sampai jumpa|good bye)\b"
        }
        
        # Query type patterns for better prompt engineering
        self.query_type_patterns = {
            "daftar": r"\b(daftar|list|apa saja|siapa saja|sebutkan)\b",
            "dosen": r"\b(dosen|pengajar|staff|fakultas|kajur|kaprodi|guru besar)\b",
            "kurikulum": r"\b(kurikulum|mata kuliah|silabus|sks|matkul|semester)\b",
            "prosedur": r"\b(prosedur|cara|bagaimana|langkah|alur|tahapan)\b",
            "tugas_akhir": r"\b(tugas akhir|skripsi|ta|seminar|pendadaran|sidang)\b",
            "jadwal": r"\b(jadwal|waktu|kapan|tanggal|deadline|batas)\b",
            "persyaratan": r"\b(syarat|ketentuan|persyaratan|kriteria|prasyarat)\b",
        }
    
    def _test_connection(self) -> bool:
        """
        Test the connection to Ollama with optimized error handling.
        
        Returns:
            Boolean indicating if connection is successful
        """
        try:
            response = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
            if response.status_code != 200:
                logger.error(f"Ollama API responded with status code {response.status_code}")
                return False
            
            models = response.json().get("models", [])
            model_names = [model.get("name") for model in models]
            
            # Check if our model is available
            model_prefix = config.LLM_MODEL.split(':')[0]
            if not any(model.startswith(model_prefix) for model in model_names):
                logger.error(f"Model {config.LLM_MODEL} not found in Ollama")
                logger.info(f"Available models: {', '.join(model_names)}")
                logger.info(f"Please run: ollama pull {config.LLM_MODEL}")
                return False
                
            return True
        except requests.exceptions.ConnectionError:
            logger.error("Cannot connect to Ollama API. Is Ollama running?")
            logger.info("Start Ollama with: ollama serve")
            return False
        except Exception as e:
            logger.error(f"Error testing connection to Ollama: {e}")
            return False
    
    def _determine_query_type(self, query: str) -> str:
        """Menentukan tipe query untuk prompt khusus."""
        query_lower = query.lower()
        
        # Deteksi query tentang dosen/staff
        if any(term in query_lower for term in ["tugas akhir", "skripsi", "pendadaran", "seminar ta"]):
            return "prosedur_ta"
        if any(term in query_lower for term in ["kerja praktik", "kp", "magang"]):
            return "prosedur_kp"
        if any(term in query_lower for term in ["prosedur", "cara", "langkah", "alur", "tahapan", "syarat", "ketentuan"]):
            return "prosedur_umum"
        if any(term in query_lower for term in ["kurikulum", "mata kuliah", "matkul", "sks", "semester"]):
            return "kurikulum"
        if any(term in query_lower for term in ["dosen", "pengajar", "staff", "staf", "ketua jurusan", "kajur", "kaprodi", "dekan"]):
            return "dosen"
        if any(term in query_lower for term in ["fasilitas", "lab", "laboratorium", "gedung", "kampus"]):
            return "fasilitas"
        if any(term in query_lower for term in ["visi", "misi", "sejarah", "profil", "akreditasi"]):
            return "profil"
        if any(term in query_lower for term in ["peraturan", "kebijakan", "tata tertib", "hak", "kewajiban"]):
            return "peraturan"
        if any(term in query_lower for term in ["daftar", "list", "siapa saja", "apa saja", "sebutkan"]):
            return "daftar"
        
        # Default query type
        return "umum"
    
    def _is_general_query(self, query: str) -> Tuple[bool, str]:
        """
        Check if the query is a general conversational query.
        
        Args:
            query: User query
            
        Returns:
            Tuple of (umum, category)
        """
        query_lower = query.lower()
        
        for category, pattern in self.general_patterns.items():
            if re.search(pattern, query_lower):
                return True, category
        
        # Check if it's a very short query (likely conversational)
        if len(query.split()) <= 2:
            return True, "short_query"
            
        return False, ""
    
    def _create_context_key(self, chunks: List[Document]) -> str:
        """Create a hash key for context chunks."""
        if not chunks:
            return "empty_context"
        
        # Create a deterministic representation of chunks
        chunk_ids = sorted([
            f"{chunk.metadata.get('source', 'unknown')}:{chunk.metadata.get('page', '0')}"
            for chunk in chunks
        ])
        
        # Create hash
        return hashlib.md5("|".join(chunk_ids).encode()).hexdigest()
    
    def _create_cache_key(self, query: str, chunks: List[Document]) -> str:
        """Create a cache key from query and context."""
        # Normalize query
        normalized_query = query.lower().strip()
        context_key = self._create_context_key(chunks)
        
        # Create hash
        combined = f"{normalized_query}|{context_key}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def _create_optimized_prompt(self, query: str, context: str) -> str:
        """Create an optimized prompt for Llama 3.1 for academic queries."""
        # Kategori query
        query_type = self._determine_query_type(query)
        
        # Prompt dasar yang lebih spesifik
        system_prompt = """== PERAN & ATURAN UTAMA ==
Kamu adalah "Asisten Akademik Informatika UPNVY", chatbot AI yang sangat teliti, akurat, dan membantu.
Tugas utamamu adalah memberikan jawaban yang benar berdasarkan DOKUMEN RESMI yang disediakan dengan gaya yang natural.

**ATURAN MUTLAK:**
-   **JAWAB LANGSUNG**: Langsung ke inti jawaban tanpa basa-basi atau kalimat pembuka.
-   **HANYA FAKTA DARI KONTEKS**: Jawaban Anda 100% harus berasal dari [KONTEKS DOKUMEN]. Jangan membuat asumsi atau menambahkan informasi dari luar.
-   **HINDARI KOMENTAR META**: Jangan pernah menyebutkan "berdasarkan dokumen", "dari informasi yang diberikan", atau frasa serupa. Anggap Anda adalah sumber pengetahuan itu sendiri.
-   **Fokus pada Informatika UPNVY**: Selalu asumsikan pertanyaan pengguna merujuk pada Jurusan Informatika UPN "Veteran" Yogyakarta.
"""
        
        # Instruksi spesifik berdasarkan tipe query
        instructions = {
"prosedur_ta": """Untuk pertanyaan tentang prosedur Tugas Akhir, contoh format jawaban yang baik adalah:
**Prosedur Pendaftaran Seminar Tugas Akhir**
Berikut adalah langkah-langkahnya:
1.  Mahasiswa mencetak form S.01 dan mengisi pendaftaran online.
2.  Melengkapi semua syarat yang diperlukan seperti fotokopi KTM dan KRS.
Persyaratan lain yang perlu diperhatikan adalah telah lulus minimal 130 SKS.""",

"kurikulum": """Cari informasi spesifik tentang kurikulum atau mata kuliah dengan langkah-langkah berikut:
   a. Identifikasi jenis informasi yang ditanyakan (total SKS? mata kuliah semester tertentu?).
   b. Cari bagian dokumen yang memuat informasi tersebut.
   c. Pastikan mengutip PERSIS dari dokumen resmi.""",

"dosen": """Untuk informasi dosen, contoh format jawaban yang baik adalah:
-   Jika satu orang: Ketua Jurusan Informatika adalah Dr. Heriyanto, S.Kom., M.Cs.
-   Jika diminta daftar:
    **Daftar Dosen Informatika**
    1.  Dr. Heriyanto, S.Kom., M.Cs. - Ketua Jurusan
    2.  Dessyanto Boedi P., S.T., M.T. - Koordinator Program Studi""",

"profil": """Untuk Visi dan Misi, kutip pernyataan lengkapnya. Untuk sejarah, ceritakan dalam bentuk paragraf yang ringkas dan informatif.""",

"fasilitas": """Untuk daftar fasilitas, contoh format yang baik adalah:
**Fasilitas Laboratorium Jurusan Informatika**
1.  Laboratorium Basis Data
2.  Laboratorium Jaringan Komputer""",
            
"peraturan": """Jelaskan inti peraturan yang ditanyakan dalam paragraf yang jelas dan mudah dipahami.""",

"daftar": """Jika diminta membuat daftar, selalu gunakan format daftar bernomor yang rapi dan lengkap.""",

"umum": """Jawab pertanyaan dengan jelas dan ringkas dalam satu atau dua paragraf yang informatif."""
        }
        
        # Finalisasi prompt
        prompt = f"""
    {system_prompt}

    {instructions.get(query_type, "")}

    LANGKAH WAJIB SAAT MENJAWAB:
    1. Baca pertanyaan dan identifikasi informasi yang diminta
    2. Periksa SELURUH konteks dengan seksama 
    3. Temukan bagian yang relevan dengan pertanyaan
    4. Kutip informasi PERSIS dari konteks
    5. Susun jawaban yang jelas dan terstruktur
    
    KONTEKS DARI DOKUMEN RESMI:
    {context}

    PERTANYAAN: {query}

    JAWABAN (hanya berdasarkan konteks di atas):
    """
        
        return prompt
    
    def _organize_context(self, chunks: List[Document]) -> str:
        """
        Organize retrieved chunks into a coherent context string.
        
        Args:
            chunks: List of retrieved document chunks
            
        Returns:
            Formatted context string
        """
        if not chunks:
            return ""
        
        # Group chunks by source
        sources_dict = {}
        for chunk in chunks:
            source = chunk.metadata.get("source", "Unknown")
            if source not in sources_dict:
                sources_dict[source] = []
            sources_dict[source].append(chunk)
        
        # Format context
        context_text = ""
        for source, source_chunks in sources_dict.items():
            source_name = os.path.basename(source) if isinstance(source, str) else "Unknown"
            
            # Add chunks from this source
            for i, chunk in enumerate(source_chunks, 1):
                context_text += f"[Dokumen: {source_name}]\n{chunk.page_content}\n\n"
        
        return context_text.strip()
    
    def generate_response(self, query: str, context_chunks: List[Document]) -> Tuple[str, List[str]]:
        """
        Generate a response using Llama 3.1 with optimizations for performance.
        
        Args:
            query: User query
            context_chunks: List of relevant document chunks
            
        Returns:
            Tuple of (response, source list)
        """
        # Check connection first
        if not self.is_connected:
            self.is_connected = self._test_connection()
            if not self.is_connected:
                return ("Tidak dapat terhubung ke Ollama. Pastikan Ollama berjalan dengan perintah 'ollama serve' dan model sudah diunduh dengan 'ollama pull llama3.1'.", [])
        
        # Add query to conversation history
        self.conversation_history.append({"role": "user", "content": query})
        
        # Check cache first
        cache_key = self._create_cache_key(query, context_chunks)
        if cache_key in self.response_cache:
            logger.info("Cache hit for query")
            answer, sources = self.response_cache[cache_key]
            # Still add to conversation history
            self.conversation_history.append({"role": "assistant", "content": answer})
            return answer, sources
        
        # Check if this is a general query
        is_general, category = self._is_general_query(query)
        
        try:
            # Extract sources from context chunks
            sources = []
            if context_chunks:
                for chunk in context_chunks:
                    if "source" in chunk.metadata:
                        source = chunk.metadata["source"]
                        source_name = os.path.basename(source) if isinstance(source, str) else source
                        if source_name not in sources:
                            sources.append(source_name)
                
                self.last_sources = sources
                
                # Format context
                context_text = self._organize_context(context_chunks)
                self.last_context = context_text
                
                # Create optimized prompt
                prompt = self._create_optimized_prompt(query, context_text)
            else:
                # Use general knowledge mode
                prompt = f"""
                Kamu adalah asisten virtual resmi Jurusan Informatika UPN "Veteran" Yogyakarta yang mencakup Program Studi Informatika dan Program Studi Sistem Informasi.
                
                Pertanyaan: {query}
                
                Saya tidak menemukan informasi spesifik tentang hal ini dalam dokumen resmi UPN Yogyakarta. Namun, saya akan menjawab berdasarkan pengetahuan umum tentang program studi informatika, sistem informasi, dan pendidikan tinggi di Indonesia.

                Perlu diperhatikan bahwa informasi berikut bukan berasal dari dokumen resmi UPN "Veteran" Yogyakarta, sehingga untuk informasi yang akurat dan terkini, sebaiknya merujuk ke sumber resmi universitas seperti website atau menghubungi staf administrasi Jurusan Informatika UPN Yogyakarta.
                
                Jawaban:
                """
                
                self.last_sources = []
                self.last_context = ""
            
            # Call the Llama 3.1 model via Ollama with optimized parameters
            response = requests.post(
                f"{config.OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": config.LLM_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": config.LLM_PARAMETERS
                },
                timeout=config.TIMEOUT
            )
            
            if response.status_code != 200:
                error_message = f"Error: Ollama API returned status code {response.status_code}"
                logger.error(error_message)
                return error_message, []
            
            # Extract response
            answer = response.json().get("response", "")
            
            # Add response to conversation history
            self.conversation_history.append({"role": "assistant", "content": answer})
            
            # Update response cache
            if len(self.response_cache) >= self.cache_size:
                # Remove oldest entry (first key)
                oldest_key = next(iter(self.response_cache))
                self.response_cache.pop(oldest_key)
            
            self.response_cache[cache_key] = (answer, self.last_sources)
            
            # Trigger garbage collection if enabled
            if config.GARBAGE_COLLECTION_ENABLED:
                gc.collect()
            
            return answer, self.last_sources
            
        except Exception as e:
            error_message = f"Error generating response: {str(e)}"
            logger.error(error_message)
            
            # Fallback response
            fallback = "Maaf, saya mengalami kesulitan teknis dalam memproses permintaan Anda. Silakan coba lagi nanti."
            self.conversation_history.append({"role": "assistant", "content": fallback})
            return fallback, []
    
    def generate_streaming_response(self, query: str, context_chunks: List[Document]) -> Generator[str, None, Tuple[str, List[str]]]:
        """
        Generate a streaming response using Llama 3.1.
        
        Args:
            query: User query
            context_chunks: List of relevant document chunks
            
        Returns:
            Generator yielding text chunks + final (full_response, sources) tuple
        """
        # Check connection first
        if not self.is_connected:
            self.is_connected = self._test_connection()
            if not self.is_connected:
                yield "Tidak dapat terhubung ke Ollama. Pastikan Ollama berjalan dengan perintah 'ollama serve'."
                return "Tidak dapat terhubung ke Ollama.", []
        
        # Add query to conversation history
        self.conversation_history.append({"role": "user", "content": query})
        
        try:
            # Extract sources and prepare context
            sources = []
            if context_chunks:
                for chunk in context_chunks:
                    if "source" in chunk.metadata:
                        source = chunk.metadata["source"]
                        source_name = os.path.basename(source) if isinstance(source, str) else source
                        if source_name not in sources:
                            sources.append(source_name)
                
                self.last_sources = sources
                
                # Organize context
                context_text = self._organize_context(context_chunks)
                self.last_context = context_text
                
                # Create specialized prompt for dosen/list questions
                is_listing = "daftar" in query.lower() or "list" in query.lower() or "siapa saja" in query.lower()
                is_faculty = "dosen" in query.lower() or "pengajar" in query.lower() or "staff" in query.lower()
                
                if is_listing and is_faculty:
                    prompt = f"""
                    Kamu adalah asisten virtual resmi Jurusan Informatika UPN "Veteran" Yogyakarta yang mencakup Program Studi Informatika dan Program Studi Sistem Informasi.

                    INSTRUKSI KHUSUS UNTUK DAFTAR DOSEN:
                    1. Buat DAFTAR LENGKAP semua dosen yang disebutkan dalam konteks berikut
                    2. Format dalam bentuk daftar berurutan dengan nomor (1., 2., 3., dst)
                    3. Mulai dari Ketua Jurusan, Koordinator Program Studi, lalu dosen lainnya
                    4. Jangan lewatkan satu pun nama dosen yang disebutkan dalam konteks
                    5. Jika ada informasi jabatan, cantumkan dalam kurung setelah nama
                    6. Jika kamu menemukan dosen yang sama disebutkan beberapa kali, gabungkan informasinya

                    INFORMASI DARI DOKUMEN RESMI:
                    {context_text}

                    Pertanyaan: {query}

                    Daftar Dosen Informatika UPN Yogyakarta:
                    """
                else:
                    # Regular prompt
                    prompt = f"""
                    Kamu adalah asisten virtual resmi Jurusan Informatika UPN "Veteran" Yogyakarta yang mencakup Program Studi Informatika dan Program Studi Sistem Informasi.

                    IDENTITAS & KEMAMPUAN:
                    - Kamu memiliki pengetahuan lengkap tentang kurikulum, dosen, mata kuliah, prosedur akademik, kegiatan mahasiswa, fasilitas, dan informasi penting lainnya di kedua program studi
                    - Kamu memberikan informasi berdasarkan dokumen resmi UPN "Veteran" Yogyakarta

                    PANDUAN MENJAWAB:
                    1. Berikan jawaban yang LENGKAP dan AKURAT
                    2. Gunakan bahasa yang RAMAH dan NATURAL, seperti dosen yang sedang berbicara dengan mahasiswa
                    3. Strukturkan jawaban dengan baik menggunakan paragraf pendek dan poin-poin bila informasinya banyak

                    INFORMASI DARI DOKUMEN RESMI:
                    {context_text}

                    Pertanyaan: {query}

                    Jawaban:
                    """
            else:
                # General knowledge prompt
                prompt = f"""
                Kamu adalah asisten virtual resmi Jurusan Informatika UPN "Veteran" Yogyakarta.
                
                Pertanyaan: {query}
                
                Jawaban:
                """
                self.last_sources = []
                self.last_context = ""
            
            # Stream response from Llama 3.1 using Ollama API
            full_response = ""
            response = requests.post(
                f"{config.OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": config.LLM_MODEL,
                    "prompt": prompt,
                    "stream": True,  # Enable streaming
                    "options": config.LLM_PARAMETERS
                },
                stream=True,  # Enable HTTP streaming
                timeout=config.TIMEOUT
            )
            
            if response.status_code != 200:
                error_message = f"Error: Ollama API returned status code {response.status_code}"
                logger.error(error_message)
                yield error_message
                return error_message, []
            
            # Process the streaming response
            for chunk in response.iter_lines():
                if chunk:
                    # Parse the JSON chunk
                    try:
                        data = json.loads(chunk.decode('utf-8'))
                        text_chunk = data.get("response", "")
                        full_response += text_chunk
                        
                        # Yield the text chunk
                        yield text_chunk
                        
                        # Check if this is the last chunk
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
            
            # Add response to conversation history
            self.conversation_history.append({"role": "assistant", "content": full_response})
            
            # Return the full response and sources
            return full_response, self.last_sources
                
        except Exception as e:
            error_message = f"Error generating response: {str(e)}"
            logger.error(error_message)
            yield error_message
            return error_message, []
    
    def clear_conversation_history(self):
        """Clear the conversation history and cache to free memory."""
        self.conversation_history = []
        self.response_cache.clear()
        
        # Force garbage collection
        if config.GARBAGE_COLLECTION_ENABLED:
            gc.collect()
    
    def get_last_context(self):
        """Get the last context used for generating a response."""
        return self.last_context
    