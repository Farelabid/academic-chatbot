"""
Updated Configuration for Robust Evaluation System
Optimized for gaming laptop specs (32GB RAM, 8GB VRAM)
"""
import json
from pathlib import Path
import torch
import os

class Config:
    """Enhanced system configuration for the academic chatbot with robust evaluation."""
    
    # Path settings
    BASE_DIR = Path(__file__).parent.absolute()
    DATA_DIR = BASE_DIR / "data"
    CACHE_DIR = BASE_DIR / "cache"
    LOGS_DIR = BASE_DIR / "logs"
    EVALUATION_DIR = BASE_DIR / "evaluation"
    EVALUATION_VISUALIZATIONS_DIR = EVALUATION_DIR / "visualizations"

    # Create directories
    for directory in [DATA_DIR, CACHE_DIR, LOGS_DIR, EVALUATION_DIR, EVALUATION_VISUALIZATIONS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # Document processing (optimized for gaming laptop)
    CHUNK_SIZE = 600  # Balanced for context and retrieval
    CHUNK_OVERLAP = 100  # Increased overlap for better context
    MAX_CHUNKS_PER_DOC = 200  # Increased for gaming laptop capability

    # Embedding settings (optimized for better performance)
    EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
    EMBEDDING_FALLBACK_MODELS = [
        "paraphrase-multilingual-MiniLM-L12-v2",
        "distiluse-base-multilingual-cased-v1",
        "sentence-transformers/all-MiniLM-L6-v2",
        None  # Final fallback
    ]
    EMBEDDING_DIMENSION = 384
    USE_CUDA = torch.cuda.is_available()
    DEVICE = "cuda" if USE_CUDA else "cpu"
    EMBEDDING_BATCH_SIZE = 128  # Increased for gaming laptop

    # Retrieval settings (optimized for accuracy)
    TOP_K = 10
    BM25_WEIGHT = 0.3
    SEMANTIC_WEIGHT = 0.7
    USE_BM25 = True
    USE_SEMANTIC = True
    USE_DYNAMIC_WEIGHTS = False

    # Context relevance weights
    CONTEXT_RELEVANCE_WEIGHTS = {"keyword": 0.5, "semantic": 0.5}
    FAITHFULNESS_WEIGHTS = {"word_coverage": 0.3, "ngram": 0.2, "semantic": 0.5}

    # LLM settings (optimized for gaming laptop)
    LLM_MODEL = "llama3.1:8b"
    TIMEOUT = 180  # Extended timeout for gaming laptop
    
    # Main LLM parameters
    LLM_PARAMETERS = {
        "temperature": 0.3,
        "top_p": 0.9,
        "top_k": 40,
        "num_predict": 2048, 
        "repeat_penalty": 1.1,
        "num_ctx": 4096,  
        "keep_alive": 600,  # 10 minutes keep alive
    }

    # RAGAs evaluation parameters (heavily optimized for stability)
    LLM_EVALUATION_PARAMETERS = {
        "temperature": 0.1,  # Very low for consistent evaluation
        "top_p": 0.8,  # Reduced for more focused responses
        "top_k": 20,  # Reduced for consistency
        "num_predict": 1024,  # Sufficient for evaluation
        "repeat_penalty": 1.1,
        "num_ctx": 4096,  # Sufficient context for evaluation
        "keep_alive": 600,  # Keep warm during evaluation
        "stop": ["</s>", "[/INST]", "###", "Assistant:", "Human:", "\n\n"],
    }

    # Enhanced RAGAs settings for gaming laptop
    RAGAS_EXTENDED_TIMEOUT = 300  # 5 minutes per evaluation
    RAGAS_BATCH_TIMEOUT = 600     # 10 minutes per batch
    RAGAS_MAX_RETRIES = 5         # More retries for stability
    RAGAS_BATCH_SIZE = 1          # Process one at a time for stability
    RAGAS_FALLBACK_ENABLED = True
    RAGAS_PROGRESSIVE_RETRY = True
    RAGAS_REDUCE_DATASET_ON_RETRY = True

    # Memory management (optimized for 32GB RAM)
    MAX_HISTORY_LENGTH = 50  # Increased for gaming laptop
    RESPONSE_CACHE_SIZE = 100  # Increased cache
    EMBEDDING_CACHE_ENABLED = True
    GARBAGE_COLLECTION_ENABLED = True
    GARBAGE_COLLECTION_FREQUENCY = 0.05  # 5% chance per render

    # API settings
    OLLAMA_BASE_URL = "http://localhost:11434"
    OLLAMA_API = f"{OLLAMA_BASE_URL}/api/generate"
    OLLAMA_PULL_API = f"{OLLAMA_BASE_URL}/api/pull"
    OLLAMA_TAGS_API = f"{OLLAMA_BASE_URL}/api/tags"
    OLLAMA_HEALTH_API = f"{OLLAMA_BASE_URL}/api/tags"

    # Evaluation settings
    TEST_CASES_FILE = EVALUATION_DIR / "test_cases.json"
    EVALUATION_RESULTS_FILE = EVALUATION_DIR / "latest_results.json"
    
    # Enhanced UPN abbreviations
    UPN_ABBREVIATIONS = {
        "UPN": "Universitas Pembangunan Nasional",
        "UPNVY": "Universitas Pembangunan Nasional Veteran Yogyakarta",
        "UPN Veteran": "Universitas Pembangunan Nasional Veteran",
        "FTI": "Fakultas Teknik Industri",
        "Informatika": "Program Studi Informatika",
        "Prodi": "Program Studi",
        "TA": "Tugas Akhir",
        "KP": "Kerja Praktik",
        "MK": "Mata Kuliah",
        "SKS": "Satuan Kredit Semester",
        "KKN": "Kuliah Kerja Nyata",
        "KRS": "Kartu Rencana Studi",
        "KHS": "Kartu Hasil Studi",
        "SI": "Sistem Informasi",
        "MBKM": "Merdeka Belajar Kampus Merdeka",
        "DPA": "Dosen Penasehat Akademik",
        "UTS": "Ujian Tengah Semester",
        "UAS": "Ujian Akhir Semester",
        "IPK": "Indeks Prestasi Kumulatif",
        "IPS": "Indeks Prestasi Semester",
        "Kaprodi": "Ketua Program Studi",
        "Kajur": "Ketua Jurusan",
        "Dekan": "Dekan Fakultas",
        "Rektor": "Rektor Universitas",
    }

    # Enhanced document categories
    DOCUMENT_CATEGORIES = {
        "kurikulum": ["kurikulum", "mata kuliah", "sks", "silabus", "semester", "rps"],
        "dosen": ["dosen", "pengajar", "staff", "fakultas", "kajur", "kaprodi", "dekan"],
        "fasilitas": ["lab", "laboratorium", "fasilitas", "gedung", "ruang", "perpustakaan"],
        "profil": ["visi", "misi", "tujuan", "sejarah", "profil", "universitas"],
        "peraturan": ["peraturan", "kebijakan", "tata tertib", "pedoman", "panduan"],
        "tugas_akhir": ["tugas akhir", "skripsi", "pendadaran", "sidang", "proposal"],
        "akademik": ["akademik", "administrasi", "layanan", "mahasiswa", "registrasi"],
        "penelitian": ["penelitian", "riset", "jurnal", "publikasi", "hibah"],
        "umum": []
    }

    # Comprehensive evaluation metrics
    EVALUATION_METRICS = {
        "ragas": [
            "faithfulness",
            "answer_relevancy", 
            "context_precision", 
            "context_recall",
            "context_relevancy"  # Alternative metric
        ],
        "traditional": [
            "token_f1",
            "rouge",
            "bleu",
            "robustness"
        ],
        "custom": [
            "semantic_similarity",
            "factual_consistency",
            "response_coherence"
        ],
        "performance": [
            "response_time",
            "retrieval_time",
            "generation_time"
        ],
        "fairness": [
            "category_variance",
            "min_max_gap",
            "demographic_parity"
        ]
    }

    # Enhanced default values for failed evaluations
    DEFAULT_METRIC_VALUES = {
        "faithfulness": 0.5,
        "answer_relevancy": 0.5,
        "context_precision": 0.5,
        "context_recall": 0.5,
        "context_relevancy": 0.5,
        "token_f1": 0.0,
        "rouge": {
            "rouge-1": 0.0,
            "rouge-2": 0.0,
            "rouge-l": 0.0
        },
        "bleu": 0.0,
        "robustness": 0.5,
        "semantic_similarity": 0.5,
        "factual_consistency": 0.5,
        "response_coherence": 0.5,
        "response_time": 10.0,
        "retrieval_time": 2.0,
        "generation_time": 8.0
    }

    # Enhanced visualization settings
    VISUALIZATION_DPI = 300
    VISUALIZATION_FORMAT = "png"
    CHART_STYLE = "seaborn-v0_8"
    VISUALIZATION_FIGSIZE = (12, 8)
    VISUALIZATION_COLORS = {
        "primary": "#2E86AB",
        "secondary": "#A23B72", 
        "accent": "#F18F01",
        "success": "#1B998B",
        "warning": "#F39C12",
        "error": "#C73E1D"
    }

    # Enhanced logging configuration
    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_FILE_MAX_SIZE = 50 * 1024 * 1024  # 50MB for gaming laptop
    LOG_BACKUP_COUNT = 10
    LOG_EVALUATION_ENABLED = True
    LOG_PERFORMANCE_ENABLED = True

    # Performance monitoring
    PERFORMANCE_MONITORING_ENABLED = True
    PERFORMANCE_LOG_INTERVAL = 30  # seconds
    MEMORY_THRESHOLD_WARNING = 80  # percentage
    MEMORY_THRESHOLD_ERROR = 90    # percentage

    # Concurrent processing settings (optimized for gaming laptop)
    MAX_CONCURRENT_EVALUATIONS = 2
    MAX_CONCURRENT_RETRIEVALS = 4
    THREAD_POOL_SIZE = 8

    # Test cases configuration
    DEFAULT_TEST_CASES = [
        {
            "query": "Siapa ketua program studi Informatika UPN Veteran Yogyakarta?",
            "expected_answer": "Ketua Program Studi Informatika adalah [nama ketua program studi]",
            "category": "dosen"
        },
        {
            "query": "Berapa jumlah SKS untuk mata kuliah Algoritma dan Struktur Data?",
            "expected_answer": "Mata kuliah Algoritma dan Struktur Data memiliki bobot 3 SKS",
            "category": "kurikulum"
        },
        {
            "query": "Apa visi dan misi program studi Informatika UPN Veteran Yogyakarta?",
            "expected_answer": "Visi program studi Informatika adalah menjadi program studi yang unggul dalam bidang informatika",
            "category": "profil"
        },
        {
            "query": "Bagaimana prosedur pendaftaran Kerja Praktik?",
            "expected_answer": "Prosedur pendaftaran KP meliputi pengisian formulir, persetujuan dosen pembimbing, dan persetujuan kaprodi",
            "category": "akademik"
        },
        {
            "query": "Apa saja fasilitas laboratorium yang tersedia?",
            "expected_answer": "Fasilitas laboratorium meliputi lab komputer, lab jaringan, dan lab multimedia",
            "category": "fasilitas"
        },
        {
            "query": "Berapa minimum IPK untuk dapat mengambil Tugas Akhir?",
            "expected_answer": "Minimum IPK untuk mengambil Tugas Akhir adalah 2.00",
            "category": "peraturan"
        },
        {
            "query": "Siapa saja dosen pengajar mata kuliah Kecerdasan Buatan?",
            "expected_answer": "Dosen pengajar mata kuliah Kecerdasan Buatan adalah [nama dosen]",
            "category": "dosen"
        },
        {
            "query": "Kapan jadwal kuliah untuk semester genap?",
            "expected_answer": "Jadwal kuliah semester genap dimulai pada [tanggal mulai] hingga [tanggal selesai]",
            "category": "akademik"
        }
    ]

    @classmethod
    def get_ragas_llm_config(cls):
        """Get optimized LLM configuration for RAGAs evaluation."""
        return {
            "model": cls.LLM_MODEL,
            "base_url": cls.OLLAMA_BASE_URL,
            "timeout": cls.RAGAS_EXTENDED_TIMEOUT,
            **cls.LLM_EVALUATION_PARAMETERS
        }

    @classmethod
    def get_embedding_config(cls):
        """Get optimized embedding configuration."""
        return {
            "model_name": cls.EMBEDDING_MODEL,
            "model_kwargs": {
                "device": cls.DEVICE,
                "trust_remote_code": True
            },
            "encode_kwargs": {
                "normalize_embeddings": True,
                "batch_size": cls.EMBEDDING_BATCH_SIZE
            }
        }

    @classmethod
    def get_evaluation_config(cls):
        """Get comprehensive evaluation configuration."""
        return {
            "extended_timeout": cls.RAGAS_EXTENDED_TIMEOUT,
            "batch_timeout": cls.RAGAS_BATCH_TIMEOUT,
            "max_retries": cls.RAGAS_MAX_RETRIES,
            "batch_size": cls.RAGAS_BATCH_SIZE,
            "fallback_enabled": cls.RAGAS_FALLBACK_ENABLED,
            "progressive_retry": cls.RAGAS_PROGRESSIVE_RETRY,
            "reduce_dataset_on_retry": cls.RAGAS_REDUCE_DATASET_ON_RETRY,
            "concurrent_evaluations": cls.MAX_CONCURRENT_EVALUATIONS,
            "metrics": cls.EVALUATION_METRICS,
            "default_values": cls.DEFAULT_METRIC_VALUES
        }

    @classmethod
    def get_visualization_config(cls):
        """Get visualization configuration."""
        return {
            "dpi": cls.VISUALIZATION_DPI,
            "format": cls.VISUALIZATION_FORMAT,
            "style": cls.CHART_STYLE,
            "figsize": cls.VISUALIZATION_FIGSIZE,
            "colors": cls.VISUALIZATION_COLORS
        }

    @classmethod
    def validate_config(cls):
        """Enhanced configuration validation."""
        errors = []
        warnings = []
        
        # Check required directories
        for dir_path in [cls.DATA_DIR, cls.CACHE_DIR, cls.LOGS_DIR, cls.EVALUATION_DIR]:
            if not dir_path.exists():
                errors.append(f"Directory does not exist: {dir_path}")
        
        # Check CUDA availability
        if cls.USE_CUDA and not torch.cuda.is_available():
            warnings.append("CUDA specified but not available - using CPU")
            cls.USE_CUDA = False
            cls.DEVICE = "cpu"
        
        # Check embedding dimension
        if cls.EMBEDDING_DIMENSION <= 0:
            errors.append("EMBEDDING_DIMENSION must be positive")
        
        # Check retrieval weights
        if abs(cls.BM25_WEIGHT + cls.SEMANTIC_WEIGHT - 1.0) > 0.001:
            errors.append("BM25_WEIGHT and SEMANTIC_WEIGHT must sum to 1.0")
        
        # Check timeouts
        if cls.TIMEOUT <= 0:
            errors.append("TIMEOUT must be positive")
        
        if cls.RAGAS_EXTENDED_TIMEOUT <= 0:
            errors.append("RAGAS_EXTENDED_TIMEOUT must be positive")
        
        # Check memory settings
        if cls.MAX_HISTORY_LENGTH <= 0:
            errors.append("MAX_HISTORY_LENGTH must be positive")
        
        # Check concurrent settings
        if cls.MAX_CONCURRENT_EVALUATIONS <= 0:
            errors.append("MAX_CONCURRENT_EVALUATIONS must be positive")
        
        # Check test cases
        if not cls.DEFAULT_TEST_CASES:
            warnings.append("No default test cases defined")
        
        # Check visualization settings
        if cls.VISUALIZATION_DPI <= 0:
            errors.append("VISUALIZATION_DPI must be positive")
        
        return errors, warnings

    @classmethod
    def optimize_for_system(cls):
        """Optimize configuration based on system capabilities."""
        try:
            import psutil
            
            # Get system memory
            total_memory = psutil.virtual_memory().total / (1024**3)  # GB
            
            # Optimize based on memory
            if total_memory >= 32:  # 32GB+ system
                cls.CHUNK_SIZE = 800
                cls.MAX_CHUNKS_PER_DOC = 300
                cls.EMBEDDING_BATCH_SIZE = 256
                cls.TOP_K = 15
                cls.MAX_HISTORY_LENGTH = 100
                cls.RESPONSE_CACHE_SIZE = 200
                cls.MAX_CONCURRENT_EVALUATIONS = 3
                cls.RAGAS_EXTENDED_TIMEOUT = 300
            elif total_memory >= 16:  # 16GB+ system
                cls.CHUNK_SIZE = 600
                cls.MAX_CHUNKS_PER_DOC = 200
                cls.EMBEDDING_BATCH_SIZE = 128
                cls.TOP_K = 12
                cls.MAX_HISTORY_LENGTH = 50
                cls.RESPONSE_CACHE_SIZE = 100
                cls.MAX_CONCURRENT_EVALUATIONS = 2
                cls.RAGAS_EXTENDED_TIMEOUT = 240
            else:  # 8GB- system
                cls.CHUNK_SIZE = 400
                cls.MAX_CHUNKS_PER_DOC = 100
                cls.EMBEDDING_BATCH_SIZE = 64
                cls.TOP_K = 8
                cls.MAX_HISTORY_LENGTH = 20
                cls.RESPONSE_CACHE_SIZE = 50
                cls.MAX_CONCURRENT_EVALUATIONS = 1
                cls.RAGAS_EXTENDED_TIMEOUT = 180
            
            # Optimize based on GPU
            if cls.USE_CUDA:
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if gpu_memory >= 8:  # 8GB+ GPU
                    cls.EMBEDDING_BATCH_SIZE = min(cls.EMBEDDING_BATCH_SIZE * 2, 512)
                    cls.LLM_PARAMETERS["num_ctx"] = 8192
                elif gpu_memory >= 4:  # 4GB+ GPU
                    cls.LLM_PARAMETERS["num_ctx"] = 4096
                else:  # Low VRAM
                    cls.LLM_PARAMETERS["num_ctx"] = 2048
                    cls.EMBEDDING_BATCH_SIZE = min(cls.EMBEDDING_BATCH_SIZE, 32)
            
            return True
            
        except ImportError:
            # psutil not available
            return False
        except Exception as e:
            print(f"Error optimizing configuration: {e}")
            return False

    @classmethod
    def create_default_test_cases_file(cls):
        """Create default test cases file if it doesn't exist."""
        if not cls.TEST_CASES_FILE.exists():
            try:
                with open(cls.TEST_CASES_FILE, "w", encoding="utf-8") as f:
                    json.dump(cls.DEFAULT_TEST_CASES, f, ensure_ascii=False, indent=2)
                return True
            except Exception as e:
                print(f"Error creating test cases file: {e}")
                return False
        return True

# Create global config instance
config = Config()

# Auto-optimize for system
config.optimize_for_system()

# Create default test cases if needed
config.create_default_test_cases_file()

# Validate configuration
validation_errors, validation_warnings = config.validate_config()

if validation_errors:
    import logging
    logger = logging.getLogger(__name__)
    for error in validation_errors:
        logger.error(f"Configuration error: {error}")

if validation_warnings:
    import logging
    logger = logging.getLogger(__name__)
    for warning in validation_warnings:
        logger.warning(f"Configuration warning: {warning}")

# Export key configurations
__all__ = ['config', 'Config']