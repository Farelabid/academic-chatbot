"""
Optimized document storage and retrieval for the academic chatbot.
Features hybrid retrieval, memory efficiency and laptop-friendly processing.
"""

import os
import re
import logging
import pickle
import numpy as np
import gc
from typing import List, Dict, Any, Tuple, Optional, Set
from pathlib import Path
import time
import hashlib
import joblib

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import nltk
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import config
from data_processing import (
    process_pdf, 
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / "document_store.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("document_store")

# Ensure NLTK dependencies are downloaded
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class DocumentStore:
    """Optimized document store with hybrid retrieval and memory efficiency."""
    
    def __init__(self):
        """Initialize the document store with optimizations for laptop performance."""
        self.documents = []
        self.document_chunks = []
        self.bm25_index = None
        self.tokenized_documents = []
        self.embedding_model = None
        self.embedding_cache = {}

        # Statistics for monitoring
        self.stats = {
            "total_documents": 0,
            "total_chunks": 0,
            "avg_chunk_size": 0,
            "retrieval_calls": 0,
            "cache_hits": 0,
            "avg_retrieval_time": 0
        }
        
        # Memory-efficient initialization
        self._init_embedding_model()
        self.load_documents()
        
        # Cache for frequently accessed items
        self.query_cache = {}
        self.query_cache_size = 50
    
    def _init_embedding_model(self):
        """Initialize the embedding model with fallbacks for robustness."""
        # Try primary model first
        model_to_try = config.EMBEDDING_MODEL
        
        # Keep track of models we've tried
        tried_models = []
        
        while model_to_try is not None:
            try:
                logger.info(f"Loading embedding model: {model_to_try}")
                self.embedding_model = SentenceTransformer(
                    model_to_try,
                    device=config.DEVICE
                )
                
                # Use half precision to save memory if on GPU
                if config.DEVICE == "cuda":
                    self.embedding_model.half()
                    
                logger.info(f"Successfully loaded embedding model: {model_to_try}")
                return
                
            except Exception as e:
                tried_models.append(model_to_try)
                logger.warning(f"Failed to load embedding model {model_to_try}: {e}")
                
                # Try the next fallback model
                next_model = None
                for fallback in config.EMBEDDING_FALLBACK_MODELS:
                    if fallback not in tried_models:
                        next_model = fallback
                        break
                
                model_to_try = next_model
        
        # If we get here, all models failed
        logger.warning("All embedding models failed to load. Falling back to BM25-only mode.")
        self.embedding_model = None

    def precompute_all_embeddings(self):
        """Pre-compute dan cache semua embeddings saat startup"""
        if not self.embedding_model or not self.document_chunks:
            logger.warning("Cannot precompute embeddings - model or chunks not available")
            return
            
        cache_file = config.CACHE_DIR / "precomputed_embeddings.pkl"
        
        try:
            # Check if cache exists and is valid
            if cache_file.exists():
                # Check validity menggunakan document hashes
                cache_meta_file = config.CACHE_DIR / "embedding_cache_meta.pkl"
                if cache_meta_file.exists():
                    with open(cache_meta_file, 'rb') as f:
                        meta = pickle.load(f)
                    
                    current_hashes = self._get_document_hashes()
                    if meta.get('doc_hashes') == current_hashes:
                        # Load precomputed embeddings
                        logger.info("Loading precomputed embeddings from cache")
                        with open(cache_file, 'rb') as f:
                            self.precomputed_embeddings = pickle.load(f)
                        return
            
            # Compute embeddings in batches
            logger.info("Pre-computing embeddings for all chunks...")
            self.precomputed_embeddings = {}
            
            batch_size = config.EMBEDDING_BATCH_SIZE
            total_chunks = len(self.document_chunks)
            
            for i in range(0, total_chunks, batch_size):
                batch_end = min(i + batch_size, total_chunks)
                batch_chunks = self.document_chunks[i:batch_end]
                batch_texts = [chunk.page_content for chunk in batch_chunks]
                
                # Compute embeddings for batch
                batch_embeddings = self.embedding_model.encode(
                    batch_texts, 
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
                
                # Store in dictionary with chunk index as key
                for j, embedding in enumerate(batch_embeddings):
                    chunk_idx = i + j
                    self.precomputed_embeddings[chunk_idx] = embedding
                
                logger.info(f"Processed {batch_end}/{total_chunks} chunks")
                
                # Garbage collection after each batch
                if config.GARBAGE_COLLECTION_ENABLED:
                    gc.collect()
            
            # Save to cache
            with open(cache_file, 'wb') as f:
                pickle.dump(self.precomputed_embeddings, f)
            
            # Save metadata
            with open(config.CACHE_DIR / "embedding_cache_meta.pkl", 'wb') as f:
                pickle.dump({
                    'doc_hashes': self._get_document_hashes(),
                    'timestamp': time.time()
                }, f)
                
            logger.info(f"Pre-computed and cached {len(self.precomputed_embeddings)} embeddings")
            
        except Exception as e:
            logger.error(f"Error pre-computing embeddings: {e}")
            self.precomputed_embeddings = None
    
    def load_documents(self):
        """Load documents with memory efficiency and caching."""
        # Check if cache exists
        cache_path = config.CACHE_DIR / "processed_documents.pkl"
        cache_valid = False
        
        if os.path.exists(cache_path):
            try:
                # Check if cache is still valid
                doc_hashes = self._get_document_hashes()
                
                # Try to load cache metadata first (smaller)
                cache_meta_path = config.CACHE_DIR / "cache_metadata.pkl"
                if os.path.exists(cache_meta_path):
                    with open(cache_meta_path, "rb") as f:
                        cache_meta = pickle.load(f)
                    
                    # Compare hashes to check if documents changed
                    cache_valid = (cache_meta.get("doc_hashes", {}) == doc_hashes)
                
                if cache_valid:
                    # Load full cache only if valid
                    logger.info("Loading documents from valid cache")
                    with open(cache_path, "rb") as f:
                        self.document_chunks = pickle.load(f)
                    
                    # Update stats
                    self.stats["total_chunks"] = len(self.document_chunks)
                    if self.document_chunks:
                        avg_size = sum(len(chunk.page_content) for chunk in self.document_chunks) / len(self.document_chunks)
                        self.stats["avg_chunk_size"] = avg_size
                    
                    # Initialize BM25 with memory-mapped caching
                    logger.info("Initializing BM25 index...")
                    self._initialize_bm25()
                    
                    # Precompute embeddings if using semantic search
                    if self.embedding_model:
                        logger.info("Pre-computing embeddings for semantic search...")
                        self.precompute_all_embeddings()
                    
                    logger.info(f"Successfully loaded {len(self.document_chunks)} document chunks from cache")
                    
                    # Log memory usage
                    if config.GARBAGE_COLLECTION_ENABLED:
                        gc.collect()
                        import psutil
                        process = psutil.Process()
                        memory_mb = process.memory_info().rss / 1024 / 1024
                        logger.info(f"Memory usage after loading: {memory_mb:.2f} MB")
                    
                    return
                else:
                    logger.info("Cache invalid or documents changed, reprocessing documents")
                    
            except Exception as e:
                logger.error(f"Error loading from cache: {e}")
                logger.info("Will reprocess documents from scratch")
        
        # Process documents if cache doesn't exist or failed to load
        logger.info("Processing documents from scratch...")
        self._process_documents_from_scratch()
        
        # After processing, initialize BM25 with caching
        if self.document_chunks:
            logger.info("Building BM25 index...")
            self._initialize_bm25()
            
            # Precompute embeddings if semantic search is enabled
            if self.embedding_model:
                logger.info("Pre-computing embeddings for all chunks...")
                self.precompute_all_embeddings()
            
            # Final stats logging
            logger.info(f"""
            Document loading complete:
            - Total chunks: {self.stats['total_chunks']}
            - Average chunk size: {self.stats['avg_chunk_size']:.0f} chars
            - BM25 index: {'Ready' if self.bm25_index else 'Not initialized'}
            - Embeddings: {'Pre-computed' if hasattr(self, 'precomputed_embeddings') else 'On-demand'}
            """)
            
            # Force garbage collection to free memory
            if config.GARBAGE_COLLECTION_ENABLED:
                gc.collect()
        else:
            logger.error("No documents were loaded. Please check your data directory.")
        
    def _get_document_hashes(self) -> Dict[str, str]:
        """Get hashes of all PDF documents for cache validation."""
        doc_hashes = {}
        
        if not os.path.exists(config.DATA_DIR):
            return doc_hashes
        
        for filename in os.listdir(config.DATA_DIR):
            if filename.lower().endswith('.pdf'):
                filepath = os.path.join(config.DATA_DIR, filename)
                # Calculate hash based on file path, modification time, and size
                try:
                    mtime = os.path.getmtime(filepath)
                    size = os.path.getsize(filepath)
                    doc_hash = hashlib.md5(f"{filepath}_{mtime}_{size}".encode()).hexdigest()
                    doc_hashes[filename] = doc_hash
                except Exception as e:
                    logger.warning(f"Error calculating hash for {filename}: {e}")
        
        return doc_hashes
    
    def _process_documents_from_scratch(self):
        """Process all documents from scratch with memory efficiency."""
        if not os.path.exists(config.DATA_DIR):
            logger.error(f"Data directory {config.DATA_DIR} does not exist")
            os.makedirs(config.DATA_DIR, exist_ok=True)
            return
        
        # Check if there are any PDF files
        pdf_files = [f for f in os.listdir(config.DATA_DIR) if f.lower().endswith('.pdf')]
        if not pdf_files:
            logger.error(f"No PDF files found in {config.DATA_DIR}")
            return
        
        try:
            # Process PDFs in batches to reduce memory usage
            self.documents = []
            
            for pdf_file in pdf_files:
                file_path = os.path.join(config.DATA_DIR, pdf_file)
                logger.info(f"Processing {pdf_file}")
                
                # Process PDF and get document chunks
                doc_pages = process_pdf(file_path)
                if doc_pages:
                    self.documents.extend(doc_pages)
                    
                    # Force garbage collection after each file
                    if config.GARBAGE_COLLECTION_ENABLED:
                        gc.collect()
            
            logger.info(f"Loaded {len(self.documents)} document pages")
            
            if not self.documents:
                logger.error("No content loaded from documents. Check if PDFs contain extractable text")
                return
            
            # Update stats
            self.stats["total_documents"] = len(self.documents)
            
            # Split documents into optimized chunks
            self._create_optimized_chunks()
            
            # Initialize BM25 index
            self._initialize_bm25()
            
            # Save to cache
            self._save_to_cache()
            
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
    
    def _create_optimized_chunks(self):
        """
        Strategi chunking yang lebih tepat berdasarkan kategori dokumen.
        """
        logger.info("Creating optimized document chunks")
        
        # Definisi chunking per kategori
        chunk_configs = {
            "dosen": (800, 200),         # (chunk_size, chunk_overlap)
            "profil": (1000, 300),       # Lebih besar untuk visi/misi
            "kurikulum": (600, 150),
            "tugas_akhir": (700, 180),
            "peraturan": (600, 150),
            "fasilitas": (500, 100),
            "umum": (500, 100)        # Default
        }

        # Fallback default values
        DEFAULT_CHUNK_SIZE = 500
        DEFAULT_CHUNK_OVERLAP = 100
        
        self.document_chunks = []
        
        # Konversi dokumen dictionary menjadi objek Document jika perlu
        from langchain.docstore.document import Document
        processed_documents = []
        
        for doc in self.documents:
            # Periksa apakah doc adalah dictionary
            if isinstance(doc, dict):
                # Konversi ke objek Document
                processed_doc = Document(
                    page_content=doc["page_content"],
                    metadata=doc["metadata"]
                )
                processed_documents.append(processed_doc)
            else:
                # Sudah dalam bentuk Document
                processed_documents.append(doc)
        
            # Process documents with robust error handling
        for doc in processed_documents:
            try:
                # Get document category
                category = doc.metadata.get("category", "umum")
                
                # Get appropriate chunk configuration with safe fallback
                try:
                    chunk_size, chunk_overlap = chunk_configs.get(category, (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP))
                except (KeyError, ValueError):
                    # Fallback to default values if lookup fails
                    chunk_size, chunk_overlap = DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
                    logger.warning(f"Using default chunk settings for category: {category}")
                
                # Create text splitter
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    separators=["\n\n", "\n", ".", " ", ""]
                )
                
                # Split text into chunks with safe fallback
                try:
                    chunks = text_splitter.split_text(doc.page_content)
                except Exception as e:
                    # Fallback to simple chunking on error
                    logger.error(f"Error in document chunking: {e}, using simple splitting")
                    chunks = [doc.page_content[i:i+chunk_size] for i in range(0, len(doc.page_content), chunk_size-chunk_overlap)]
                
                # Create documents from chunks
                for i, chunk_text in enumerate(chunks):
                    if not chunk_text.strip():  # Skip empty chunks
                        continue
                        
                    chunk_metadata = doc.metadata.copy()
                    chunk_metadata["chunk_id"] = i
                    chunk_metadata["chunk_total"] = len(chunks)
                    
                    # Add document to list
                    self.document_chunks.append(Document(
                        page_content=chunk_text,
                        metadata=chunk_metadata
                    ))
            except Exception as e:
                # Log error but continue with other documents
                logger.error(f"Error processing document: {e}")
                import traceback
                logger.error(traceback.format_exc())
        
        logger.info(f"Created {len(self.document_chunks)} optimized chunks")
    
    def _save_to_cache(self):
        """Save processed documents to cache."""
        try:
            # Create cache directory if it doesn't exist
            os.makedirs(config.CACHE_DIR, exist_ok=True)
            
            # Save document chunks
            cache_path = config.CACHE_DIR / "processed_documents.pkl"
            with open(cache_path, "wb") as f:
                pickle.dump(self.document_chunks, f)
            
            # Save cache metadata
            cache_meta_path = config.CACHE_DIR / "cache_metadata.pkl"
            cache_meta = {
                "doc_hashes": self._get_document_hashes(),
                "timestamp": time.time(),
                "stats": self.stats
            }
            with open(cache_meta_path, "wb") as f:
                pickle.dump(cache_meta, f)
                
            logger.info("Document chunks saved to cache")
            
        except Exception as e:
            logger.error(f"Error saving documents to cache: {e}")
    
    def _initialize_bm25(self):
        """Initialize BM25 index with memory-mapped caching"""
        if not self.document_chunks:
            logger.error("No document chunks for BM25 initialization")
            return None
        
        try:
            cache_file = config.CACHE_DIR / "bm25_index.joblib"
            cache_meta_file = config.CACHE_DIR / "bm25_meta.pkl"
            
            # Check if cached index exists and is valid
            if cache_file.exists() and cache_meta_file.exists():
                with open(cache_meta_file, 'rb') as f:
                    meta = pickle.load(f)
                
                # Validate cache
                current_hashes = self._get_document_hashes()
                if meta.get('doc_hashes') == current_hashes:
                    logger.info("Loading BM25 index from memory-mapped cache")
                    # Load with memory mapping
                    self.bm25_index = joblib.load(cache_file, mmap_mode='r')
                    self.tokenized_documents = meta.get('tokenized_docs', [])
                    return self.bm25_index
            
            # Build new index
            logger.info("Building new BM25 index")
            
            # Extract and tokenize texts
            texts = [doc.page_content for doc in self.document_chunks]
            self.tokenized_documents = []
            
            for text in texts:
                try:
                    tokens = nltk.word_tokenize(text.lower())
                    self.tokenized_documents.append(tokens)
                except:
                    self.tokenized_documents.append(text.lower().split())
            
            # Create BM25 index
            from rank_bm25 import BM25Okapi
            self.bm25_index = BM25Okapi(self.tokenized_documents)
            
            # Save to cache with joblib
            joblib.dump(self.bm25_index, cache_file, compress=3)
            
            # Save metadata
            with open(cache_meta_file, 'wb') as f:
                pickle.dump({
                    'doc_hashes': self._get_document_hashes(),
                    'tokenized_docs': self.tokenized_documents,
                    'timestamp': time.time()
                }, f)
            
            logger.info("BM25 index built and cached successfully")
            return self.bm25_index
            
        except Exception as e:
            logger.error(f"Error initializing BM25 index: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    
    def _get_bm25_results(self, query: str, max_chunks: int) -> List[Tuple[Document, float]]:
        """Get BM25 search results with scores."""
        try:
            # Periksa jika BM25 index sudah diinisialisasi
            if self.bm25_index is None:
                logger.warning("BM25 index belum diinisialisasi, mencoba inisialisasi ulang")
                self._initialize_bm25()
                
                # Jika masih None, kembalikan hasil kosong
                if self.bm25_index is None:
                    logger.error("Gagal menginisialisasi BM25 index, mengembalikan hasil kosong")
                    return []
                
            # Tokenize query
            try:
                tokenized_query = nltk.word_tokenize(query.lower())
            except:
                # Fallback to simple split
                tokenized_query = query.lower().split()
            
            # Get BM25 scores
            scores = self.bm25_index.get_scores(tokenized_query)
            
            # Get indices of top-k scores
            top_indices = np.argsort(scores)[-max_chunks:][::-1]
            
            # Filter out documents with zero score
            results = []
            for idx in top_indices:
                if scores[idx] > 0:
                    results.append((self.document_chunks[idx], scores[idx]))
            
            return results
                
        except Exception as e:
            logger.error(f"Error in BM25 search: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    def _get_semantic_results(self, query: str, max_chunks: int) -> List[Tuple[Document, float]]:
        """Get semantic search results with scores."""
        if not self.embedding_model:
            logger.error("Embedding model not initialized")
            return []
        
        try:
            # Get query embedding
            query_embedding = self.embedding_model.encode(query, convert_to_numpy=True)
            
            # Check if we have precomputed embeddings
            if hasattr(self, 'precomputed_embeddings') and self.precomputed_embeddings:
                # Use precomputed embeddings
                scores = []
                for idx, chunk in enumerate(self.document_chunks):
                    if idx in self.precomputed_embeddings:
                        doc_embedding = self.precomputed_embeddings[idx]
                        
                        # Calculate cosine similarity
                        similarity = np.dot(query_embedding, doc_embedding) / (
                            np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                        )
                        scores.append((chunk, similarity))
                
                # Sort by similarity
                scores.sort(key=lambda x: x[1], reverse=True)
                return scores[:max_chunks]
            else:
                            # Get document embeddings in batches
                embeddings = []
                scores = []
                batch_size = config.EMBEDDING_BATCH_SIZE
                
                for i in range(0, len(self.document_chunks), batch_size):
                    batch_docs = self.document_chunks[i:i+batch_size]
                    
                    # Create batch of texts
                    batch_texts = [doc.page_content for doc in batch_docs]
                    
                    # Check cache for each text
                    batch_embeddings = []
                    for text in batch_texts:
                        text_hash = hashlib.md5(text.encode()).hexdigest()
                        
                        if text_hash in self.embedding_cache:
                            batch_embeddings.append(self.embedding_cache[text_hash])
                        else:
                            # Calculate new embeddings
                            texts_to_embed = [text]
                            new_embeddings = self.embedding_model.encode(texts_to_embed, convert_to_numpy=True)
                            new_embedding = new_embeddings[0]
                            
                            # Cache the embedding
                            self.embedding_cache[text_hash] = new_embedding
                            batch_embeddings.append(new_embedding)
                    
                    # Calculate similarity scores
                    for j, doc_embedding in enumerate(batch_embeddings):
                        # Calculate cosine similarity
                        similarity = np.dot(query_embedding, doc_embedding) / (
                            np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                        )
                        embeddings.append((batch_docs[j], similarity))
                    
                    # Force garbage collection after each batch
                    if config.GARBAGE_COLLECTION_ENABLED:
                        gc.collect()
            
            # Sort by similarity score and take top-k
            embeddings.sort(key=lambda x: x[1], reverse=True)
            return embeddings[:max_chunks]
            
        except Exception as e:
            logger.error(f"Error in semantic search: {e}")
            return []
    
    def _get_category_boost(self, query_type: str, category: str) -> float:
        """Get category-specific boost factor based on query type."""
        # Default boost is 1.0 (no change)
        boost_matrix = {
            "daftar": {
                "dosen": 1.5,
                "fasilitas": 1.3,
                "kurikulum": 1.2
            },
            "dosen": {
                "dosen": 1.8,
                "umum": 0.7
            },
            "kurikulum": {
                "kurikulum": 1.8,
                "prosedur": 0.9,
                "umum": 0.7
            },
            "prosedur": {
                "prosedur": 1.7,
                "peraturan": 1.3,
                "umum": 0.7
            },
            "tugas_akhir": {
                "tugas_akhir": 1.8,
                "prosedur": 1.3,
                "peraturan": 1.2,
                "umum": 0.6
            },
            "jadwal": {
                "prosedur": 1.4,
                "kurikulum": 1.2,
                "umum": 0.8
            },
            "persyaratan": {
                "peraturan": 1.6,
                "prosedur": 1.4,
                "tugas_akhir": 1.3,
                "umum": 0.7
            }
        }
        
        # Get boost for this query type and category
        type_boosts = boost_matrix.get(query_type, {})
        return type_boosts.get(category, 1.0)
        
    def _get_relevant_chunks_for_listing(self, query: str, max_chunks: int = None) -> List[Document]:
        """
        Specialized version for listing queries that need more context.
        
        Args:
            query: User query
            max_chunks: Maximum number of chunks to return
            
        Returns:
            List of relevant document chunks
        """
        # Initial check for BM25
        if self.bm25_index is None and hasattr(self, '_initialize_bm25'):
            logger.warning("BM25 index not initialized, attempting re-initialization")
            self._initialize_bm25()
            
            # If still None, use fallback
            if self.bm25_index is None:
                logger.warning("Using fallback because BM25 index is still None")
                # Return some random documents as fallback
                import random
                if not self.document_chunks:
                    logger.error("No document chunks available for fallback")
                    return []
                    
                fallback_count = min(10, len(self.document_chunks))
                fallback_docs = random.sample(self.document_chunks, fallback_count)
                return fallback_docs

        # Detect if this is a faculty listing query
        is_daftar = "daftar" in query.lower() or "list" in query.lower() or "siapa saja" in query.lower()
        is_dosen = "dosen" in query.lower() or "pengajar" in query.lower() or "staff" in query.lower()
        
        # For faculty listings, use a higher max_chunks value
        if is_daftar and is_dosen:
            # Use a larger max_chunks value to get more comprehensive results
            if max_chunks is None:
                max_chunks = config.TOP_K + 5  # Increase to get more faculty information
                
            # Add extra faculty-related terms to the query for better matching
            enhanced_query = f"{query} dosen pengajar staff fakultas jurusan program studi"
            
            # Call search instead of recursive call
            return self.search(enhanced_query, max_chunks)
        
        # For other listing queries, also use a higher max_chunks value
        if is_daftar and max_chunks is None:
            max_chunks = config.TOP_K + 3
        
        # Use regular search for non-faculty listing queries
        return self.search(query, max_chunks)
    
    def get_relevant_chunks(self, query: str, max_chunks: int = None) -> List[Document]:
        """
        Main method for retrieving relevant chunks based on query.
        
        Args:
            query: User query
            max_chunks: Maximum number of chunks to return
            
        Returns:
            List of relevant document chunks
        """
        # Detect if this is a listing query
        is_daftar = "daftar" in query.lower() or "list" in query.lower() or "siapa saja" in query.lower()
        is_dosen = "dosen" in query.lower() or "pengajar" in query.lower() or "staff" in query.lower()
        
        if is_daftar and is_dosen:
            return self._get_relevant_chunks_for_listing(query, max_chunks)
        
        # Track retrieval calls and time
        start_time = time.time()
        self.stats["retrieval_calls"] += 1
        
        if max_chunks is None:
            max_chunks = config.TOP_K
        
        # Check cache first
        query_cache_key = hashlib.md5(query.lower().encode()).hexdigest()
        if query_cache_key in self.query_cache:
            self.stats["cache_hits"] += 1
            cached_chunks = self.query_cache[query_cache_key]
            return cached_chunks[:max_chunks]
        
        # For non-cached queries, use search method
        try:
            results = self.search(query, max_chunks)
            
            # Update cache
            if len(self.query_cache) >= self.query_cache_size:
                # Remove oldest entry (first key)
                oldest_key = next(iter(self.query_cache))
                self.query_cache.pop(oldest_key)
            self.query_cache[query_cache_key] = results
            
            # Update stats
            elapsed_time = time.time() - start_time
            self.stats["avg_retrieval_time"] = (
                (self.stats["avg_retrieval_time"] * (self.stats["retrieval_calls"] - 1) + 
                elapsed_time) / self.stats["retrieval_calls"]
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving chunks: {e}")
            return []

    def _combine_with_fixed_weights(
        self, 
        bm25_results: List[Tuple[Document, float]], 
        semantic_results: List[Tuple[Document, float]],
        bm25_weight: float,
        semantic_weight: float
    ) -> List[Document]:
        """
        Kombinasi hasil dengan bobot tetap.
        """
        # Create lookup dictionaries for scores
        bm25_scores = {id(doc): score for doc, score in bm25_results}
        semantic_scores = {id(doc): score for doc, score in semantic_results}
        
        # Get all unique documents
        all_docs = set()
        for doc, _ in bm25_results:
            all_docs.add(id(doc))
        for doc, _ in semantic_results:
            all_docs.add(id(doc))
        
        # Create reference map from id to document
        id_to_doc = {}
        for doc, _ in bm25_results:
            id_to_doc[id(doc)] = doc
        for doc, _ in semantic_results:
            id_to_doc[id(doc)] = doc
        
        # Calculate combined scores
        combined_scores = {}
        for doc_id in all_docs:
            # Get scores (default to 0 if not present)
            bm25_score = bm25_scores.get(doc_id, 0)
            semantic_score = semantic_scores.get(doc_id, 0)
            
            # Normalize BM25 score
            max_bm25 = max(bm25_scores.values()) if bm25_scores else 1
            if max_bm25 > 0:
                bm25_score = bm25_score / max_bm25
            
            # Calculate weighted score
            combined_score = (bm25_weight * bm25_score) + (semantic_weight * semantic_score)
            combined_scores[doc_id] = combined_score
        
        # Get top-ranked documents
        ranked_doc_ids = sorted(combined_scores.keys(), key=lambda doc_id: combined_scores[doc_id], reverse=True)
        ranked_docs = [id_to_doc[doc_id] for doc_id in ranked_doc_ids]
        
        return ranked_docs
    
    # Add this method to your DocumentStore class
    def search(self, query: str, max_chunks: int = None) -> List[Document]:
        """
        Search for relevant document chunks using BM25 and semantic search.
        
        Args:
            query: User query
            max_chunks: Maximum number of chunks to return
            
        Returns:
            List of relevant document chunks
        """
        # Set default max_chunks if not provided
        if max_chunks is None:
            max_chunks = config.TOP_K
        
        # Log the search
        logger.info(f"Searching for: {query[:50]}...")
        
        # Get BM25 results
        bm25_results = self._get_bm25_results(query, max_chunks * 2)

        if config.SEMANTIC_WEIGHT == 0.0 or config.EMBEDDING_MODEL is None:
            # Force BM25 only - langsung return BM25 results
            combined_results = [doc for doc, _ in bm25_results]

        if config.BM25_WEIGHT == 0.0:
            # Semantic only - skip BM25 completely
            bm25_results = []  # Empty BM25 results
            semantic_results = self._get_semantic_results(query, max_chunks * 2)
            combined_results = [doc for doc, _ in semantic_results]
        
        # Get semantic results if the embedding model is available
        if self.embedding_model is not None:
            semantic_results = self._get_semantic_results(query, max_chunks * 2)
            
            # Combine with fixed weights
            combined_results = self._combine_with_fixed_weights(
                bm25_results, 
                semantic_results,
                config.BM25_WEIGHT,
                config.SEMANTIC_WEIGHT
            )
        else:
            # Fallback to BM25 only
            combined_results = [doc for doc, _ in bm25_results]
        
        # Limit results
        final_results = combined_results[:max_chunks]
        
        return final_results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics."""
        return self.stats
    
    def clear_caches(self):
        """Clear all caches to free memory."""
        self.query_cache.clear()
        self.embedding_cache.clear()
        
        # Force garbage collection
        if config.GARBAGE_COLLECTION_ENABLED:
            gc.collect()