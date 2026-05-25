"""
Optimized data processing utilities for the academic chatbot.
Focuses on memory efficiency and enhanced metadata extraction.
"""

import os
import re
import logging
import hashlib
import traceback
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import gc

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import config
from config import config
from langchain.docstore.document import Document

def extract_metadata_from_filename(filename: str) -> Dict[str, Any]:
    """
    Enhanced metadata extraction from filenames with academic document type detection.
    
    Args:
        filename: Name of PDF file
        
    Returns:
        Dictionary containing extracted metadata
    """
    filename_lower = filename.lower()
    metadata = {"source_filename": filename}
    
    # Check against consistent document categories
    if any(word in filename_lower for word in ["dosen", "pengajar", "staff"]):
        metadata["category"] = "dosen"
    elif any(word in filename_lower for word in ["kurikulum", "mata_kuliah", "matkul", "silabus"]):
        metadata["category"] = "kurikulum"
    elif any(word in filename_lower for word in ["fasilitas", "lab", "laboratorium", "gedung"]):
        metadata["category"] = "fasilitas"
    elif any(word in filename_lower for word in ["visi", "misi", "profil", "sejarah", "program_studi"]):
        metadata["category"] = "profil"
    elif any(word in filename_lower for word in ["peraturan", "tata_tertib", "kebijakan", "akademik"]):
        metadata["category"] = "peraturan"
    elif any(word in filename_lower for word in ["tugas_akhir", "skripsi", "sidang", "pendadaran"]):
        metadata["category"] = "tugas_akhir"
    else:
        metadata["category"] = "umum"
    
    # Priority categories (important for retrieval)
    priority_docs = {
        "peraturan": 5,
        "kurikulum": 5,
        "dosen": 5,
        "profil": 5,
        "tugas_akhir": 4,
        "fasilitas": 3,
        "umum": 2
    }
    
    metadata["priority"] = priority_docs.get(metadata.get("category", "umum"), 2)
    
    return metadata

def calculate_document_hash(filepath: str) -> str:
    """
    Calculate document hash for cache validation.
    
    Args:
        filepath: Path to document
        
    Returns:
        MD5 hash string
    """
    if not os.path.exists(filepath):
        return ""
    
    try:
        mtime = os.path.getmtime(filepath)
        size = os.path.getsize(filepath)
        hash_input = f"{filepath}_{mtime}_{size}"
        return hashlib.md5(hash_input.encode()).hexdigest()
    except Exception as e:
        logger.error(f"Error calculating document hash: {e}")
        return ""

def process_pdf(filepath: str) -> List[dict]:
    """
    Optimized PDF processing with enhanced error handling and reduced memory usage.
    
    Args:
        filepath: Path to PDF file
        
    Returns:
        List of Document objects with text and metadata
    """
    try:
        logger.info(f"Processing PDF: {filepath}")
        
        # Verify file
        if not os.path.exists(filepath):
            logger.error(f"File not found: {filepath}")
            return []
            
        if not os.path.isfile(filepath):
            logger.error(f"Not a file: {filepath}")
            return []
            
        if os.path.getsize(filepath) == 0:
            logger.error(f"Empty file: {filepath}")
            return []
        
        try:
            # Try with pypdf first (more memory efficient)
            from pypdf import PdfReader
            
            reader = PdfReader(filepath)
            documents = []
            
            # Get base filename for metadata
            filename = os.path.basename(filepath)
            base_metadata = extract_metadata_from_filename(filename)
            
            # Process pages in batches to reduce memory usage
            batch_size = 10
            for batch_start in range(0, len(reader.pages), batch_size):
                batch_end = min(batch_start + batch_size, len(reader.pages))
                
                batch_documents = []
                for i in range(batch_start, batch_end):
                    try:
                        text = reader.pages[i].extract_text()
                        
                        # Skip if no text was extracted or too short
                        if not text or len(text.strip()) < 10:
                            continue
                        
                        # Clean text
                        text = clean_text(text)
                        
                        # Create metadata
                        metadata = base_metadata.copy()
                        metadata.update({
                            "source": filepath,
                            "page": i,
                            "page_count": len(reader.pages),
                            "filename": filename
                        })
                        
                        # Create document
                        batch_documents.append({
                            "page_content": text,
                            "metadata": metadata
                        })
                    except Exception as e:
                        logger.warning(f"Error processing page {i} in {filename}: {e}")
                
                documents.extend(batch_documents)
                
                # Force garbage collection after each batch
                gc.collect()
            
            logger.info(f"Extracted {len(documents)} pages from {filename}")
            
            # Enhance documents with academic metadata
            enhanced_documents = enhance_documents_with_academic_metadata(documents)
            
            return enhanced_documents
            
        except ImportError:
            # Fallback to alternate PDF readers
            try:
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader(filepath)
                documents = loader.load()
                
                # Enhance with metadata
                filename = os.path.basename(filepath)
                file_metadata = extract_metadata_from_filename(filename)
                
                for doc in documents:
                    doc.metadata.update(file_metadata)
                    doc.page_content = clean_text(doc.page_content)
                
                # Enhance documents with academic metadata
                enhanced_documents = []
                for doc in documents:
                    # Convert Document to dict, enhance, then convert back
                    doc_dict = {"page_content": doc.page_content, "metadata": doc.metadata}
                    enhanced_doc_dict = enhance_document_with_academic_metadata(doc_dict)
                    enhanced_doc = Document(
                        page_content=enhanced_doc_dict["page_content"],
                        metadata=enhanced_doc_dict["metadata"]
                    )
                    enhanced_documents.append(enhanced_doc)
                
                return enhanced_documents
            except ImportError:
                logger.error("Cannot import PDF reader. Install pypdf or langchain.")
                return []
        
    except Exception as e:
        logger.error(f"Error processing PDF {filepath}: {e}")
        logger.debug(traceback.format_exc())
        return []

def clean_text(text: str) -> str:
    """
    Enhanced text cleaning optimized for academic documents.
    
    Args:
        text: Raw text from PDF
        
    Returns:
        Cleaned and normalized text
    """
    if not text:
        return ""
    
    # Remove control characters
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    
    # Remove common headers/footers
    text = re.sub(r'(?i)(page|halaman)\s*\d+\s*(of|dari)\s*\d+', '', text)
    text = re.sub(r'(?i)(upn|informatika|veteran|yogyakarta)\s*\|\s*(page|halaman)\s*\d+', '', text)
    
    # Fix Indonesian special characters
    text = text.replace('…', '...')
    
    # Fix hyphenated words at line breaks
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    text = re.sub(r'([a-z,;:])\n([a-z])', r'\1 \2', text)
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Standardize newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Fix spacing around punctuation
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)
    
    # Expand UPN abbreviations
    text = expand_upn_abbreviations(text)
    
    # Remove leading/trailing whitespace
    return text.strip()

def expand_upn_abbreviations(text: str) -> str:
    """
    Expand UPN-specific abbreviations to improve retrieval and comprehension.
    
    Args:
        text: Input text
        
    Returns:
        Text with expanded abbreviations
    """
    # Only perform first-instance expansion to prevent text bloat
    expanded_text = text
    processed_abbrs = set()
    
    for abbr, expansion in config.UPN_ABBREVIATIONS.items():
        # Only expand standalone abbreviations with word boundaries
        pattern = r'\b' + re.escape(abbr) + r'\b'
        
        # Find all instances
        matches = list(re.finditer(pattern, expanded_text))
        
        # Only expand the first instance if not already processed
        if matches and abbr not in processed_abbrs:
            first_match = matches[0]
            start, end = first_match.span()
            
            # Expand only the first occurrence
            expanded_text = (
                expanded_text[:start] + 
                f"{abbr} ({expansion})" + 
                expanded_text[end:]
            )
            
            # Mark as processed
            processed_abbrs.add(abbr)
    
    return expanded_text

def extract_academic_entities(text: str) -> Dict[str, List[str]]:
    """
    Extract academic entities from text to enhance metadata.
    
    Args:
        text: Document text
        
    Returns:
        Dictionary of entity types and extracted entities
    """
    text_lower = text.lower()
    entities = {
        "courses": [],
        "people": [],
        "locations": [],
        "semesters": [],
        "deadlines": [],
    }
    
    # Extract course codes and names
    course_patterns = [
        r'\b[A-Z]{2,4}\d{3,4}\b',  # Course codes like MK123, IF101
        r'\b(?:Mata Kuliah|MK)\s+([A-Z][a-zA-Z\s]+)',  # Course names
    ]
    for pattern in course_patterns:
        matches = re.findall(pattern, text)
        if matches:
            entities["courses"].extend(matches)
    
    # Extract people (faculty, staff)
    people_patterns = [
        r'(?:Dr\.|Prof\.|Ir\.)\s+([A-Z][a-zA-Z\s\.]+)',  # People with titles
        r'(?:Bapak|Ibu|Pak|Bu)\s+([A-Z][a-zA-Z\s]+)',  # People with honorifics
    ]
    for pattern in people_patterns:
        matches = re.findall(pattern, text)
        if matches:
            entities["people"].extend(matches)
    
    # Extract locations
    location_patterns = [
        r'(?:Gedung|Ruang|Lab|Laboratorium)\s+([A-Z][a-zA-Z0-9\s\.]+)',
        r'(?:Kampus|Fakultas)\s+([A-Z][a-zA-Z\s]+)',
    ]
    for pattern in location_patterns:
        matches = re.findall(pattern, text)
        if matches:
            entities["locations"].extend(matches)
    
    # Extract semesters
    semester_patterns = [
        r'[Ss]emester\s+(\d+)',
        r'[Ss]emester\s+(I|II|III|IV|V|VI|VII|VIII)',
    ]
    for pattern in semester_patterns:
        matches = re.findall(pattern, text)
        if matches:
            entities["semesters"].extend(matches)
    
    # Extract deadlines
    deadline_patterns = [
        r'(\d{1,2}\s+(?:Januari|Februari|Maret|April|Mei|Juni|Juli|Agustus|September|Oktober|November|Desember)\s+\d{4})',
        r'deadline\s+(\d{1,2}\s+(?:Januari|Februari|Maret|April|Mei|Juni|Juli|Agustus|September|Oktober|November|Desember))',
    ]
    for pattern in deadline_patterns:
        matches = re.findall(pattern, text_lower)
        if matches:
            entities["deadlines"].extend(matches)
    
    # Remove duplicates while preserving order
    for entity_type in entities:
        entities[entity_type] = list(dict.fromkeys(entities[entity_type]))
    
    return entities

def enhance_document_with_academic_metadata(document: Dict) -> Dict:
    """
    Enhance document with academic-specific metadata for better retrieval.
    
    Args:
        document: Document dictionary
        
    Returns:
        Enhanced document dictionary
    """
    # Create a copy to avoid modifying the original
    enhanced_doc = {
        "page_content": document["page_content"],
        "metadata": document["metadata"].copy()
    }
    
    text = document["page_content"]
    text_lower = text.lower()
    
    # Get document category from metadata or determine it
    category = enhanced_doc["metadata"].get("category", "umum")
    
    # Enhance metadata based on document category
    if category == "dosen":
        # Look for faculty names and titles
        name_patterns = [
            r'(?:Dr\.|Prof\.|Ir\.)\s+([A-Z][a-zA-Z\s\.]+)',  # With academic titles
            r'(?:Ketua|Kepala|Koordinator)\s+(?:Jurusan|Program\s+Studi)[^.]*?([A-Z][a-zA-Z\s\.]+)',  # With positions
        ]
        
        faculty_names = []
        for pattern in name_patterns:
            matches = re.findall(pattern, text)
            faculty_names.extend([name.strip() for name in matches])
            
        if faculty_names:
            enhanced_doc["metadata"]["faculty_names"] = faculty_names
            enhanced_doc["metadata"]["content_type"] = "info_dosen"
            enhanced_doc["metadata"]["importance"] = "high"
    
    elif category == "profil":
        # Check for vision/mission statements
        if re.search(r'(?i)visi\s+(?:program\s+studi|jurusan|fakultas)', text):
            enhanced_doc["metadata"]["content_type"] = "pernyataan_visit"
            enhanced_doc["metadata"]["importance"] = "very_high"
        
        if re.search(r'(?i)misi\s+(?:program\s+studi|jurusan|fakultas)', text):
            enhanced_doc["metadata"]["content_type"] = "pernyataan_misi"
            enhanced_doc["metadata"]["importance"] = "very_high"
    
    elif category == "kurikulum":
        # Check for semester and course information
        semester_match = re.search(r'(?i)semester\s+(\d+|I{1,3}|IV|VI{1,3})', text)
        if semester_match:
            enhanced_doc["metadata"]["semester"] = semester_match.group(1)
            enhanced_doc["metadata"]["content_type"] = "info_kurikulum"
            
        # Check for SKS information
        sks_match = re.search(r'(\d+)\s+(?:SKS|sks)', text)
        if sks_match:
            enhanced_doc["metadata"]["credits"] = sks_match.group(1)
    
    elif category == "fasilitas":
        # Check for laboratory information
        if re.search(r'(?i)lab(?:oratorium)?', text):
            lab_names = re.findall(r'(?:Lab(?:oratorium)?)\s+([A-Za-z][A-Za-z\s]+)', text)
            if lab_names:
                enhanced_doc["metadata"]["lab_names"] = lab_names
                enhanced_doc["metadata"]["content_type"] = "info_fasilitas"
                enhanced_doc["metadata"]["importance"] = "high"
    
    elif category == "tugas_akhir":
        # Check for thesis-related information
        if re.search(r'(?i)tugas\s+akhir|skripsi|sidang', text):
            enhanced_doc["metadata"]["content_type"] = "info_tugas_akhir"
            enhanced_doc["metadata"]["importance"] = "high"
            
            # Check for procedural information
            if re.search(r'(?i)prosedur|langkah|tahap|alur', text):
                enhanced_doc["metadata"]["is_procedure"] = True
            
            # Check for requirements
            if re.search(r'(?i)syarat|ketentuan|persyaratan', text):
                enhanced_doc["metadata"]["contains_requirements"] = True
    
    # Extract additional academic entities to enrich metadata
    entities = extract_academic_entities(text)
    for entity_type, entity_list in entities.items():
        if entity_list:
            enhanced_doc["metadata"][entity_type] = entity_list
    
    return enhanced_doc

def enhance_documents_with_academic_metadata(documents: List[Dict]) -> List[Dict]:
    """
    Process a batch of documents to add academic metadata.
    
    Args:
        documents: List of document dictionaries
        
    Returns:
        List of enhanced document dictionaries
    """
    enhanced_docs = []
    
    for doc in documents:
        enhanced_doc = enhance_document_with_academic_metadata(doc)
        enhanced_docs.append(enhanced_doc)
    
    return enhanced_docs

def semantic_splitting(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Split text semantically by respecting paragraph and section boundaries.
    
    Args:
        text: Text to split
        chunk_size: Target chunk size
        chunk_overlap: Target chunk overlap
        
    Returns:
        List of text chunks
    """
    # Split by paragraphs first
    paragraphs = re.split(r'\n\s*\n', text)
    
    chunks = []
    current_chunk = ""
    current_size = 0
    
    for para in paragraphs:
        para_size = len(para)
        
        if current_size + para_size <= chunk_size:
            # Add to current chunk
            current_chunk += para + "\n\n"
            current_size += para_size + 2  # +2 for the newlines
        else:
            # Check if we need to start a new chunk
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            # Is this paragraph too big for a single chunk?
            if para_size > chunk_size:
                # Split large paragraph into sentences
                sentences = re.split(r'(?<=[.!?])\s+', para)
                
                current_chunk = ""
                current_size = 0
                
                for sentence in sentences:
                    sentence_size = len(sentence)
                    
                    if current_size + sentence_size <= chunk_size:
                        current_chunk += sentence + " "
                        current_size += sentence_size + 1
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        
                        # Start new chunk with this sentence
                        if sentence_size > chunk_size:
                            # Split very long sentences (rare in academic texts)
                            words = sentence.split()
                            current_chunk = ""
                            current_size = 0
                            
                            for word in words:
                                if current_size + len(word) <= chunk_size:
                                    current_chunk += word + " "
                                    current_size += len(word) + 1
                                else:
                                    chunks.append(current_chunk.strip())
                                    current_chunk = word + " "
                                    current_size = len(word) + 1
                        else:
                            current_chunk = sentence + " "
                            current_size = sentence_size + 1
            else:
                # Start new chunk with this paragraph
                current_chunk = para + "\n\n"
                current_size = para_size + 2
    
    # Add the last chunk if not empty
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # Apply overlap
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped_chunks = [chunks[0]]
        
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i-1]
            curr_chunk = chunks[i]
            
            # Calculate overlapping section
            overlap_words = min(chunk_overlap // 5, len(prev_chunk.split()))
            if overlap_words > 0:
                overlap_text = " ".join(prev_chunk.split()[-overlap_words:])
                
                # Add overlapping text to the beginning of current chunk
                overlapped_chunks.append(overlap_text + " " + curr_chunk)
            else:
                overlapped_chunks.append(curr_chunk)
        
        return overlapped_chunks
    
    return chunks

def preserve_critical_sections(text: str, chunk_size: int, chunk_overlap: int, category: str) -> List[str]:
    """
    Split text with special handling for critical sections based on document category.
    
    Args:
        text: Text to split
        chunk_size: Target chunk size
        chunk_overlap: Target chunk overlap
        category: Document category
        
    Returns:
        List of text chunks
    """
    # Define patterns for critical sections by category
    critical_patterns = {
        "dosen": [
            r'(?:Dr\.|Prof\.|Ir\.)\s+([A-Z][a-zA-Z\s\.]+)',  # Faculty with titles
            r'(?:Ketua|Kepala|Koordinator)\s+(?:Jurusan|Program\s+Studi)[^.]*?([A-Z][a-zA-Z\s\.]+)',  # Leadership positions
        ],
        "profil": [
            r'(?i)Visi\s+Program\s+Studi[^\n]*\n(.*?)(?=\n\s*\n|\Z)',  # Vision statements
            r'(?i)Misi\s+Program\s+Studi[^\n]*\n(.*?)(?=\n\s*\n|\Z)',  # Mission statements
        ],
        "kurikulum": [
            r'(?i)Mata\s+Kuliah\s+SEMESTER\s+\d+[^\n]*\n(.*?)(?=Mata\s+Kuliah\s+SEMESTER|\Z)',  # Semester course lists
        ],
        "fasilitas": [
            r'(?i)Laboratorium[^\n]*\n(.*?)(?=\n\s*\n|\Z)',  # Laboratory lists
        ]
    }
    
    # Get relevant patterns for this category
    patterns = critical_patterns.get(category, [])
    
    if not patterns:
        # If no special patterns, use standard semantic splitting
        return semantic_splitting(text, chunk_size, chunk_overlap)
    
    # Extract critical sections
    critical_sections = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        for match in matches:
            if isinstance(match, tuple):
                critical_sections.extend(match)
            else:
                critical_sections.append(match)
    
    # Split text into paragraphs
    paragraphs = re.split(r'\n\s*\n', text)
    
    # Process paragraphs
    chunks = []
    current_chunk = ""
    current_size = 0
    
    for para in paragraphs:
        # Check if this paragraph contains a critical section
        is_critical = any(critical in para for critical in critical_sections)
        
        if is_critical:
            # Add current chunk if not empty
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""
                current_size = 0
            
            # Add critical paragraph as its own chunk
            chunks.append(para.strip())
        else:
            # Regular paragraph processing
            para_size = len(para)
            
            if current_size + para_size <= chunk_size:
                current_chunk += para + "\n\n"
                current_size += para_size + 2
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = para + "\n\n"
                current_size = para_size + 2
    
    # Add final chunk if not empty
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

def optimize_chunking_for_document_type(document: Dict, text_splitter) -> List[Dict]:
    """
    Apply document-type specific chunking optimization.
    
    Args:
        document: Document dictionary
        text_splitter: Text splitter instance
        
    Returns:
        List of chunked document dictionaries
    """
    category = document["metadata"].get("category", "umum")
    content = document["page_content"]
    
    # Define specialized chunk sizes based on document category
    chunk_configs = {
        "dosen": (800, 200),  # (size, overlap) for faculty info (larger chunks)
        "profil": (1000, 300),  # Vision/mission requires context
        "kurikulum": (700, 150),  # Curriculum info
        "fasilitas": (500, 100),  # Facility info
        "tugas_akhir": (600, 120),  # Thesis procedures
        "peraturan": (600, 150),  # Regulations
        "umum": (500, 100)  # Default
    }
    
    # Get appropriate chunk configuration
    chunk_size, chunk_overlap = chunk_configs.get(category, chunk_configs["umum"])
    
    # Apply category-specific chunking
    if category in ["dosen", "profil", "kurikulum", "fasilitas"]:
        # Use specialized splitting that preserves critical sections
        chunks = preserve_critical_sections(content, chunk_size, chunk_overlap, category)
    else:
        # Use standard semantic splitting
        chunks = semantic_splitting(content, chunk_size, chunk_overlap)
    
    # Create chunk documents with metadata
    chunk_docs = []
    for i, chunk_text in enumerate(chunks):
        chunk_metadata = document["metadata"].copy()
        chunk_metadata["chunk_id"] = i
        chunk_metadata["chunk_total"] = len(chunks)
        
        # Create a document dictionary for the chunk
        chunk_doc = {
            "page_content": chunk_text,
            "metadata": chunk_metadata
        }
        
        # Enhance with additional metadata based on chunk content
        enhanced_chunk = enhance_document_with_academic_metadata(chunk_doc)
        chunk_docs.append(enhanced_chunk)
    
    return chunk_docs