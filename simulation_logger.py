"""
Simulation Logger untuk dokumentasi proses faktual chatbot akademik
Mencatat proses chunking, embedding, retrieval, dan response generation
untuk keperluan simulasi di Bab 3 skripsi
"""

import os
import json
import time
import hashlib
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Tuple
from pathlib import Path
import nltk
from rank_bm25 import BM25Okapi

from config import config
from document_store import DocumentStore
from chatbot import AcademicChatbot
from langchain.docstore.document import Document

class SimulationLogger:
    """Logger untuk mencatat proses faktual sistem chatbot"""
    
    def __init__(self):
        """Initialize simulation logger"""
        self.simulation_dir = config.BASE_DIR / "simulation_logs"
        self.simulation_dir.mkdir(exist_ok=True)
        
        # Load test cases
        self.test_cases = self._load_test_cases()
        
        # Initialize components
        self.doc_store = None
        self.chatbot = None
        
        # Storage for logged data
        self.simulation_data = {
            "timestamp": datetime.now().isoformat(),
            "document_processing": {},
            "test_case_simulations": []
        }
        
    def _load_test_cases(self) -> List[Dict]:
        """Load test cases from evaluation results"""
        results_path = config.EVALUATION_DIR / "latest_results.json"
        if os.path.exists(results_path):
            with open(results_path, "r", encoding="utf-8") as f:
                results = json.load(f)
                return [
                    {
                        "query": item["query"],
                        "expected_answer": item["expected_answer"],
                        "category": item["category"]
                    }
                    for item in results["detailed_results"]
                ]
        else:
            # Fallback test cases
            return [
                {
                    "query": "Apa visi dari Program Studi Informatika UPN Yogyakarta?",
                    "expected_answer": "Visi Program Studi Informatika Program Sarjana adalah \"Menjadi Program Studi Informatika Program Sarjana yang unggul di bidang geoinformatika, berlandaskan bela negara di era global pada tahun 2027\".",
                    "category": "profil"
                },
                {
                    "query": "Apa saja mata kuliah semester 1 Informatika?",
                    "expected_answer": "Mata kuliah semester 1 di Informatika UPN Yogyakarta meliputi: Pendidikan Agama (2 SKS), Pendidikan Pancasila (2 SKS), Olah Raga I (1 SKS), Konsep Teknologi (2 SKS), Matematika Diskrit (3 SKS), Kalkulus (2 SKS), Algoritma dan Pemrograman (2 SKS), Sistem Teknologi Basis Data (3 SKS), Logika Informatika (2 SKS), Praktikum Algoritma dan Pemrograman (1 SKS), dan Praktikum Implementasi Basis Data (1 SKS), dengan total 21 SKS.",
                    "category": "kurikulum"
                },
                {
                    "query": "Siapa Ketua Jurusan Informatika saat ini?",
                    "expected_answer": "Ketua Jurusan Informatika UPN \"Veteran\" Yogyakarta adalah Dr. Heriyanto, S.Kom., M.Cs.",
                    "category": "dosen"
                }
            ]
    
    def initialize_components(self):
        """Initialize document store and chatbot"""
        print("Initializing Document Store...")
        self.doc_store = DocumentStore()
        
        print("Initializing Chatbot...")
        self.chatbot = AcademicChatbot()
        
        # Log document processing information
        self._log_document_processing()
    
    def _log_document_processing(self):
        """Log document processing statistics"""
        if not self.doc_store.document_chunks:
            return
            
        print("Logging document processing information...")
        
        # Basic statistics
        total_chunks = len(self.doc_store.document_chunks)
        total_documents = len(set(chunk.metadata.get('source', 'unknown') 
                                for chunk in self.doc_store.document_chunks))
        
        # Chunk size statistics
        chunk_sizes = [len(chunk.page_content) for chunk in self.doc_store.document_chunks]
        avg_chunk_size = np.mean(chunk_sizes)
        
        # Document categories
        categories = {}
        for chunk in self.doc_store.document_chunks:
            category = chunk.metadata.get('category', 'umum')
            if category not in categories:
                categories[category] = 0
            categories[category] += 1
        
        # Sample chunks for detailed analysis
        sample_chunks = []
        for i, chunk in enumerate(self.doc_store.document_chunks[:5]):  # First 5 chunks
            sample_chunks.append({
                "chunk_id": i,
                "source": chunk.metadata.get('source', 'unknown'),
                "category": chunk.metadata.get('category', 'umum'),
                "size": len(chunk.page_content),
                "content_preview": chunk.page_content[:200] + "..." if len(chunk.page_content) > 200 else chunk.page_content,
                "metadata": chunk.metadata
            })
        
        self.simulation_data["document_processing"] = {
            "total_chunks": total_chunks,
            "total_documents": total_documents,
            "avg_chunk_size": float(avg_chunk_size),
            "chunk_size_stats": {
                "min": int(np.min(chunk_sizes)),
                "max": int(np.max(chunk_sizes)),
                "std": float(np.std(chunk_sizes))
            },
            "categories_distribution": categories,
            "sample_chunks": sample_chunks
        }
    
    def simulate_query_processing(self, query: str, expected_answer: str = "", category: str = "umum") -> Dict[str, Any]:
        """Simulate and log detailed query processing"""
        print(f"Simulating query: {query[:50]}...")
        
        simulation_log = {
            "query": query,
            "expected_answer": expected_answer,
            "category": category,
            "timestamp": datetime.now().isoformat(),
            "steps": {}
        }
        
        # Step 1: Query Analysis
        start_time = time.time()
        query_type = self.chatbot._determine_query_type(query)
        is_general, general_category = self.chatbot._is_general_query(query)
        
        simulation_log["steps"]["1_query_analysis"] = {
            "processing_time": time.time() - start_time,
            "query_type": query_type,
            "is_general": is_general,
            "general_category": general_category,
            "query_length": len(query),
            "query_words": len(query.split())
        }
        
        # Step 2: BM25 Retrieval
        start_time = time.time()
        bm25_results = self._simulate_bm25_retrieval(query)
        
        simulation_log["steps"]["2_bm25_retrieval"] = {
            "processing_time": time.time() - start_time,
            "results": bm25_results
        }
        
        # Step 3: Semantic Search
        start_time = time.time()
        semantic_results = self._simulate_semantic_search(query)
        
        simulation_log["steps"]["3_semantic_search"] = {
            "processing_time": time.time() - start_time,
            "results": semantic_results
        }
        
        # Step 4: Hybrid Score Combination
        start_time = time.time()
        hybrid_results = self._simulate_hybrid_combination(bm25_results, semantic_results)
        
        simulation_log["steps"]["4_hybrid_combination"] = {
            "processing_time": time.time() - start_time,
            "bm25_weight": config.BM25_WEIGHT,
            "semantic_weight": config.SEMANTIC_WEIGHT,
            "results": hybrid_results
        }
        
        # Step 5: Context Organization
        start_time = time.time()
        relevant_chunks = self.doc_store.get_relevant_chunks(query, max_chunks=5)
        context = self.chatbot._organize_context(relevant_chunks)
        
        simulation_log["steps"]["5_context_organization"] = {
            "processing_time": time.time() - start_time,
            "selected_chunks": len(relevant_chunks),
            "context_length": len(context),
            "sources": list(set(chunk.metadata.get('source', 'unknown') for chunk in relevant_chunks)),
            "context_preview": context[:300] + "..." if len(context) > 300 else context
        }
        
        # Step 6: Prompt Engineering
        start_time = time.time()
        prompt = self.chatbot._create_optimized_prompt(query, context)
        
        simulation_log["steps"]["6_prompt_engineering"] = {
            "processing_time": time.time() - start_time,
            "prompt_length": len(prompt),
            "prompt_preview": prompt[:500] + "..." if len(prompt) > 500 else prompt
        }
        
        # Step 7: Response Generation
        start_time = time.time()
        generated_answer, sources = self.chatbot.generate_response(query, relevant_chunks)
        response_time = time.time() - start_time
        
        simulation_log["steps"]["7_response_generation"] = {
            "processing_time": response_time,
            "answer_length": len(generated_answer),
            "generated_answer": generated_answer,
            "sources": sources,
            "answer_preview": generated_answer[:200] + "..." if len(generated_answer) > 200 else generated_answer
        }
        
        # Calculate total processing time
        simulation_log["total_processing_time"] = sum(
            step.get("processing_time", 0) for step in simulation_log["steps"].values()
        )
        
        return simulation_log
    
    def _simulate_bm25_retrieval(self, query: str) -> Dict[str, Any]:
        """Simulate BM25 retrieval with detailed logging"""
        if not self.doc_store.bm25_index:
            return {"error": "BM25 index not available"}
        
        # Tokenize query
        try:
            tokenized_query = nltk.word_tokenize(query.lower())
        except:
            tokenized_query = query.lower().split()
        
        # Get BM25 scores
        scores = self.doc_store.bm25_index.get_scores(tokenized_query)
        
        # Get top 5 results with detailed scoring
        top_indices = np.argsort(scores)[-5:][::-1]
        
        detailed_results = []
        for i, idx in enumerate(top_indices):
            if scores[idx] > 0:
                chunk = self.doc_store.document_chunks[idx]
                detailed_results.append({
                    "rank": i + 1,
                    "score": float(scores[idx]),
                    "chunk_index": int(idx),
                    "source": chunk.metadata.get('source', 'unknown'),
                    "category": chunk.metadata.get('category', 'umum'),
                    "content_preview": chunk.page_content[:150] + "..." if len(chunk.page_content) > 150 else chunk.page_content,
                    "content_length": len(chunk.page_content)
                })
        
        return {
            "tokenized_query": tokenized_query,
            "query_terms": len(tokenized_query),
            "max_score": float(np.max(scores)) if len(scores) > 0 else 0,
            "min_score": float(np.min(scores)) if len(scores) > 0 else 0,
            "avg_score": float(np.mean(scores)) if len(scores) > 0 else 0,
            "top_results": detailed_results
        }
    
    def _simulate_semantic_search(self, query: str) -> Dict[str, Any]:
        """Simulate semantic search with detailed logging"""
        if not self.doc_store.embedding_model:
            return {"error": "Embedding model not available"}
        
        try:
            # Generate query embedding
            query_embedding = self.doc_store.embedding_model.encode(query, convert_to_numpy=True)
            
            # Calculate similarities for top 5 chunks only (for performance)
            similarities = []
            for i, chunk in enumerate(self.doc_store.document_chunks[:100]):  # Limit to first 100 for demo
                # Get or calculate chunk embedding
                text_hash = hashlib.md5(chunk.page_content.encode()).hexdigest()
                
                if text_hash in self.doc_store.embedding_cache:
                    chunk_embedding = self.doc_store.embedding_cache[text_hash]
                else:
                    chunk_embedding = self.doc_store.embedding_model.encode(chunk.page_content, convert_to_numpy=True)
                
                # Calculate cosine similarity
                similarity = np.dot(query_embedding, chunk_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(chunk_embedding)
                )
                
                similarities.append({
                    "chunk_index": i,
                    "similarity": float(similarity),
                    "chunk": chunk
                })
            
            # Sort by similarity and get top 5
            similarities.sort(key=lambda x: x["similarity"], reverse=True)
            top_similarities = similarities[:5]
            
            detailed_results = []
            for i, item in enumerate(top_similarities):
                chunk = item["chunk"]
                detailed_results.append({
                    "rank": i + 1,
                    "similarity": item["similarity"],
                    "chunk_index": item["chunk_index"],
                    "source": chunk.metadata.get('source', 'unknown'),
                    "category": chunk.metadata.get('category', 'umum'),
                    "content_preview": chunk.page_content[:150] + "..." if len(chunk.page_content) > 150 else chunk.page_content,
                    "content_length": len(chunk.page_content)
                })
            
            return {
                "query_embedding_shape": query_embedding.shape,
                "embedding_model": config.EMBEDDING_MODEL,
                "processed_chunks": len(similarities),
                "max_similarity": max(similarities, key=lambda x: x["similarity"])["similarity"] if similarities else 0,
                "min_similarity": min(similarities, key=lambda x: x["similarity"])["similarity"] if similarities else 0,
                "top_results": detailed_results
            }
            
        except Exception as e:
            return {"error": f"Semantic search failed: {str(e)}"}
    
    def _simulate_hybrid_combination(self, bm25_results: Dict, semantic_results: Dict) -> Dict[str, Any]:
        """Simulate hybrid score combination"""
        if "error" in bm25_results or "error" in semantic_results:
            return {"error": "Cannot combine results due to upstream errors"}
        
        # Combine top results from both methods
        combined_scores = {}
        
        # Process BM25 results
        if "top_results" in bm25_results:
            max_bm25_score = bm25_results.get("max_score", 1)
            for result in bm25_results["top_results"]:
                chunk_idx = result["chunk_index"]
                normalized_bm25 = result["score"] / max_bm25_score if max_bm25_score > 0 else 0
                combined_scores[chunk_idx] = {
                    "bm25_score": result["score"],
                    "bm25_normalized": normalized_bm25,
                    "semantic_score": 0,
                    "source": result["source"],
                    "category": result["category"],
                    "content_preview": result["content_preview"]
                }
        
        # Process semantic results
        if "top_results" in semantic_results:
            for result in semantic_results["top_results"]:
                chunk_idx = result["chunk_index"]
                if chunk_idx in combined_scores:
                    combined_scores[chunk_idx]["semantic_score"] = result["similarity"]
                else:
                    combined_scores[chunk_idx] = {
                        "bm25_score": 0,
                        "bm25_normalized": 0,
                        "semantic_score": result["similarity"],
                        "source": result["source"],
                        "category": result["category"],
                        "content_preview": result["content_preview"]
                    }
        
        # Calculate combined scores
        final_results = []
        for chunk_idx, scores in combined_scores.items():
            hybrid_score = (config.BM25_WEIGHT * scores["bm25_normalized"]) + (config.SEMANTIC_WEIGHT * scores["semantic_score"])
            
            final_results.append({
                "chunk_index": chunk_idx,
                "bm25_score": scores["bm25_score"],
                "bm25_normalized": scores["bm25_normalized"],
                "semantic_score": scores["semantic_score"],
                "hybrid_score": hybrid_score,
                "source": scores["source"],
                "category": scores["category"],
                "content_preview": scores["content_preview"]
            })
        
        # Sort by hybrid score
        final_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        
        return {
            "combination_formula": f"{config.BM25_WEIGHT} * BM25_normalized + {config.SEMANTIC_WEIGHT} * semantic_score",
            "total_candidates": len(combined_scores),
            "top_results": final_results[:5]
        }
    
    def run_simulation_for_test_cases(self, max_cases: int = 5):
        """Run simulation for selected test cases"""
        print(f"Running simulation for {min(max_cases, len(self.test_cases))} test cases...")
        
        # Initialize components
        self.initialize_components()
        
        # Process test cases
        for i, test_case in enumerate(self.test_cases[:max_cases]):
            print(f"Processing test case {i+1}/{max_cases}")
            
            simulation_result = self.simulate_query_processing(
                test_case["query"],
                test_case.get("expected_answer", ""),
                test_case.get("category", "umum")
            )
            
            self.simulation_data["test_case_simulations"].append(simulation_result)
        
        # Save results
        self._save_simulation_data()
        print(f"Simulation completed. Results saved to {self.simulation_dir}")
    
    def _save_simulation_data(self):
        """Save simulation data to files"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save complete simulation data
        simulation_file = self.simulation_dir / f"simulation_data_{timestamp}.json"
        with open(simulation_file, "w", encoding="utf-8") as f:
            json.dump(self.simulation_data, f, ensure_ascii=False, indent=2)
        
        # Also save as latest
        latest_file = self.simulation_dir / "latest_simulation.json"
        with open(latest_file, "w", encoding="utf-8") as f:
            json.dump(self.simulation_data, f, ensure_ascii=False, indent=2)
        
        # Generate summary report
        self._generate_summary_report(timestamp)
    
    def _generate_summary_report(self, timestamp: str):
        """Generate a summary report in markdown"""
        report_content = self._create_markdown_report()
        
        report_file = self.simulation_dir / f"simulation_report_{timestamp}.md"
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_content)
        
        # Also save as latest
        latest_report = self.simulation_dir / "latest_simulation_report.md"
        with open(latest_report, "w", encoding="utf-8") as f:
            f.write(report_content)
    
    def _create_markdown_report(self) -> str:
        """Create markdown report from simulation data"""
        doc_proc = self.simulation_data.get("document_processing", {})
        test_sims = self.simulation_data.get("test_case_simulations", [])
        
        report = f"""# Laporan Simulasi Faktual Chatbot Akademik Informatika UPN Yogyakarta

Tanggal: {datetime.now().strftime("%d %B %Y %H:%M:%S")}

## 1. Statistik Pemrosesan Dokumen

- **Total Chunks**: {doc_proc.get('total_chunks', 0)}
- **Total Dokumen**: {doc_proc.get('total_documents', 0)}
- **Rata-rata Ukuran Chunk**: {doc_proc.get('avg_chunk_size', 0):.0f} karakter
- **Ukuran Chunk Min/Max**: {doc_proc.get('chunk_size_stats', {}).get('min', 0)} / {doc_proc.get('chunk_size_stats', {}).get('max', 0)} karakter

### Distribusi Kategori Dokumen:
"""
        
        categories = doc_proc.get('categories_distribution', {})
        for category, count in categories.items():
            report += f"- **{category.title()}**: {count} chunks\n"
        
        report += "\n## 2. Contoh Chunks Terproses\n\n"
        
        sample_chunks = doc_proc.get('sample_chunks', [])
        for chunk in sample_chunks[:3]:
            report += f"""### Chunk {chunk['chunk_id'] + 1}
- **Sumber**: {chunk['source']}
- **Kategori**: {chunk['category']}
- **Ukuran**: {chunk['size']} karakter
- **Preview**: {chunk['content_preview']}

"""
        
        report += "## 3. Hasil Simulasi Test Cases\n\n"
        
        for i, sim in enumerate(test_sims):
            report += f"""### Test Case {i+1}: {sim['category'].title()}

**Query**: {sim['query']}

**Waktu Pemrosesan Total**: {sim.get('total_processing_time', 0):.3f} detik

#### Tahapan Pemrosesan:

"""
            
            steps = sim.get('steps', {})
            for step_key, step_data in steps.items():
                step_name = step_key.replace('_', ' ').title()
                processing_time = step_data.get('processing_time', 0)
                report += f"**{step_name}**: {processing_time:.3f} detik\n"
                
                if 'bm25_retrieval' in step_key:
                    bm25_data = step_data.get('results', {})
                    if 'top_results' in bm25_data:
                        report += f"  - Query terms: {bm25_data.get('query_terms', 0)}\n"
                        report += f"  - Max BM25 score: {bm25_data.get('max_score', 0):.3f}\n"
                        report += f"  - Top result score: {bm25_data['top_results'][0]['score']:.3f}\n" if bm25_data['top_results'] else ""
                
                elif 'semantic_search' in step_key:
                    semantic_data = step_data.get('results', {})
                    if 'top_results' in semantic_data:
                        report += f"  - Processed chunks: {semantic_data.get('processed_chunks', 0)}\n"
                        report += f"  - Max similarity: {semantic_data.get('max_similarity', 0):.3f}\n"
                        report += f"  - Top result similarity: {semantic_data['top_results'][0]['similarity']:.3f}\n" if semantic_data['top_results'] else ""
                
                elif 'hybrid_combination' in step_key:
                    hybrid_data = step_data.get('results', {})
                    report += f"  - Combination formula: {hybrid_data.get('combination_formula', 'N/A')}\n"
                    report += f"  - Total candidates: {hybrid_data.get('total_candidates', 0)}\n"
                
                elif 'context_organization' in step_key:
                    report += f"  - Selected chunks: {step_data.get('selected_chunks', 0)}\n"
                    report += f"  - Context length: {step_data.get('context_length', 0)} karakter\n"
                    report += f"  - Sources: {', '.join(step_data.get('sources', []))}\n"
                
                elif 'response_generation' in step_key:
                    report += f"  - Answer length: {step_data.get('answer_length', 0)} karakter\n"
                    report += f"  - Sources: {', '.join(step_data.get('sources', []))}\n"
                    report += f"  - Preview: {step_data.get('answer_preview', 'N/A')}\n"
                
                report += "\n"
            
            report += "---\n\n"
        
        # Add performance summary
        if test_sims:
            avg_time = np.mean([sim.get('total_processing_time', 0) for sim in test_sims])
            report += f"""## 4. Ringkasan Performa

- **Rata-rata waktu pemrosesan**: {avg_time:.3f} detik
- **Test cases yang diproses**: {len(test_sims)}
- **Model LLM**: {config.LLM_MODEL}
- **Model Embedding**: {config.EMBEDDING_MODEL}
- **Bobot Hybrid Retrieval**: BM25 ({config.BM25_WEIGHT}) + Semantic ({config.SEMANTIC_WEIGHT})

## 5. Konfigurasi Sistem

- **Chunk Size**: {config.CHUNK_SIZE}
- **Chunk Overlap**: {config.CHUNK_OVERLAP}
- **Top-K Retrieval**: {config.TOP_K}
- **LLM Temperature**: {config.LLM_PARAMETERS.get('temperature', 'N/A')}
- **Max Tokens**: {config.LLM_PARAMETERS.get('num_predict', 'N/A')}
"""
        
        return report

def main():
    """Main function to run simulation logging"""
    logger = SimulationLogger()
    
    # Run simulation for 5 test cases (you can adjust this number)
    logger.run_simulation_for_test_cases(max_cases=5)
    
    print("Simulation logging completed!")
    print(f"Check {logger.simulation_dir} for results")

if __name__ == "__main__":
    main()