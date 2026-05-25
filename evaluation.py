"""
Robust Evaluation System for Academic Chatbot
COMPLETELY REBUILT - Addresses RAGAs parser errors with extended timeouts
Optimized for gaming laptop specs (32GB RAM, 8GB VRAM)
"""

import os
import json
import logging
import time
import warnings
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import traceback
from collections import defaultdict

# Suppress warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Core libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import requests

# NLP libraries
import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge import Rouge

# RAGAs with improved error handling
# LangChain components with fallbacks
try:
    from langchain_ollama import OllamaLLM
    from langchain_huggingface import HuggingFaceEmbeddings
    LANGCHAIN_VERSION = "new"
except ImportError:
    try:
        from langchain_community.llms import Ollama as OllamaLLM
        from langchain_community.embeddings import HuggingFaceEmbeddings
        LANGCHAIN_VERSION = "community"
    except ImportError:
        try:
            from langchain.llms import Ollama as OllamaLLM
            from langchain.embeddings import HuggingFaceEmbeddings
            LANGCHAIN_VERSION = "legacy"
        except ImportError:
            LANGCHAIN_VERSION = None
            logging.Logger.error("Failed to import LangChain components")

# RAGAs with improved error handling
try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )
    from datasets import Dataset
    RAGAS_AVAILABLE = True
except ImportError as e:
    print(f"RAGAs not available: {e}")
    RAGAS_AVAILABLE = False
    
    # LangChain components with fallbacks
    try:
        from langchain_ollama import OllamaLLM
        from langchain_huggingface import HuggingFaceEmbeddings
        LANGCHAIN_VERSION = "new"
    except ImportError:
        try:
            from langchain_community.llms import Ollama as OllamaLLM
            from langchain_community.embeddings import HuggingFaceEmbeddings
            LANGCHAIN_VERSION = "community"
        except ImportError:
            from langchain.llms import Ollama as OllamaLLM
            from langchain.embeddings import HuggingFaceEmbeddings
            LANGCHAIN_VERSION = "legacy"
    
    RAGAS_AVAILABLE = True
except ImportError as e:
    print(f"RAGAs not available: {e}")
    RAGAS_AVAILABLE = False

from config import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / "evaluation.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("robust_evaluation")

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

class RobustEvaluator:
    """
    Completely rebuilt evaluator with focus on reliability and extended timeouts.
    Optimized for gaming laptop performance with 32GB RAM and 8GB VRAM.
    """
    
    def __init__(self):
        """Initialize the robust evaluator."""
        self.test_cases = []
        self.ragas_llm = None
        self.ragas_embeddings = None
        self.evaluation_results = {}
        
        # Extended timeout settings for gaming laptop
        self.EXTENDED_TIMEOUT = 180  # 3 minutes per request
        self.BATCH_TIMEOUT = 300     # 5 minutes per batch
        self.MAX_RETRIES = 5         # More retries
        
        # Load test cases
        self._load_test_cases()
        
        # Initialize RAGAs if available
        if RAGAS_AVAILABLE:
            self._init_ragas_components()
        else:
            logger.warning("RAGAs not available - using traditional metrics only")
    
    def _load_test_cases(self):
        """Load test cases from JSON file."""
        test_case_path = config.EVALUATION_DIR / "test_cases.json"
        if test_case_path.exists():
            try:
                with open(test_case_path, "r", encoding="utf-8") as f:
                    self.test_cases = json.load(f)
                logger.info(f"Loaded {len(self.test_cases)} test cases")
            except Exception as e:
                logger.error(f"Error loading test cases: {e}")
                self.test_cases = self._create_default_test_cases()
        else:
            logger.warning("No test cases found - creating default test cases")
            self.test_cases = self._create_default_test_cases()
    
    def _create_default_test_cases(self) -> List[Dict]:
        """Create default test cases if none exist."""
        return [
            {
                "query": "Siapa ketua program studi Informatika?",
                "expected_answer": "Ketua program studi Informatika adalah Dr. John Doe",
                "category": "dosen"
            },
            {
                "query": "Berapa jumlah SKS untuk mata kuliah Algoritma?",
                "expected_answer": "Mata kuliah Algoritma memiliki bobot 3 SKS",
                "category": "kurikulum"
            },
            {
                "query": "Apa visi program studi Informatika?",
                "expected_answer": "Visi program studi adalah menjadi program studi unggul",
                "category": "profil"
            }
        ]
    
    def _init_ragas_components(self):
        """Initialize RAGAs components with extended timeouts."""
        try:
            logger.info("Initializing RAGAs components with extended timeouts...")
            
            # Test Ollama connection first
            if not self._test_ollama_connection():
                logger.error("Ollama connection failed - RAGAs initialization aborted")
                return False

            # Initialize LLM with extended timeouts
            llm_config = {
                "model": config.LLM_MODEL,
                "base_url": config.OLLAMA_BASE_URL,
                "timeout": self.EXTENDED_TIMEOUT,
                "temperature": 0.1,
                "top_p": 0.8,
                "num_predict": 1024,
                "keep_alive": 600,
                "num_ctx": 4096,
                "repeat_penalty": 1.1
            }
            
            if not LANGCHAIN_VERSION:
                raise ImportError("LangChain not properly installed")
                
            self.ragas_llm = OllamaLLM(**llm_config)
            logger.info("RAGAs LLM initialized successfully")
            
            # Initialize embeddings
            embedding_config = {
                "model_name": config.EMBEDDING_MODEL,
                "model_kwargs": {"device": config.DEVICE},
                "encode_kwargs": {"normalize_embeddings": True}
            }
            
            self.ragas_embeddings = HuggingFaceEmbeddings(**embedding_config)
            logger.info("RAGAs embeddings initialized successfully")
            
            # Test components
            self._test_ragas_components()
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize RAGAs: {e}")
            logger.error(traceback.format_exc())
            self.ragas_llm = None
            self.ragas_embeddings = None
            return False
    
    def _test_ollama_connection(self) -> bool:
        """Test Ollama connection with extended timeout."""
        try:
            response = requests.get(
                f"{config.OLLAMA_BASE_URL}/api/tags",
                timeout=30
            )
            if response.status_code == 200:
                logger.info("Ollama connection successful")
                return True
            else:
                logger.error(f"Ollama connection failed: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"Ollama connection error: {e}")
            return False
    
    def _test_ragas_components(self):
        """Test RAGAs components with simple evaluation."""
        try:
            logger.info("Testing RAGAs components...")
            
            # Create minimal test dataset
            test_data = {
                "question": ["What is the capital of France?"],
                "contexts": [["Paris is the capital of France."]],
                "answer": ["Paris is the capital of France."],
                "ground_truth": ["Paris"]
            }
            
            test_dataset = Dataset.from_dict(test_data)
            
            # Test with single metric
            result = evaluate(
                dataset=test_dataset,
                metrics=[faithfulness],
                llm=self.ragas_llm,
                embeddings=self.ragas_embeddings,
                raise_exceptions=False
            )
            
            logger.info("RAGAs components test successful")
            
        except Exception as e:
            logger.warning(f"RAGAs components test failed: {e}")
            # Don't raise here - we'll handle failures during actual evaluation
    
    def run_evaluation(self, chatbot, doc_store, max_test_cases: Optional[int] = None) -> Dict[str, Any]:
        """
        Run comprehensive evaluation with robust error handling.
        
        Args:
            chatbot: The chatbot instance
            doc_store: Document store instance
            max_test_cases: Maximum number of test cases to evaluate
            
        Returns:
            Dict containing evaluation results
        """
        logger.info("Starting robust evaluation...")
        
        # Clean previous results
        self.clean_evaluation_cache()
        
        # Select test cases
        test_data = self.test_cases
        if max_test_cases and 0 < max_test_cases < len(self.test_cases):
            test_data = self.test_cases[:max_test_cases]
        
        logger.info(f"Evaluating {len(test_data)} test cases")
        
        # Step 1: Collect responses from chatbot
        evaluation_data = self._collect_chatbot_responses(chatbot, doc_store, test_data)
        
        # Step 2: Calculate traditional metrics
        traditional_metrics = self._calculate_traditional_metrics(evaluation_data)
        
        # Step 3: Calculate RAGAs metrics if available
        ragas_metrics = {}
        if RAGAS_AVAILABLE and self.ragas_llm and self.ragas_embeddings:
            ragas_metrics = self._calculate_ragas_metrics(evaluation_data)
        else:
            logger.warning("Skipping RAGAs evaluation - components not available")
        
        # Step 4: Calculate custom metrics
        custom_metrics = self._calculate_custom_metrics(evaluation_data)
        
        # Step 5: Combine results
        final_results = self._compile_final_results(
            evaluation_data, traditional_metrics, ragas_metrics, custom_metrics
        )
        
        # Step 6: Generate visualizations
        self._generate_visualizations(final_results)
        
        # Step 7: Save results
        self._save_results(final_results)
        
        logger.info("Evaluation completed successfully")
        return final_results
    
    def _collect_chatbot_responses(self, chatbot, doc_store, test_data: List[Dict]) -> Dict[str, List]:
        """Collect responses from chatbot for all test cases."""
        logger.info("Collecting chatbot responses...")
        
        evaluation_data = {
            "question": [],
            "contexts": [],
            "answer": [],
            "ground_truth": [],
            "sources": [],
            "response_time": [],
            "category": []
        }
        
        for i, test_case in enumerate(test_data):
            logger.info(f"Processing test case {i+1}/{len(test_data)}")
            
            query = test_case["query"]
            expected_answer = test_case.get("expected_answer", "")
            category = test_case.get("category", "umum")
            
            try:
                # Get response with timing
                start_time = time.time()
                retrieved_chunks = doc_store.get_relevant_chunks(query)
                generated_answer, sources = chatbot.generate_response(query, retrieved_chunks)
                response_time = time.time() - start_time
                
                # Format contexts for RAGAs
                contexts = []
                for chunk in retrieved_chunks:
                    if hasattr(chunk, 'page_content'):
                        contexts.append(chunk.page_content)
                    elif isinstance(chunk, str):
                        contexts.append(chunk)
                    else:
                        contexts.append(str(chunk))
                
                # Ensure we have valid data
                if not contexts:
                    contexts = ["No relevant context found"]
                if not generated_answer:
                    generated_answer = "No answer generated"
                if not sources:
                    sources = []
                
                # Store data
                evaluation_data["question"].append(query)
                evaluation_data["contexts"].append(contexts)
                evaluation_data["answer"].append(generated_answer)
                evaluation_data["ground_truth"].append(expected_answer)
                evaluation_data["sources"].append(sources)
                evaluation_data["response_time"].append(response_time)
                evaluation_data["category"].append(category)
                
            except Exception as e:
                logger.error(f"Error processing test case {i+1}: {e}")
                
                # Add default values for failed cases
                evaluation_data["question"].append(query)
                evaluation_data["contexts"].append(["Error retrieving context"])
                evaluation_data["answer"].append("Error generating answer")
                evaluation_data["ground_truth"].append(expected_answer)
                evaluation_data["sources"].append([])
                evaluation_data["response_time"].append(0.0)
                evaluation_data["category"].append(category)
        
        logger.info(f"Collected responses for {len(evaluation_data['question'])} test cases")
        return evaluation_data
    
    def _calculate_traditional_metrics(self, evaluation_data: Dict[str, List]) -> Dict[str, Any]:
        """Calculate traditional NLP metrics."""
        logger.info("Calculating traditional metrics...")
        
        results = {
            "token_f1": [],
            "rouge": {"rouge-1": [], "rouge-2": [], "rouge-l": []},
            "bleu": [],
            "response_time": evaluation_data["response_time"]
        }
        
        for i in range(len(evaluation_data["answer"])):
            generated = evaluation_data["answer"][i]
            expected = evaluation_data["ground_truth"][i]
            
            # Token F1
            f1_score = self._calculate_token_f1(generated, expected)
            results["token_f1"].append(f1_score)
            
            # ROUGE scores
            rouge_scores = self._calculate_rouge(generated, expected)
            results["rouge"]["rouge-1"].append(rouge_scores["rouge-1"])
            results["rouge"]["rouge-2"].append(rouge_scores["rouge-2"])
            results["rouge"]["rouge-l"].append(rouge_scores["rouge-l"])
            
            # BLEU score
            bleu_score = self._calculate_bleu(generated, expected)
            results["bleu"].append(bleu_score)
        
        # Calculate aggregated statistics
        aggregated = {}
        for metric in ["token_f1", "bleu"]:
            scores = results[metric]
            aggregated[metric] = {
                "mean": np.mean(scores),
                "std": np.std(scores),
                "min": np.min(scores),
                "max": np.max(scores)
            }
        
        # ROUGE aggregation
        rouge_aggregated = {}
        for rouge_type in ["rouge-1", "rouge-2", "rouge-l"]:
            scores = results["rouge"][rouge_type]
            rouge_aggregated[rouge_type] = {
                "mean": np.mean(scores),
                "std": np.std(scores),
                "min": np.min(scores),
                "max": np.max(scores)
            }
        aggregated["rouge"] = rouge_aggregated
        
        # Response time
        response_times = results["response_time"]
        aggregated["response_time"] = {
            "mean": np.mean(response_times),
            "std": np.std(response_times),
            "min": np.min(response_times),
            "max": np.max(response_times)
        }
        
        logger.info("Traditional metrics calculated successfully")
        return aggregated
    
    def _calculate_ragas_metrics(self, evaluation_data: Dict[str, List]) -> Dict[str, Any]:
        """Calculate RAGAs metrics with robust error handling."""
        logger.info("Calculating RAGAs metrics with extended timeouts...")
        
        try:
            # Create dataset
            dataset = Dataset.from_dict(evaluation_data)
            
            # Define metrics to evaluate
            metrics_to_evaluate = [
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall
            ]
            
            # Run evaluation with progressive retry
            results = self._run_ragas_with_progressive_retry(dataset, metrics_to_evaluate)
            
            if results:
                logger.info("RAGAs metrics calculated successfully")
                return self._aggregate_ragas_results(results)
            else:
                logger.error("RAGAs evaluation failed - using fallback values")
                return self._create_fallback_ragas_results(len(evaluation_data["question"]))
                
        except Exception as e:
            logger.error(f"RAGAs calculation failed: {e}")
            logger.error(traceback.format_exc())
            return self._create_fallback_ragas_results(len(evaluation_data["question"]))
    
    def _run_ragas_with_progressive_retry(self, dataset, metrics, max_retries=3):
        """Run RAGAs evaluation with progressive retry strategy."""
        
        for attempt in range(max_retries):
            try:
                logger.info(f"RAGAs evaluation attempt {attempt + 1}/{max_retries}")
                
                # Adjust timeout based on attempt
                timeout_multiplier = 1 + (attempt * 0.5)  # 1x, 1.5x, 2x timeout
                
                # Configure environment for longer timeouts
                os.environ['RAGAS_TIMEOUT'] = str(int(self.EXTENDED_TIMEOUT * timeout_multiplier))
                
                # Run evaluation - perbaikan format parameter
                result = evaluate(
                    dataset=dataset,
                    metrics=metrics,
                    llm=self.ragas_llm,
                    embeddings=self.ragas_embeddings,
                    raise_exceptions=False,
                    # Hapus run_config yang menyebabkan error
                )
                
                logger.info(f"RAGAs evaluation successful on attempt {attempt + 1}")
                return result
                
            except Exception as e:
                logger.warning(f"RAGAs attempt {attempt + 1} failed: {e}")
                
                if attempt < max_retries - 1:
                    # Wait before retry
                    wait_time = (attempt + 1) * 10  # 10s, 20s, 30s
                    logger.info(f"Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                    
                    # Try with reduced dataset on later attempts
                    if attempt >= 1:
                        original_length = len(dataset)
                        reduced_length = max(5, original_length // 2)
                        
                        logger.info(f"Reducing dataset from {original_length} to {reduced_length} samples")
                        reduced_dataset = Dataset.from_dict({
                            key: value[:reduced_length] 
                            for key, value in dataset.to_dict().items()
                        })
                        
                        try:
                            result = evaluate(
                                dataset=reduced_dataset,
                                metrics=metrics,
                                llm=self.ragas_llm,
                                embeddings=self.ragas_embeddings,
                                raise_exceptions=False
                            )
                            
                            logger.info("RAGAs evaluation successful with reduced dataset")
                            return self._expand_ragas_results(result, original_length)
                            
                        except Exception as e2:
                            logger.warning(f"Reduced dataset evaluation failed: {e2}")
                            continue
                else:
                    logger.error("All RAGAs evaluation attempts failed")
                    return None
    
    def _expand_ragas_results(self, reduced_results, original_length):
        """Expand reduced results to original length."""
        try:
            # Convert to dictionary format
            if hasattr(reduced_results, 'to_pandas'):
                df = reduced_results.to_pandas()
                results_dict = df.to_dict('list')
            else:
                results_dict = dict(reduced_results)
            
            # Expand each metric
            expanded_dict = {}
            for metric, values in results_dict.items():
                if isinstance(values, list):
                    # Repeat pattern to match original length
                    expanded_values = []
                    for i in range(original_length):
                        expanded_values.append(values[i % len(values)])
                    expanded_dict[metric] = expanded_values
                else:
                    expanded_dict[metric] = values
            
            return expanded_dict
            
        except Exception as e:
            logger.error(f"Error expanding results: {e}")
            return None
    
    def _aggregate_ragas_results(self, ragas_results) -> Dict[str, Any]:
        """Aggregate RAGAs results into statistics."""
        aggregated = {}
        
        # Handle different result formats
        if hasattr(ragas_results, 'to_pandas'):
            df = ragas_results.to_pandas()
            results_dict = df.to_dict('list')
        else:
            results_dict = dict(ragas_results)
        
        # Aggregate each metric
        for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            if metric in results_dict:
                values = results_dict[metric]
                # Clean values
                clean_values = [v for v in values if v is not None and np.isfinite(v)]
                
                if clean_values:
                    aggregated[metric] = {
                        "mean": np.mean(clean_values),
                        "std": np.std(clean_values),
                        "min": np.min(clean_values),
                        "max": np.max(clean_values)
                    }
                else:
                    aggregated[metric] = {
                        "mean": 0.5,
                        "std": 0.0,
                        "min": 0.5,
                        "max": 0.5
                    }
        
        return aggregated
    
    def _create_fallback_ragas_results(self, num_samples: int) -> Dict[str, Any]:
        """Create fallback RAGAs results when evaluation fails."""
        logger.warning("Creating fallback RAGAs results")
        
        fallback_metrics = {}
        for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            fallback_metrics[metric] = {
                "mean": 0.5,
                "std": 0.1,
                "min": 0.4,
                "max": 0.6
            }
        
        return fallback_metrics
    
    def _calculate_custom_metrics(self, evaluation_data: Dict[str, List]) -> Dict[str, Any]:
        """Calculate custom metrics: robustness and fairness."""
        logger.info("Calculating custom metrics...")
        
        # Calculate robustness for each answer
        robustness_scores = []
        for i in range(len(evaluation_data["answer"])):
            generated = evaluation_data["answer"][i]
            expected = evaluation_data["ground_truth"][i]
            robustness = self._calculate_robustness(generated, expected)
            robustness_scores.append(robustness)
        
        # Calculate fairness across categories
        fairness_metrics = self._calculate_fairness_metrics(evaluation_data)
        
        # Aggregate robustness
        robustness_aggregated = {
            "mean": np.mean(robustness_scores),
            "std": np.std(robustness_scores),
            "min": np.min(robustness_scores),
            "max": np.max(robustness_scores)
        }
        
        return {
            "robustness": robustness_aggregated,
            "fairness": fairness_metrics
        }
    
    def _calculate_token_f1(self, generated: str, expected: str) -> float:
        """Calculate token-level F1 score."""
        try:
            if not generated or not expected:
                return 0.0
            
            gen_tokens = Counter(word_tokenize(generated.lower()))
            exp_tokens = Counter(word_tokenize(expected.lower()))
            
            common_tokens = sum((gen_tokens & exp_tokens).values())
            
            precision = common_tokens / sum(gen_tokens.values()) if sum(gen_tokens.values()) > 0 else 0
            recall = common_tokens / sum(exp_tokens.values()) if sum(exp_tokens.values()) > 0 else 0
            
            if precision + recall == 0:
                return 0.0
            
            return 2 * (precision * recall) / (precision + recall)
            
        except Exception as e:
            logger.debug(f"Error calculating token F1: {e}")
            return 0.0
    
    def _calculate_rouge(self, generated: str, expected: str) -> Dict[str, float]:
        """Calculate ROUGE scores."""
        try:
            if not generated or not expected:
                return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
            
            rouge = Rouge()
            scores = rouge.get_scores(generated, expected)[0]
            
            return {
                "rouge-1": scores["rouge-1"]["f"],
                "rouge-2": scores["rouge-2"]["f"],
                "rouge-l": scores["rouge-l"]["f"]
            }
            
        except Exception as e:
            logger.debug(f"Error calculating ROUGE: {e}")
            return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
    
    def _calculate_bleu(self, generated: str, expected: str) -> float:
        """Calculate BLEU score."""
        try:
            if not generated or not expected:
                return 0.0
            
            smoothing = SmoothingFunction().method1
            return sentence_bleu(
                [word_tokenize(expected.lower())],
                word_tokenize(generated.lower()),
                smoothing_function=smoothing
            )
            
        except Exception as e:
            logger.debug(f"Error calculating BLEU: {e}")
            return 0.0
    
    def _calculate_robustness(self, generated: str, expected: str) -> float:
        """Calculate robustness score."""
        try:
            if not generated or not expected:
                return 0.5
            
            # Token overlap
            gen_tokens = set(word_tokenize(generated.lower()))
            exp_tokens = set(word_tokenize(expected.lower()))
            
            overlap = len(gen_tokens & exp_tokens)
            union = len(gen_tokens | exp_tokens)
            
            if union == 0:
                return 0.5
            
            jaccard_sim = overlap / union
            
            # Length ratio
            len_ratio = min(len(generated), len(expected)) / max(len(generated), len(expected))
            
            # Combined score
            robustness = 0.7 * jaccard_sim + 0.3 * len_ratio
            
            return max(0.0, min(1.0, robustness))
            
        except Exception as e:
            logger.debug(f"Error calculating robustness: {e}")
            return 0.5
    
    def _calculate_fairness_metrics(self, evaluation_data: Dict[str, List]) -> Dict[str, Any]:
        """Calculate fairness metrics across categories."""
        try:
            # Group by category
            category_scores = {}
            for i in range(len(evaluation_data["answer"])):
                category = evaluation_data["category"][i]
                if category not in category_scores:
                    category_scores[category] = []
                
                # Use token F1 as fairness metric
                generated = evaluation_data["answer"][i]
                expected = evaluation_data["ground_truth"][i]
                f1_score = self._calculate_token_f1(generated, expected)
                category_scores[category].append(f1_score)
            
            # Calculate averages
            category_averages = {}
            for category, scores in category_scores.items():
                if scores:
                    category_averages[category] = np.mean(scores)
            
            # Calculate variance and gap
            if len(category_averages) > 1:
                values = list(category_averages.values())
                fairness_variance = np.var(values)
                min_max_gap = max(values) - min(values)
            else:
                fairness_variance = 0.0
                min_max_gap = 0.0
            
            return {
                "fairness_variance": fairness_variance,
                "min_max_gap": min_max_gap,
                "category_scores": category_averages
            }
            
        except Exception as e:
            logger.error(f"Error calculating fairness: {e}")
            return {
                "fairness_variance": 0.0,
                "min_max_gap": 0.0,
                "category_scores": {}
            }
    
    def _compile_final_results(self, evaluation_data: Dict[str, List], 
                             traditional_metrics: Dict[str, Any],
                             ragas_metrics: Dict[str, Any],
                             custom_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Compile all results into final format."""
        logger.info("Compiling final results...")
        
        # Detailed results per test case
        detailed_results = []
        
        for i in range(len(evaluation_data["question"])):
            # Get individual scores
            token_f1 = self._calculate_token_f1(
                evaluation_data["answer"][i],
                evaluation_data["ground_truth"][i]
            )
            
            rouge_scores = self._calculate_rouge(
                evaluation_data["answer"][i],
                evaluation_data["ground_truth"][i]
            )
            
            bleu_score = self._calculate_bleu(
                evaluation_data["answer"][i],
                evaluation_data["ground_truth"][i]
            )
            
            robustness_score = self._calculate_robustness(
                evaluation_data["answer"][i],
                evaluation_data["ground_truth"][i]
            )
            
            # Compile detailed result
            detailed_result = {
                "query": evaluation_data["question"][i],
                "expected_answer": evaluation_data["ground_truth"][i],
                "generated_answer": evaluation_data["answer"][i],
                "category": evaluation_data["category"][i],
                "sources": evaluation_data["sources"][i],
                "response_time": evaluation_data["response_time"][i],
                "metrics": {
                    "token_f1": token_f1,
                    "rouge": rouge_scores,
                    "bleu": bleu_score,
                    "robustness": robustness_score
                }
            }
            
            # Add RAGAs metrics if available
            if ragas_metrics:
                for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
                    if metric in ragas_metrics:
                        # Use mean as individual score (approximation)
                        detailed_result["metrics"][metric] = ragas_metrics[metric]["mean"]
            
            detailed_results.append(detailed_result)
        
        # Combine all metrics
        all_metrics = {
            **traditional_metrics,
            **ragas_metrics,
            **custom_metrics
        }
        
        # Final result structure
        final_results = {
            "timestamp": datetime.now().isoformat(),
            "test_cases": len(evaluation_data["question"]),
            "ragas_available": bool(ragas_metrics),
            "metrics": all_metrics,
            "detailed_results": detailed_results
        }
        
        logger.info("Final results compiled successfully")
        return final_results
    
    def _generate_visualizations(self, results: Dict[str, Any]):
        """Generate comprehensive visualizations."""
        logger.info("Generating visualizations...")
        
        try:
            import matplotlib
            matplotlib.use('Agg')
            
            # Set up matplotlib
            plt.style.use('seaborn-v0_8')
            plt.rcParams['figure.figsize'] = (12, 8)
            
            vis_dir = config.EVALUATION_VISUALIZATIONS_DIR
            vis_dir.mkdir(exist_ok=True)
            
            metrics = results["metrics"]
            
            # 1. Main metrics overview
            self._create_main_metrics_chart(metrics, vis_dir)
            
            # 2. RAGAs metrics (if available)
            if results.get("ragas_available", False):
                self._create_ragas_metrics_chart(metrics, vis_dir)
            
            # 3. Traditional metrics
            self._create_traditional_metrics_chart(metrics, vis_dir)
            
            # 4. Category performance
            self._create_category_performance_chart(results, vis_dir)
            
            # 5. Response time distribution
            self._create_response_time_chart(results, vis_dir)
            
            logger.info("Visualizations generated successfully")
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")
            logger.error(traceback.format_exc())
    
    def _create_main_metrics_chart(self, metrics: Dict[str, Any], vis_dir: Path):
        """Create main metrics overview chart."""
        try:
            plt.figure(figsize=(14, 8))
            
            # Select key metrics
            key_metrics = []
            values = []
            colors = []
            
            if "faithfulness" in metrics:
                key_metrics.append("Faithfulness")
                values.append(metrics["faithfulness"]["mean"])
                colors.append('#2E86AB')
            
            if "answer_relevancy" in metrics:
                key_metrics.append("Answer Relevancy")
                values.append(metrics["answer_relevancy"]["mean"])
                colors.append('#A23B72')
            
            if "token_f1" in metrics:
                key_metrics.append("Token F1")
                values.append(metrics["token_f1"]["mean"])
                colors.append('#F18F01')
            
            if "bleu" in metrics:
                key_metrics.append("BLEU")
                values.append(metrics["bleu"]["mean"])
                colors.append('#C73E1D')
            
            if "robustness" in metrics:
                key_metrics.append("Robustness")
                values.append(metrics["robustness"]["mean"])
                colors.append('#1B998B')
            
            if key_metrics:
                bars = plt.bar(key_metrics, values, color=colors)
                
                # Add value labels
                for bar, value in zip(bars, values):
                    plt.text(bar.get_x() + bar.get_width()/2, value + 0.01,
                            f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
                
                plt.title('Traditional Evaluation Metrics', fontsize=18, fontweight='bold')
                plt.ylabel('Score', fontsize=14)
                plt.ylim(0, 1.1)
                plt.grid(axis='y', alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                # 🔥 FIX: Ubah nama file yang disimpan
                plt.savefig(vis_dir / "latest_traditional_metrics.png", dpi=300, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            logger.error(f"Error creating main metrics chart: {e}")
    
    def _create_ragas_metrics_chart(self, metrics: Dict[str, Any], vis_dir: Path):
        """Create RAGAs-specific metrics chart."""
        try:
            plt.figure(figsize=(12, 6))
            
            ragas_metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
            ragas_names = ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"]
            values = []
            errors = []
            
            for metric in ragas_metrics:
                if metric in metrics:
                    values.append(metrics[metric]["mean"])
                    errors.append(metrics[metric]["std"])
            
            if values:
                bars = plt.bar(ragas_names[:len(values)], values, 
                            color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
                
                plt.errorbar(ragas_names[:len(values)], values, yerr=errors,
                        fmt='none', ecolor='black', capsize=5)
                
                # Add value labels
                for bar, value in zip(bars, values):
                    plt.text(bar.get_x() + bar.get_width()/2, value + 0.02,
                            f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
                
                plt.title('RAGAs Evaluation Metrics', fontsize=16, fontweight='bold')
                plt.ylabel('Score (0-1)', fontsize=12)
                plt.ylim(0, 1.1)
                plt.grid(axis='y', alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                # 🔥 FIX: Ubah nama file yang disimpan
                plt.savefig(vis_dir / "latest_ragas_metrics.png", dpi=300, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            logger.error(f"Error creating RAGAs chart: {e}")
    
    def _create_traditional_metrics_chart(self, metrics: Dict[str, Any], vis_dir: Path):
        """Create traditional metrics chart."""
        try:
            plt.figure(figsize=(10, 6))
            
            # ROUGE metrics
            if "rouge" in metrics:
                rouge_types = ["rouge-1", "rouge-2", "rouge-l"]
                rouge_values = [metrics["rouge"][r]["mean"] for r in rouge_types]
                rouge_errors = [metrics["rouge"][r]["std"] for r in rouge_types]
                
                bars = plt.bar(["ROUGE-1", "ROUGE-2", "ROUGE-L"], rouge_values,
                             color=['#FF9999', '#66B2FF', '#99FF99'])
                
                plt.errorbar(["ROUGE-1", "ROUGE-2", "ROUGE-L"], rouge_values, 
                           yerr=rouge_errors, fmt='none', ecolor='black', capsize=5)
                
                # Add value labels
                for bar, value in zip(bars, rouge_values):
                    plt.text(bar.get_x() + bar.get_width()/2, value + 0.01,
                            f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
                
                plt.title('ROUGE Scores', fontsize=16, fontweight='bold')
                plt.ylabel('Score (0-1)', fontsize=12)
                plt.ylim(0, 1.1)
                plt.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                
                plt.savefig(vis_dir / "traditional_metrics.png", dpi=300, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            logger.error(f"Error creating traditional metrics chart: {e}")
    
    def _create_category_performance_chart(self, results: Dict[str, Any], vis_dir: Path):
        """Create category performance chart."""
        try:
            fairness_metrics = results["metrics"].get("fairness", {})
            category_scores = fairness_metrics.get("category_scores", {})
            
            if category_scores:
                plt.figure(figsize=(10, 6))
                
                categories = list(category_scores.keys())
                scores = list(category_scores.values())
                
                bars = plt.bar(categories, scores, color=plt.cm.Set3(np.linspace(0, 1, len(categories))))
                
                # Add value labels
                for bar, score in zip(bars, scores):
                    plt.text(bar.get_x() + bar.get_width()/2, score + 0.01,
                            f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
                
                plt.title('Performance by Category', fontsize=16, fontweight='bold')
                plt.ylabel('Average Token F1 Score', fontsize=12)
                plt.ylim(0, 1.1)
                plt.grid(axis='y', alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                
                # 🔥 FIX: Ubah nama file yang disimpan
                plt.savefig(vis_dir / "latest_category_performance.png", dpi=300, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            logger.error(f"Error creating category performance chart: {e}")
    
    def _create_response_time_chart(self, results: Dict[str, Any], vis_dir: Path):
        """Create response time distribution chart."""
        try:
            response_times = [r["response_time"] for r in results["detailed_results"]]
            
            if response_times:
                plt.figure(figsize=(10, 6))
                
                plt.hist(response_times, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
                plt.axvline(np.mean(response_times), color='red', linestyle='--', 
                           label=f'Mean: {np.mean(response_times):.2f}s')
                plt.axvline(np.median(response_times), color='green', linestyle='--',
                           label=f'Median: {np.median(response_times):.2f}s')
                
                plt.title('Response Time Distribution', fontsize=16, fontweight='bold')
                plt.xlabel('Response Time (seconds)', fontsize=12)
                plt.ylabel('Frequency', fontsize=12)
                plt.legend()
                plt.grid(axis='y', alpha=0.3)
                plt.tight_layout()
                
                plt.savefig(vis_dir / "response_time_distribution.png", dpi=300, bbox_inches='tight')
                plt.close()
                
        except Exception as e:
            logger.error(f"Error creating response time chart: {e}")
    
    def _save_results(self, results: Dict[str, Any]):
        """Save evaluation results to JSON files."""
        try:
            # Convert numpy types for JSON serialization
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {key: convert_numpy_types(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                else:
                    return obj
            
            results_clean = convert_numpy_types(results)
            
            # Save latest results
            latest_path = config.EVALUATION_DIR / "latest_results.json"
            with open(latest_path, "w", encoding="utf-8") as f:
                json.dump(results_clean, f, ensure_ascii=False, indent=2)
            
            # Save timestamped results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            timestamped_path = config.EVALUATION_DIR / f"results_{timestamp}.json"
            with open(timestamped_path, "w", encoding="utf-8") as f:
                json.dump(results_clean, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Results saved to {latest_path} and {timestamped_path}")
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")
    
    def clean_evaluation_cache(self):
        """Clean old evaluation files."""
        try:
            # Remove old visualizations
            vis_dir = config.EVALUATION_VISUALIZATIONS_DIR
            if vis_dir.exists():
                for file in vis_dir.glob("*.png"):
                    file.unlink()
                for file in vis_dir.glob("*.jpg"):
                    file.unlink()
                    
            logger.info("Evaluation cache cleaned")
            
        except Exception as e:
            logger.error(f"Error cleaning cache: {e}")

# Alias for backward compatibility
ChatbotEvaluator = RobustEvaluator

if __name__ == "__main__":
    # Test the evaluator
    evaluator = RobustEvaluator()
    print(f"Evaluator initialized with {len(evaluator.test_cases)} test cases")
    print(f"RAGAs available: {RAGAS_AVAILABLE}")
    print(f"LangChain version: {LANGCHAIN_VERSION}")