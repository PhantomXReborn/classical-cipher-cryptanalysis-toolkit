# core/language_model.py

import math
import json
from typing import Dict, List, Optional
from collections import Counter
from pathlib import Path

# Import our utils
from core.utils import sanitize_text, generate_ngrams


def build_ngram_model(corpus_path: str, n: int = 3, smooth: bool = True) -> Dict[str, float]:
    """
    Build a character n-gram language model from a corpus.
    
    Args:
        corpus_path: Path to text file or directory of text files
        n: Size of n-grams (3=trigrams, 4=tetragrams recommended)
        smooth: If True, add Laplace smoothing for unseen n-grams
    
    Returns:
        Dictionary mapping n-gram -> log probability
    
    Examples:
        >>> model = build_ngram_model('brown_corpus.txt', n=3)
        >>> model['THE']  # log probability of 'THE'
        -4.23
    """
    # Step 1: Load the corpus
    corpus_text = load_corpus(corpus_path)
    print(f"Loaded {len(corpus_text)} characters of text")
    
    # Step 2: Sanitize the entire corpus
    clean_corpus = sanitize_text(corpus_text)
    print(f"After sanitization: {len(clean_corpus)} characters")
    
    # Step 3: Generate all n-grams
    ngrams = generate_ngrams(clean_corpus, n)
    print(f"Generated {len(ngrams)} {n}-grams")
    
    # Step 4: Count frequencies
    ngram_counts = Counter(ngrams)
    total_ngrams = sum(ngram_counts.values())
    
    # Step 5: Calculate log probabilities
    model = {}
    vocabulary_size = 26 ** n  # All possible n-grams (A-Z^n)
    
    if smooth:
        # Laplace (add-1) smoothing: P(w) = (count + 1) / (total + V)
        for ngram, count in ngram_counts.items():
            model[ngram] = math.log((count + 1) / (total_ngrams + vocabulary_size))
        
        # Add unseen n-grams with zero probability? We'll handle missing as -inf later
        # Or we can add smoothed probability for all possible n-grams
        # (But that would be 26^n entries - too large for n>3)
    else:
        # No smoothing: P(w) = count / total
        for ngram, count in ngram_counts.items():
            model[ngram] = math.log(count / total_ngrams)
    
    print(f"Model built with {len(model)} unique {n}-grams")
    return model


def load_corpus(corpus_path: str) -> str:
    """
    Load text from file(s) into a single string.
    
    Args:
        corpus_path: Path to a text file or directory
    
    Returns:
        Combined text from all files
    """
    path = Path(corpus_path)
    
    if path.is_file():
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    
    elif path.is_dir():
        all_text = []
        for file_path in path.glob('*.txt'):
            with open(file_path, 'r', encoding='utf-8') as f:
                all_text.append(f.read())
        return ' '.join(all_text)
    
    else:
        raise FileNotFoundError(f"Path not found: {corpus_path}")


def calculate_fitness(text: str, model: Dict[str, float], n: int = None) -> float:
    """
    Calculate the fitness score of a text using the language model.
    
    Args:
        text: Text to evaluate
        model: N-gram model from build_ngram_model()
        n: Size of n-grams (auto-detected from model keys if None)
    
    Returns:
        Total log probability score (higher = more English-like)
    
    Examples:
        >>> model = build_ngram_model('corpus.txt', n=3)
        >>> calculate_fitness("HELLOWORLD", model)
        -45.6
        >>> calculate_fitness("QWERTYUIOP", model)  # Gibberish
        -89.3  # Lower score
    """
    # Step 1: Detect n if not provided
    if n is None:
        if not model:
            raise ValueError("Model is empty. Cannot detect n-gram size.")
        n = len(next(iter(model.keys())))  # Get length of first key
    
    # Step 2: Sanitize input
    clean_text = sanitize_text(text)
    
    # Step 3: Edge case - empty text
    if len(clean_text) < n:
        return float('-inf')  # Not enough text to evaluate
    
    # Step 4: Generate n-grams from the text
    ngrams = generate_ngrams(clean_text, n)
    
    # Step 5: Sum log probabilities
    total_score = 0.0
    unseen_count = 0
    
    for ngram in ngrams:
        if ngram in model:
            total_score += model[ngram]
        else:
            # Unseen n-gram: assign very low probability
            # This penalizes text with unfamiliar sequences
            unseen_count += 1
            total_score += -20.0  # Arbitrary large penalty
    
    # Optional: Add penalty for unseen n-grams (already included above)
    # total_score -= unseen_count * 20.0
    
    return total_score


def calculate_perplexity(text: str, model: Dict[str, float], n: int = None) -> float:
    """
    Alternative metric: Perplexity = exp(-average log probability)
    Lower perplexity = better fit.
    
    Args:
        text: Text to evaluate
        model: N-gram model
        n: N-gram size (auto-detected)
    
    Returns:
        Perplexity score (lower is better)
    """
    if n is None:
        n = len(next(iter(model.keys())))
    
    clean_text = sanitize_text(text)
    ngrams = generate_ngrams(clean_text, n)
    
    if not ngrams:
        return float('inf')
    
    total_log_prob = calculate_fitness(text, model, n)
    average_log_prob = total_log_prob / len(ngrams)
    
    return math.exp(-average_log_prob)


# Optional: Save/load model to disk
def save_model(model: Dict[str, float], filepath: str):
    """Save model as JSON file"""
    with open(filepath, 'w') as f:
        json.dump(model, f, indent=2)


def load_model(filepath: str) -> Dict[str, float]:
    """Load model from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)