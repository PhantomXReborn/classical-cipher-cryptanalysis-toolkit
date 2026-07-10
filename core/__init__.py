# core/utils.py

import re
from typing import List

def sanitize_text(text: str) -> str:
    """
    Convert text to uppercase and remove all non-alphabetic characters.
    
    Args:
        text: Input string (can contain spaces, punctuation, numbers)
    
    Returns:
        Clean string containing only uppercase A-Z characters
    
    Examples:
        >>> sanitize_text("Hello, World! 123")
        'HELLOWORLD'
        >>> sanitize_text("It's a beautiful day!")
        'ITSABEAUTIFULDAY'
    """
    # Step 1: Convert to uppercase
    text = text.upper()
    
    # Step 2: Keep only alphabetic characters (A-Z)
    # Method 1: Using regex (most readable)
    sanitized = re.sub(r'[^A-Z]', '', text)
    
    # Method 2: Using list comprehension (alternative)
    # sanitized = ''.join(char for char in text if char.isalpha())
    
    return sanitized


def generate_ngrams(text: str, n: int) -> List[str]:
    """
    Generate character n-grams from sanitized text.
    
    Args:
        text: Input string (will be sanitized internally)
        n: Length of each n-gram (e.g., 3 for trigrams)
    
    Returns:
        List of n-gram strings
    
    Examples:
        >>> generate_ngrams("HELLO", 3)
        ['HEL', 'ELL', 'LLO']
        >>> generate_ngrams("HELLO WORLD", 2)
        ['HE', 'EL', 'LL', 'LO', 'OW', 'WO', 'OR', 'RL', 'LD']
    """
    # First, sanitize the text
    clean_text = sanitize_text(text)
    
    # Edge cases
    if len(clean_text) < n:
        return []
    
    # Generate n-grams using list comprehension
    ngrams = [clean_text[i:i+n] for i in range(len(clean_text) - n + 1)]
    
    return ngrams


def generate_ngrams_with_padding(text: str, n: int) -> List[str]:
    """
    Alternative: Generate n-grams with padding for shorter texts.
    Useful for models that need fixed-length outputs.
    
    Args:
        text: Input string
        n: Length of each n-gram
    
    Returns:
        List of n-gram strings (padded with spaces if needed)
    """
    clean_text = sanitize_text(text)
    
    # Pad with spaces to ensure at least one n-gram
    padded = clean_text.ljust(n)
    
    return generate_ngrams(padded, n)