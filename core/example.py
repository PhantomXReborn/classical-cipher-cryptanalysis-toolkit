# example.py

from core.utils import sanitize_text, generate_ngrams
from core.language_model import build_ngram_model, calculate_fitness

# Step 1: Build a language model (do this once)
print("Building language model...")
model = build_ngram_model('sample_corpus.txt', n=3)

# Step 2: Test some texts
test_texts = [
    "The quick brown fox jumps over the lazy dog",  # English
    "Xyz pdq zzz mmm qwertyuiop",                   # Gibberish
    "Hello how are you today",                      # English
]

print("\nTesting texts:")
for text in test_texts:
    score = calculate_fitness(text, model)
    print(f"Text: {text[:30]}...")
    print(f"Score: {score:.2f}")
    print("-" * 40)

# Step 3: Use in cryptanalysis
# Example: Score a decrypted Caesar cipher candidate
ciphertext = "WKH TXLFN EURZQ IRA MXPSV RYHU WKH ODCB GRJ"
decrypted = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG"
score = calculate_fitness(decrypted, model)
print(f"Decrypted text score: {score:.2f}")