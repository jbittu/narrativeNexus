import spacy
import re

# Load spaCy English model (disable parser & NER for speed)
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

url_pattern = re.compile(r"http\S+|www\S+|https\S+")
non_alpha_pattern = re.compile(r"[^a-z\s]")

stop_words = spacy.lang.en.stop_words.STOP_WORDS

def clean_text_spacy(doc, fast_mode=True):
    """
    Clean and lemmatize a single spaCy Doc object.
    If fast_mode=True → skip lemmatization for speed, just use lowercased text.
    """
    if fast_mode:
        tokens = [token.text.lower() for token in doc if token.text.lower() not in stop_words]
    else:
        tokens = [token.lemma_ for token in doc if token.text.lower() not in stop_words]
    return " ".join(tokens)

def preprocess_in_batches(df, text_columns, batch_size=5000, fast_mode=True):
    """
    Preprocess text columns in batches using spaCy's nlp.pipe.
    - fast_mode=True → faster but no lemmatization
    - fast_mode=False → slower but uses lemmatization
    """
    texts = []
    for i in range(0, len(df), batch_size):
        chunk = df.iloc[i:i+batch_size]
        combined = chunk[text_columns].astype(str).agg(' '.join, axis=1)

        # Remove URLs and non-alphabetic chars first
        cleaned = combined.str.lower().str.replace(url_pattern, '', regex=True)
        cleaned = cleaned.str.replace(non_alpha_pattern, '', regex=True)

        # Process in batch with nlp.pipe (safe on Windows: n_process=1)
        for doc in nlp.pipe(cleaned, batch_size=64, n_process=1):
            texts.append(clean_text_spacy(doc, fast_mode=fast_mode))
    return texts
