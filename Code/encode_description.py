import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from pathlib import Path

df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025_with_euk.csv')

descriptions = df["Description"].fillna("").astype(str).values
protein_ids = df["pid_tx"].astype(str).values


vectorizer = TfidfVectorizer(max_features=512, stop_words="english")
desc_vectors = vectorizer.fit_transform(descriptions).toarray()


desc_embeddings = {
    pid: vec.astype(np.float32)
    for pid, vec in zip(protein_ids, desc_vectors)
}

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/desc_embeddings_tfidf_with_euk.pkl", "wb") as f:
    pickle.dump(desc_embeddings, f)

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/tfidf_vectorizer_with_euk.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print(f"Saved TF-IDF embeddings for {len(desc_embeddings)} proteins.")

