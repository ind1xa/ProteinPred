import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer

big_seq_dict = dict()
seq_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/Borr_Emb")
for fasta_file in seq_dir.glob("*.pkl"):
    with open(fasta_file, "rb") as f:
        small_seq_dict = pickle.load(f)
        big_seq_dict[fasta_file.name[:-4]] = small_seq_dict

with open("/lustre/group/NR-2025-03-003/Project/kmer_freqs.pkl", "rb") as f:
    kmer_dict = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/mlb_cogs.pkl", "rb") as f:
    mlb_cogs = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/mlb_art_cogs.pkl", "rb") as f:
    mlb_art_cogs = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/mlb_comb_cogs.pkl", "rb") as f:
    mlb_comb_cogs = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/desc_embeddings_tfidf.pkl", "rb") as f:
    desc_embeddings = pickle.load(f)

AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")

def get_aa_freq_vector(row):
    return np.array([row[f"freq_{aa}"] for aa in AA_ORDER], dtype=np.float32)


df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/try3.csv')
combined = []

for _, row in df.iterrows():
    pid = row["pid"]
    tx = row["tx"]

    label = mlb_cogs.transform([list(str(row["COG_labels"]))])[0]
    label_art = mlb_art_cogs.transform([list(str(row["artificial_COGs"]))])[0]
    label_comb = mlb_comb_cogs.transform([list(str(row["combined_COGs"]))])[0]

    aa_freq = get_aa_freq_vector(row)

    small_dict = big_seq_dict[str(tx)]
    seq_emb = small_dict[f"pid|{pid:019d}|tx|{tx}|"]

    protein_dict = {
        "protein_id": pid,
        "seq_embedding": seq_emb,                  # (L, 1024)
        "aa_freq": aa_freq,                          # (20,)
        "aa_energy_avg": row["avg_biosynthesis_cost"],
        "kmer_2mer": kmer_dict[pid]["2mer"],         # (400,)
        "kmer_3mer": kmer_dict[pid]["3mer"],         # (8000,) or reduced
        "cogs": label.astype(np.float32),           # (multi-hot)
        "artificial_cogs": label_art.astype(np.float32),
        "combined_cogs": label_comb.astype(np.float32),
        "description": desc_embeddings[pid],
    }

    combined.append(protein_dict)

with open("feature_dicts.pkl", "wb") as f:
    pickle.dump(combined, f)

print(f"Combined features for {len(combined)} proteins.")
