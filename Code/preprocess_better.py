import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer

with open("/lustre/group/NR-2025-03-003/Project/Encodings_Borr/kmer_freqs.pkl", "rb") as f:
    kmer_dict = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/Encodings_Borr/mlb_all.pkl", "rb") as f:
    mlb_cogs = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/Encodings_Borr/desc_embeddings_tfidf.pkl", "rb") as f:
    desc_embeddings = pickle.load(f)


out_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_Borr_DB_2")
out_dir.mkdir(exist_ok=True)


AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
def get_aa_freq_vector(row):
    return np.array([row[f"freq_{aa}"] for aa in AA_ORDER], dtype=np.float32)


df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/my_borr_database.csv')
df["COG_labels"] = df["COG_labels"].fillna("S")
df["artificial_COGs"] = df["artificial_COGs"].fillna("S")
df["combined_COGs"] = df["combined_COGs"].fillna("S")
seq_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/Borr_Emb")

for fasta_file in seq_dir.glob("*.pkl"):
    with open(fasta_file, "rb") as f:
        emb_dict = pickle.load(f)

    for prot_id, emb in emb_dict.items():
        splitted = prot_id.split("|")
        pid = splitted[1].lstrip("0")
        tx = splitted[3]

        row = df.loc[df['pid'] == int(pid)]
        label = mlb_cogs.transform(row["COG_labels"])
        label_summed = label.sum(axis=0)
        label_summed[0] = 0
        label_art = mlb_cogs.transform(row["artificial_COGs"])
        label_art_summed = label_art.sum(axis=0)
        label_art_summed[0] = 0
        label_comb = mlb_cogs.transform(row["combined_COGs"])
        label_comb_summed = label_comb.sum(axis=0)
        label_comb_summed[0] = 0
        aa_freq = get_aa_freq_vector(row)

        desc_vec = desc_embeddings[pid]
        kmer_2mer = kmer_dict[int(pid)]["2mer"]
        kmer_3mer = kmer_dict[int(pid)]["3mer"]

        is_artificial = np.array_equal(row["COG_labels"], row["combined_COGs"])

        protein_dict = {
            "protein_id": pid,
            "seq_embedding": emb,
            "aa_freq": aa_freq,
            "aa_energy_avg": row["avg_biosynthesis_cost"].item(),
            "kmer_2mer": kmer_2mer,
            "kmer_3mer": kmer_3mer,
            "cogs": label_summed.astype(np.float32),
            "artificial_cogs": label_art_summed.astype(np.float32),
            "combined_cogs": label_comb_summed.astype(np.float32),
            "cog_calculated": is_artificial,
            "description": desc_vec
        }

        # save one file per protein
        with open(out_dir / f"{pid}.pkl", "wb") as f:
            pickle.dump(protein_dict, f)

print("✅ All proteins saved as individual feature files.")
