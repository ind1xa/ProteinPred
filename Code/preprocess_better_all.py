import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm import tqdm

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/kmer_freqs_opt_batch.pkl", "rb") as f:
    kmer_dict = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs.pkl", "rb") as f:
    mlb_cogs = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/desc_embeddings_tfidf.pkl", "rb") as f:
    desc_embeddings = pickle.load(f)


out_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025")
out_dir.mkdir(exist_ok=True)


df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025.csv')
df["COG_labels"] = df["COG_labels"].fillna("X")
df["artificial_COGs"] = df["artificial_COGs"].fillna("X")
df["combined_COGs"] = df["combined_COGs"].fillna("X")

for idx, row in tqdm(df.iterrows(), total=len(df)):

    splitted = prot_id.split("|")
    pid = splitted[1].lstrip("0")
    tx = splitted[3]

    row = df.loc[df['pid'] == int(pid)]
    label = mlb_cogs.transform(row["COG_labels"])[0]
    label_art = mlb_cogs.transform(row["artificial_COGs"])[0]
    label_comb = mlb_cogs.transform(row["combined_COGs"])[0]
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
        "cogs": label.astype(np.float32),
        "artificial_cogs": label_art.astype(np.float32),
        "combined_cogs": label_comb.astype(np.float32),
        "cog_calculated": is_artificial,
        "description": desc_vec
    }

    # save one file per protein
    with open(out_dir / f"{pid}.pkl", "wb") as f:
        pickle.dump(protein_dict, f)

print("✅ All proteins saved as individual feature files.")
