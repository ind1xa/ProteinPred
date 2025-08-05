import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import MultiLabelBinarizer

with open("/lustre/group/NR-2025-03-003/Project/Encodings/mlb_all.pkl", "rb") as f:
    mlb = pickle.load(f)

protein_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_Borr_DB")

df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/try3.csv')
df["COG_labels"] = df["COG_labels"].fillna("X")
df["artificial_COGs"] = df["artificial_COGs"].fillna("X")
df["combined_COGs"] = df["combined_COGs"].fillna("X")

df["combined_COGs"] = df["combined_COGs"].apply(lambda x: x.split(","))

for index, row in df.iterrows():
    pid = int(row["pid"])
    try:
        with open(protein_dir / f"{pid}.pkl", "rb") as f:
            data = pickle.load(f)

        data["cogs"] = mlb.transform(row["COG_labels"])[0]
        data["artificial_cogs"] = mlb.transform(row["artificial_COGs"])[0]
        data["combined_cogs"] = mlb.transform(row["combined_COGs"])[0]

        with open(protein_dir / f"{pid}.pkl", "wb") as f:
            pickle.dump(data, f)
        
        print(f"All done with {pid}")

    except Exception as e:
        print(f"⚠️ Failed on {pid}: {e}")

