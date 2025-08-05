import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm
import gc
from pathlib import Path

from numba import njit
from numba.typed import Dict
from numba import types
from itertools import product

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs_2.pkl", "rb") as f:
    mlb_cogs = pickle.load(f)

# with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/desc_embeddings_tfidf.pkl", "rb") as f:
#     desc_embeddings = pickle.load(f)

out_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_with_euk/")

chunk_iter = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025_with_euk.csv', chunksize=10000)

for chunk in chunk_iter:
    for row in tqdm(chunk.itertuples(index=False), total=len(chunk)):
        pid_tx = row.pid_tx
        pkl_path = out_dir / f"{pid_tx}.pkl"

        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                protein_dict = pickle.load(f)

            # desc_vec = desc_embeddings.get(pid_tx)
            label_comb = mlb_cogs.transform(row.combined_COGs)
            label_comb_summed = label_comb.sum(axis=0)
            # is_artificial = set(row.COG_labels) == set(row.combined_COGs)

            protein_dict["combined_cogs"] = label_comb_summed.astype(np.float32)
            # protein_dict["cog_calculated"] = is_artificial
            # protein_dict["description"] = desc_vec

            with open(pkl_path, "wb") as f:
                pickle.dump(protein_dict, f)

    gc.collect()
