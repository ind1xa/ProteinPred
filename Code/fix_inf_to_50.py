import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm

data_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_3/")

for pkl_path in tqdm(list(data_dir.glob("*.pkl"))):
    try:
        with open(pkl_path, "rb") as f:
            protein_dict = pickle.load(f)
    except EOFError:
        print(f"Skipping empty or corrupted file")

    # Check and fix if necessary
    if "two_mer_dist_triangle_norm" in protein_dict:
        dist = protein_dict["two_mer_dist_triangle_norm"]
        if np.isinf(dist).any():
            dist[np.isinf(dist)] = 50
            protein_dict["two_mer_dist_triangle_norm"] = dist

            # Resave
            with open(pkl_path, "wb") as f:
                pickle.dump(protein_dict, f)
