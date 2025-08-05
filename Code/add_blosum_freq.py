import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from itertools import product
from tqdm import tqdm
import os
from numba import njit
from numba.typed import Dict
from numba import types
from multiprocessing import Pool

from Bio.Align import substitution_matrices

blosum62 = substitution_matrices.load("BLOSUM62")
blosum80 = substitution_matrices.load("BLOSUM80")

def generate_kmer_vocab(k):
    AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
    return [''.join(p) for p in product(AMINO_ACIDS, repeat=k)]

def build_vocab_index(vocab):
    d = Dict.empty(
        key_type=types.unicode_type,
        value_type=types.int64,
    )
    for i, kmer in enumerate(vocab):
        d[kmer] = i
    return d

def get_blosum_score(blosum, aa1, aa2):
    try:
        return blosum[(aa1, aa2)]
    except KeyError:
        return blosum[(aa2, aa1)]

def precompute_similar_kmers(vocab, blosum, threshold):
    similar_kmers = {}
    for kmer in vocab:
        sims = []
        for candidate in vocab:
            if candidate == kmer:
                continue
            score = sum([get_blosum_score(blosum80, aa1, aa2) for aa1, aa2 in zip(kmer, candidate)])
            if score >= threshold:
                sims.append(candidate)
        similar_kmers[kmer] = sims
        # print(f"Processed {kmer}: {len(sims)} similar kmers found")
        # for elem in sims:
        #     print(f"  - {elem}")
    return similar_kmers

def build_similar_kmer_indices(vocab, similar_kmers, kmer2idx):
    indices = []
    for kmer in vocab:
        idxs = [kmer2idx[s] for s in similar_kmers[kmer]]
        indices.append(np.array(idxs, dtype=np.int64))
    return indices

@njit
def count_similar_kmers(seq, k, kmer2idx, similar_kmer_indices, vocab_size):
    counts = np.zeros(vocab_size, dtype=np.float32)
    total = len(seq) - k + 1
    if total <= 0:
        return counts
    for i in range(total):
        kmer = seq[i:i+k]
        if kmer in kmer2idx:
            idx = kmer2idx[kmer]
            sim_idxs = similar_kmer_indices[idx]
            for j in sim_idxs:
                counts[j] += 1
    counts /= total
    return counts

def process_files(file_list):
    for pkl_file in tqdm(file_list):
        try:
            with open(pkl_file, "rb") as f:
                prot = pickle.load(f)
        except EOFError:
            print(f"Skipping empty file: {pkl_file}")
            continue

        if "1mer_similar_counts" in prot:
            continue

        pid_tx = prot["pid_tx"]
        if pid_tx not in seq_df.index:
            continue

        seq = seq_df.loc[pid_tx, "seq"]

        sim_counts_1mer = count_similar_kmers(seq, 1, KMER1_IDX, SIM_IDX_1, len(KMER1_VOCAB))
        prot["1mer_similar_counts"] = sim_counts_1mer.astype(np.float32)

        sim_counts_2mer = count_similar_kmers(seq, 2, KMER2_IDX, SIM_IDX_2, len(KMER2_VOCAB))
        prot["2mer_similar_counts"] = sim_counts_2mer.astype(np.float32)

        sim_counts_3mer = count_similar_kmers(seq, 3, KMER3_IDX, SIM_IDX_3, len(KMER3_VOCAB))
        prot["3mer_similar_counts"] = sim_counts_3mer.astype(np.float32)

        with open(pkl_file, "wb") as f:
            pickle.dump(prot, f)

if __name__ == "__main__":
    out_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_3/")
    csv_path = "/lustre/group/NR-2025-03-003/Project/all_2025_3.csv"

    seq_df = pd.read_csv(csv_path).set_index("pid_tx")

    KMER1_VOCAB = generate_kmer_vocab(1)
    KMER2_VOCAB = generate_kmer_vocab(2)
    KMER3_VOCAB = generate_kmer_vocab(3)

    KMER1_IDX = build_vocab_index(KMER1_VOCAB)
    KMER2_IDX = build_vocab_index(KMER2_VOCAB)
    KMER3_IDX = build_vocab_index(KMER3_VOCAB)

    SIM_1 = precompute_similar_kmers(KMER1_VOCAB, blosum80, threshold=4)
    SIM_2 = precompute_similar_kmers(KMER2_VOCAB, blosum80, threshold=12)
    SIM_3 = precompute_similar_kmers(KMER3_VOCAB, blosum80, threshold=24)

    SIM_IDX_1 = build_similar_kmer_indices(KMER1_VOCAB, SIM_1, KMER1_IDX)
    SIM_IDX_2 = build_similar_kmer_indices(KMER2_VOCAB, SIM_2, KMER2_IDX)
    SIM_IDX_3 = build_similar_kmer_indices(KMER3_VOCAB, SIM_3, KMER3_IDX)

    # List of pickle files
    all_files = list(out_dir.glob("*.pkl"))
    num_workers = 16
    split_files = np.array_split(all_files, num_workers)

    # Optional: limit numpy/numba threads inside each worker
    os.environ["OMP_NUM_THREADS"] = "1"

    # Multiprocessing Pool
    with Pool(num_workers) as p:
        p.map(process_files, split_files)
