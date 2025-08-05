import numpy as np
from numba import njit, types
from numba.typed import Dict
import gc
import pandas as pd
import pickle
from tqdm import tqdm
from itertools import product
from pathlib import Path
from joblib import Parallel, delayed, parallel_backend


def get_2mer_positions(seq, kmer2idx):
    pos_dict = {}

    for kmer in kmer2idx.keys():
        pos_dict[kmer] = []

    total = len(seq) - 1
    for i in range(total):
        kmer = seq[i:i+2]
        if kmer in kmer2idx:
            pos_dict[kmer].append(i)

    return pos_dict


def compute_min_distances_lower_triangle(pos_dict, vocab):
    n_vocab = len(vocab)
    n_elements = n_vocab * (n_vocab + 1) // 2
    dist_triangle = np.full(n_elements, np.inf, dtype=np.float32)

    def triangle_index(i, j):
        if i < j:
            i, j = j, i
        return i * (i + 1) // 2 + j

    for i in range(n_vocab):
        for j in range(i + 1):
            positions_i = pos_dict[vocab[i]]
            positions_j = pos_dict[vocab[j]]
            if len(positions_i) == 0 or len(positions_j) == 0:
                continue

            min_dist = 50
            for p1 in positions_i:
                for p2 in positions_j:
                    if p1 == p2 and i == j:
                        continue  # skip comparing a position to itself for same kmer
                    dist = abs(p1 - p2)
                    if dist < min_dist:
                        min_dist = dist
            idx = triangle_index(i, j)
            # if min_dist != np.inf:
            #     print(f"{vocab[i]} ({i}) and {vocab[j]} ({j}): {idx}")
            dist_triangle[idx] = min_dist
    
    return dist_triangle

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def generate_kmer_vocab(k):
    return [''.join(p) for p in product(AMINO_ACIDS, repeat=k)]


def get_AA_costs():
    path = Path("/lustre/group/NR-2025-03-003/Project/Data/listAA20_energy_new.txt")
    costs = {}
    with open(path, 'r') as f:
        f.readline()  # skip header
        for line in f:
            splitted = line.strip().split()
            costs[splitted[0]] = int(splitted[-1])
    return costs


def compute_kmer_avg_costs(vocab, k, opportunity_costs):
    avg_costs = []
    for kmer in vocab:
        if all(aa in opportunity_costs for aa in kmer):
            avg_cost = np.mean([opportunity_costs[aa] for aa in kmer])
        else:
            avg_cost = 0
        avg_costs.append(avg_cost)
    return np.array(avg_costs, dtype=np.float32) 


def compute_kmer_total_costs(vocab, opportunity_costs):
    total_costs = []
    for kmer in vocab:
        if all(aa in opportunity_costs for aa in kmer):
            total_cost = sum([opportunity_costs[aa] for aa in kmer])
        else:
            total_cost = 0
        total_costs.append(total_cost)
    return np.array(total_costs, dtype=np.float32) 


def build_vocab_index(vocab):
    d = Dict.empty(
        key_type=types.unicode_type,
        value_type=types.int64,
    )
    for i, kmer in enumerate(vocab):
        d[kmer] = i
    return d


@njit
def count_kmers(seq, k, kmer2idx, vocab_size):
    counts = np.zeros(vocab_size, dtype=np.float32)  
    total = len(seq) - k + 1
    if total <= 0:
        return counts
    for i in range(total):
        kmer = seq[i:i+k]
        if kmer in kmer2idx:
            counts[kmer2idx[kmer]] += 1
    counts /= total
    return counts


@njit
def compute_kmer_cost_distribution(freq_vector, kmer_costs, bin_edges):
    bin_counts = np.zeros(len(bin_edges) - 1, dtype=np.float32)

    for freq, cost in zip(freq_vector, kmer_costs):
        bin_index = np.searchsorted(bin_edges, cost, side='right') - 1
        if bin_index >= len(bin_counts): 
            bin_index = len(bin_counts) - 1
        bin_counts[bin_index] += freq

    total = bin_counts.sum()
    if total > 0:
        bin_distribution = bin_counts / total
    else:
        bin_distribution = bin_counts 

    return bin_distribution


opportunity_costs = get_AA_costs()

KMER2_VOCAB = generate_kmer_vocab(2)
KMER4_VOCAB = generate_kmer_vocab(4)

KMER2_IDX = build_vocab_index(KMER2_VOCAB)
KMER4_IDX = build_vocab_index(KMER4_VOCAB)

KMER4_COSTS_TOT = compute_kmer_total_costs(KMER4_VOCAB, opportunity_costs)

KMER4_COSTS_AVG = compute_kmer_avg_costs(KMER4_VOCAB, 4, opportunity_costs)

num_bins = 20
bin_edges_4 = np.histogram_bin_edges(KMER4_COSTS_TOT, bins=num_bins) 

out_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_2/")
new_out_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_3/")

chunk_iter = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025_3.csv', chunksize=10000)

done_ids = set(p.stem for p in new_out_dir.glob("*.pkl"))

def process_row(row):
    pid_tx = row.pid_tx
    seq = row.seq
    pkl_path = out_dir / f"{pid_tx}.pkl"
    out_path = new_out_dir / f"{pid_tx}.pkl"

    if pid_tx in done_ids:
        print(f"Already processed {pid_tx}, skipping.")
        return

    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            protein_dict = pickle.load(f)

        pos_dict = get_2mer_positions(seq, KMER2_IDX)
        two_mer_dist_triangle = compute_min_distances_lower_triangle(pos_dict, np.array(KMER2_VOCAB))
        two_mer_dist_triangle_norm = two_mer_dist_triangle / len(seq)

        four_mer = count_kmers(seq, 4, KMER4_IDX, len(KMER4_VOCAB))
        four_mer_cost_tot = four_mer * KMER4_COSTS_TOT
        four_mer_cost_avg = four_mer * KMER4_COSTS_AVG
        four_mer_cost_distribution = compute_kmer_cost_distribution(four_mer, KMER4_COSTS_TOT, bin_edges_4)

        protein_dict["two_mer_dist_triangle"] = two_mer_dist_triangle.astype(np.float32)
        protein_dict["two_mer_dist_triangle_norm"] = two_mer_dist_triangle_norm.astype(np.float32)

        protein_dict["4mer"] = four_mer.astype(np.float32)
        protein_dict["4mer_cost_tot"] = four_mer_cost_tot.astype(np.float32)
        protein_dict["4mer_cost_avg"] = four_mer_cost_avg.astype(np.float32)
        protein_dict["4mer_cost_distribution"] = four_mer_cost_distribution

        with open(out_path, "wb") as f:
            pickle.dump(protein_dict, f)

for chunk in chunk_iter:
    with parallel_backend('threading', n_jobs=-1):
        Parallel()(delayed(process_row)(row) for row in chunk.itertuples(index=False))
