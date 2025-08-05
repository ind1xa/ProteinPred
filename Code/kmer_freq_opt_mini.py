import gc
import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
from numba import njit
from numba.typed import Dict
from numba import types
from itertools import product
from pathlib import Path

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

# def compute_kmer_cost_distribution(freq_vector, kmer_costs, bin_edges):
#     bin_counts = np.zeros(len(bin_edges) - 1, dtype=np.float32)

#     for freq, cost in zip(freq_vector, kmer_costs):
#         bin_index = np.searchsorted(bin_edges, cost, side='right') - 1
#         if bin_index >= len(bin_counts):  # handle cost == max bin edge
#             bin_index = len(bin_counts) - 1
#         bin_counts[bin_index] += freq

#     total = bin_counts.sum()
#     if total > 0:
#         bin_distribution = bin_counts / total
#     else:
#         bin_distribution = bin_counts  # stays zeroed if no k-mers

#     return bin_distribution

opportunity_costs = get_AA_costs()

KMER1_VOCAB = generate_kmer_vocab(1)
KMER2_VOCAB = generate_kmer_vocab(2)
KMER3_VOCAB = generate_kmer_vocab(3)

KMER1_IDX = build_vocab_index(KMER1_VOCAB)
KMER2_IDX = build_vocab_index(KMER2_VOCAB)
KMER3_IDX = build_vocab_index(KMER3_VOCAB)

KMER1_COSTS_TOT = compute_kmer_total_costs(KMER1_VOCAB, opportunity_costs)
KMER2_COSTS_TOT = compute_kmer_total_costs(KMER2_VOCAB, opportunity_costs)
KMER3_COSTS_TOT = compute_kmer_total_costs(KMER3_VOCAB, opportunity_costs)

KMER1_COSTS_AVG = compute_kmer_avg_costs(KMER1_VOCAB, 1, opportunity_costs)
KMER2_COSTS_AVG = compute_kmer_avg_costs(KMER2_VOCAB, 2, opportunity_costs)
KMER3_COSTS_AVG = compute_kmer_avg_costs(KMER3_VOCAB, 3, opportunity_costs)

# num_bins = 20
# bin_edges_1 = np.histogram_bin_edges(KMER1_COSTS_TOT, bins=num_bins) 
# bin_edges_2 = np.histogram_bin_edges(KMER2_COSTS_TOT, bins=num_bins)
# bin_edges_3 = np.histogram_bin_edges(KMER3_COSTS_TOT, bins=num_bins) 

BATCH_SIZE = 10000  # Adjust as needed based on available memory

out_dir = Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_mini_2/")
out_dir.mkdir(exist_ok=True)

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs_2.pkl", "rb") as f:
    mlb_cogs = pickle.load(f)

with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/desc_embeddings_tfidf.pkl", "rb") as f:
    desc_embeddings = pickle.load(f)

chunk_iter = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025_2.csv', chunksize=BATCH_SIZE)

for chunk in chunk_iter:
    
    for row in tqdm(chunk.itertuples(index=False), total=len(chunk)):
        pid_tx = row.pid_tx
        seq = row.seq

        one_mer = count_kmers(seq, 1, KMER1_IDX, len(KMER1_VOCAB))
        two_mer = count_kmers(seq, 2, KMER2_IDX, len(KMER2_VOCAB))
        three_mer = count_kmers(seq, 3, KMER3_IDX, len(KMER3_VOCAB))

        one_mer_cost_tot = one_mer * KMER1_COSTS_TOT
        two_mer_cost_tot = two_mer * KMER2_COSTS_TOT
        three_mer_cost_tot = three_mer * KMER3_COSTS_TOT

        two_mer_cost_avg = two_mer * KMER2_COSTS_AVG
        three_mer_cost_avg = three_mer * KMER3_COSTS_AVG

        # one_mer_cost_distribution = compute_kmer_cost_distribution(one_mer, KMER1_COSTS_TOT, bin_edges_1)
        # two_mer_cost_distribution = compute_kmer_cost_distribution(two_mer, KMER2_COSTS_TOT, bin_edges_2)
        # three_mer_cost_distribution = compute_kmer_cost_distribution(three_mer, KMER3_COSTS_TOT, bin_edges_3)

        desc_vec = desc_embeddings[pid_tx]
        # label = mlb_cogs.transform(row.COG_labels)[0]
        # label_art = mlb_cogs.transform(row.artificial_COGs)[0]
        label_comb = mlb_cogs.transform(row.combined_COGs)[0]
        is_artificial = set(row.COG_labels) == set(row.combined_COGs)

        protein_dict = {
            "pid_tx": pid_tx,
            "aa_energy_avg": row.avg_biosynthesis_cost,
            "1mer": one_mer.astype(np.float32),
            "2mer": two_mer.astype(np.float32),
            "3mer": three_mer.astype(np.float32),
            "1mer_cost_tot": one_mer_cost_tot.astype(np.float32),
            "2mer_cost_tot": two_mer_cost_tot.astype(np.float32),
            "3mer_cost_tot": three_mer_cost_tot.astype(np.float32),
            "2mer_cost_avg": two_mer_cost_avg.astype(np.float32),
            "3mer_cost_avg": three_mer_cost_avg.astype(np.float32),
            # "1mer_cost_distribution": one_mer_cost_distribution,
            # "2mer_cost_distribution": two_mer_cost_distribution,
            # "3mer_cost_distribution": three_mer_cost_distribution,
            # "cogs": label.astype(np.float32),
            # "artificial_cogs": label_art.astype(np.float32),
            "combined_cogs": label_comb.astype(np.float32),
            "cog_calculated": is_artificial,
            "description": desc_vec
        }

        # save one file per protein
        with open(out_dir / f"{pid_tx}.pkl", "wb") as f:
            pickle.dump(protein_dict, f)

    gc.collect()

