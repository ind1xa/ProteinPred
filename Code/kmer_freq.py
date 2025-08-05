from itertools import product
from collections import Counter
from tqdm import tqdm
import numpy as np
import pickle
import pandas as pd
from pathlib import Path

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

def generate_kmer_vocab(k):
    return [''.join(p) for p in product(AMINO_ACIDS, repeat=k)]

def get_kmer_freq_vector(seq, k, vocab):
    counts = Counter([seq[i:i+k] for i in range(len(seq) - k + 1)])
    total_kmers = sum(counts.values())

    # normalize and vectorize in fixed vocab order
    freqs = np.array([counts.get(kmer, 0) / total_kmers if total_kmers > 0 else 0 for kmer in vocab])
    return freqs

def get_AA_costs():
    path = Path("/lustre/group/NR-2025-03-003/Project/Data/listAA20_energy_new.txt")
    costs = {}
    with open(path, 'r') as f:
        #skip first line
        f.readline()
        for line in f:
            splitted = line.strip().split()
            costs[splitted[0]] = int(splitted[-1])
    return costs

def compute_kmer_avg_costs(vocab, k):
    avg_costs = []
    for kmer in vocab:
        if all(aa in opportunity_costs for aa in kmer):
            avg_cost = np.mean([opportunity_costs[aa] for aa in kmer])
        else:
            avg_cost = 0
        avg_costs.append(avg_cost)
    return np.array(avg_costs, dtype=np.float32)

def compute_kmer_total_costs(vocab):
    total_costs = []
    for kmer in vocab:
        if all(aa in opportunity_costs for aa in kmer):
            total_cost = sum([opportunity_costs[aa] for aa in kmer])
        else:
            total_cost = 0
        total_costs.append(total_cost)
    return np.array(total_costs, dtype=np.float32)

def compute_kmer_cost_distribution(freq_vector, kmer_costs, bin_edges):
    bin_counts = np.zeros(len(bin_edges) - 1, dtype=np.float32)

    for freq, cost in zip(freq_vector, kmer_costs):
        
        bin_index = np.searchsorted(bin_edges, cost, side='right') - 1
        if bin_index >= len(bin_counts):  # in case of edge values
            bin_index = len(bin_counts) - 1
        bin_counts[bin_index] += freq  # add the frequency into the bin

   
    total = bin_counts.sum()
    if total > 0:
        bin_distribution = bin_counts / total
    else:
        bin_distribution = bin_counts  # stays zeroed if no k-mers

    return bin_distribution

opportunity_costs = get_AA_costs()

kmer_data = {}  # protein_id = dict of k-mer features

df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025.csv')

KMER1_VOCAB = generate_kmer_vocab(1)    # 20
KMER2_VOCAB = generate_kmer_vocab(2)    # 400
KMER3_VOCAB = generate_kmer_vocab(3)    # 8000
# KMER4_VOCAB = generate_kmer_vocab(4)    # 160000

KMER1_COSTS_TOT = compute_kmer_total_costs(KMER1_VOCAB)
KMER2_COSTS_TOT = compute_kmer_total_costs(KMER2_VOCAB)
KMER3_COSTS_TOT = compute_kmer_total_costs(KMER3_VOCAB)
# KMER4_COSTS_TOT = compute_kmer_total_costs(KMER4_VOCAB)

KMER1_COSTS_AVG = compute_kmer_avg_costs(KMER1_VOCAB, 1)
KMER2_COSTS_AVG = compute_kmer_avg_costs(KMER2_VOCAB, 2)
KMER3_COSTS_AVG = compute_kmer_avg_costs(KMER3_VOCAB, 3)
# KMER4_COSTS_AVG = compute_kmer_avg_costs(KMER4_VOCAB, 4)

# num_bins = 20
# bin_edges_1 = np.histogram_bin_edges(KMER1_COSTS_TOT, bins=num_bins) 
# bin_edges_2 = np.histogram_bin_edges(KMER2_COSTS_TOT, bins=num_bins)
# bin_edges_3 = np.histogram_bin_edges(KMER3_COSTS_TOT, bins=num_bins) 
# bin_edges_4 = np.histogram_bin_edges(KMER4_COSTS_TOT, bins=num_bins)

for idx, row in tqdm(df.iterrows(), total=len(df)):
    pid_tx = row["pid_tx"]
    seq = row["seq"]

    one_mer = get_kmer_freq_vector(seq, 1, KMER1_VOCAB)
    two_mer = get_kmer_freq_vector(seq, 2, KMER2_VOCAB)
    three_mer = get_kmer_freq_vector(seq, 3, KMER3_VOCAB)
    # four_mer = get_kmer_freq_vector(seq, 4, KMER4_VOCAB)

    one_mer_cost_tot = one_mer * KMER1_COSTS_TOT
    two_mer_cost_tot = two_mer * KMER2_COSTS_TOT
    three_mer_cost_tot = three_mer * KMER3_COSTS_TOT
    # four_mer_cost_tot = four_mer * KMER4_COSTS_TOT

    one_mer_cost_avg = one_mer * KMER1_COSTS_AVG
    two_mer_cost_avg = two_mer * KMER2_COSTS_AVG
    three_mer_cost_avg = three_mer * KMER3_COSTS_AVG
    # four_mer_cost_avg = four_mer * KMER4_COSTS_AVG

    # one_mer_cost_distribution = compute_kmer_cost_distribution(one_mer, KMER1_COSTS_TOT, bin_edges_1)
    # two_mer_cost_distribution = compute_kmer_cost_distribution(two_mer, KMER2_COSTS_TOT, bin_edges_2)
    # three_mer_cost_distribution = compute_kmer_cost_distribution(three_mer, KMER3_COSTS_TOT, bin_edges_3)
    # four_mer_cost_distribution = compute_kmer_cost_distribution(four_mer, KMER4_COSTS_TOT, bin_edges_4)


    kmer_data[pid_tx] = {
        "1mer": one_mer.astype(np.float32),
        "2mer": two_mer.astype(np.float32),
        "3mer": three_mer.astype(np.float32),
        # "4mer": four_mer.astype(np.float32),
        "1mer_cost_tot": one_mer_cost_tot.astype(np.float32),
        "2mer_cost_tot": two_mer_cost_tot.astype(np.float32),
        "3mer_cost_tot": three_mer_cost_tot.astype(np.float32),
        # "4mer_cost_tot": four_mer_cost_tot.astype(np.float32),
        "1mer_cost_avg": one_mer_cost_avg.astype(np.float32),
        "2mer_cost_avg": two_mer_cost_avg.astype(np.float32),
        "3mer_cost_avg": three_mer_cost_avg.astype(np.float32),
        # "4mer_cost_avg": four_mer_cost_avg.astype(np.float32),
        # "1mer_cost_distribution": one_mer_cost_distribution,
        # "2mer_cost_distribution": two_mer_cost_distribution,
        # "3mer_cost_distribution": three_mer_cost_distribution,
        # "4mer_cost_distribution": four_mer_cost_distribution
    }

# Save to disk
with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/kmer_freqs.pkl", "wb") as f:
    pickle.dump(kmer_data, f)
    