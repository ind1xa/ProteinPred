from pathlib import Path
import torch
import numpy as np
import pickle
import os
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

def read_fasta(fasta_path):
    sequences = {}
    with open(fasta_path, 'r') as f:
        identifier = None
        seq = []
        for line in f:
            if line.startswith(">"):
                if identifier:
                    sequences[identifier] = "".join(seq)
                identifier = line.strip().split()[0][1:]  
                seq = []
            else:
                seq.append(line.strip().upper())
        if identifier:
            sequences[identifier] = "".join(seq) 
    return sequences

MAX_LEN = 1024
EMBED_DIM = 1024

# def load_and_pad_embeddings(pkl_path):
#     with open(pkl_path, "rb") as f:
#         emb_dict = pickle.load(f)
    
#     data = []
#     mask = []
#     ids = []

#     for prot_id, emb in emb_dict.items():
#         emb = np.array(emb)  # shape: (L, 1024)
#         L = emb.shape[0]

#         if L > MAX_LEN:
#             emb = emb[:MAX_LEN]
#             m = np.ones(MAX_LEN)
#         else:
#             pad_len = MAX_LEN - L
#             emb = np.pad(emb, ((0, pad_len), (0, 0)), mode='constant')
#             m = np.concatenate([np.ones(L), np.zeros(pad_len)])
        
#         data.append(emb)
#         mask.append(m)
#         ids.append(prot_id)

#     data_tensor = torch.tensor(data).float()  # (N, MAX_LEN, 1024)
#     mask_tensor = torch.tensor(mask).float()  # (N, MAX_LEN)

#     return data_tensor, mask_tensor, ids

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

def compute_aa_features(seq):
    seq = seq.upper()
    aa_counts = {aa: 0 for aa in AA_COSTS}
    
    for aa in seq:
        if aa in aa_counts:
            aa_counts[aa] += 1
    
    total = sum(aa_counts.values())
    freqs = {f"freq_{aa}": count / total for aa, count in aa_counts.items()}
    
    cost = sum(AA_COSTS[aa] * aa_counts[aa] for aa in AA_COSTS)
    avg_cost = cost / total if total > 0 else 0
    
    return {
        "length": total,
        "avg_biosynthesis_cost": avg_cost,
        **freqs
    }

def extract_query_details(query):
    parts = query.split('|')
    pid = parts[1]
    refseq_id = parts[4]
    refseq_id = refseq_id[2:]
    return pid, refseq_id

# def create_list(input):
#     my_list = []
#     for letter in input:
#         my_list.append(letter)
#     result = ', '.join(my_list)
#     if len(input) > 1:
#         print(input)
#         print(result)
#     return result

# def safe_parse_labels(val):
#     if pd.isna(val):
#         return ["NA"]
#     if isinstance(val, list):
#         return val
#     if isinstance(val, str):
#         return list(val)

def get_cog_features():
    df = pd.read_csv("/lustre/group/NR-2025-03-003/Project/Data/emapper_BM_annot.txt.emapper.annotations", sep="\t", comment="#", low_memory=False)
    df['pid'], df['refseq_id'] = zip(*df['query'].apply(extract_query_details))
    
    df["COG_labels"] = df["COG_category"].apply(lambda x: ','.join(list(x)))  # e.g. 'GK' → ['G', 'K']
    df["COG_labels"] = df["COG_labels"].fillna("NA")
    df["Description"] = df["Description"].fillna(" ")
    df["COG_labels"] = df["COG_labels"].replace("-", "NA")
    df["Description"] = df["Description"].replace("-", " ")

    mlb = MultiLabelBinarizer()
    # df["COG_labels"] = df["COG_labels"].apply(safe_parse_labels)
    Y = mlb.fit_transform(df["COG_labels"])
    with open("mlb_cogs.pkl", "wb") as f:
        pickle.dump(mlb, f)

    # id_to_labels_and_desc = dict(zip(df["pid"], zip(df["COG_labels"], df["Description"], df["refseq_id"])))
    df = df[['pid', 'COG_labels', 'Description', 'refseq_id']]
    return df


def add_artificial_COGs():
    cluster_data = []
    with open('/lustre/group/NR-2025-03-003/Project/Data/EnergyAnalysis_Borr/min_1_elem/COG_clu_analysis.txt', 'r') as file:
        lines = file.readlines()
        current_cluster = []
        current_labels = set()
        ignored_representative = False
        for line in lines:
            if line.startswith("pid|") and not ignored_representative:
                # new cluster starts
                current_cluster = []
                current_labels = set()
                ignored_representative = True
            elif line.startswith("pid|"):
                # this is a cluster memeber
                splitted = line.strip().split("|")
                pid = splitted[1]
                current_cluster.append(pid)        
            elif line.strip() == "--":
                continue
            elif line == "\n":
                if ignored_representative == False:
                    continue
                ignored_representative = False
                current_labels_list = list(current_labels)
                if len(current_labels_list) > 1 and "S" in current_labels_list and "NA" not in current_labels_list:
                    current_labels_list.remove("S")
                if len(current_labels_list) > 1 and "NA" in current_labels_list:
                    current_labels_list.remove("NA")
                current_labels_list.sort()
                for pid in current_cluster:
                    cluster_data.append((pid, ','.join(current_labels_list)))
            else:
                # this is a COG
                splitted = line.strip().split("\t")
                cog = splitted[0]
                current_labels.add(cog)      

    cluster_df = pd.DataFrame(cluster_data, columns=["pid", "artificial_COGs"])
    return cluster_df

def COGs_combine(row):
    first = row["COG_labels"].split(",")
    second = row["artificial_COGs"].split(",")
    if len(first) == 1 and first[0] == "NA":
        return ",".join(second)
    if len(second) == 1 and second[0] == "NA":
        return ",".join(first)
    if len(first) == 1 and first[0] == "S":
        return ",".join(second)
    if len(second) == 1 and second[0] == "S":
        return ",".join(first)
    first_set = set(first)
    second_set = set(second)
    combination = first_set.union(second_set)
    combination_list = list(combination)
    if len(combination_list) > 1 and "S" in combination_list and "NA" not in combination_list:
        combination_list.remove("S")
    if len(combination_list) > 1 and "NA" in combination_list:
        combination_list.remove("NA")
    combination_list.sort()
    return ",".join(combination_list)


AA_COSTS = get_AA_costs()

seq_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/DB_Borr")  


df_list = []
for fasta_file in seq_dir.glob("*.faa"):  
    sequences = read_fasta(fasta_file)
    
    rows = []

    for key, value in sequences.items():
        parts = key.split('|')
        pid = parts[1]  # 0000000004459871350
        tx = parts[3]  # tx
        seq = value  # sequence
        aa_features = compute_aa_features(seq)
    
        row = {'pid': pid, 'tx': tx, 'seq': seq, **aa_features}
        rows.append(row)

    df = pd.DataFrame(rows)
    df_list.append(df)


df = pd.concat(df_list)
other_df = get_cog_features()
print(len(df))
print(len(other_df))
merged_df = pd.merge(df, other_df, on="pid", how="left")
add_arts = add_artificial_COGs()
merged_df = pd.merge(merged_df, add_arts, on="pid", how="left")
print(len(merged_df))
merged_df["COG_labels"] = merged_df["COG_labels"].fillna("NA")
merged_df["Description"] = merged_df["Description"].fillna(" ")
merged_df["refseq_id"] = merged_df["refseq_id"].fillna("TODO")
merged_df['combined_COGs'] = merged_df.apply(COGs_combine, axis=1)
merged_df = merged_df.reindex(['pid', 'tx', 'refseq_id', 'seq', 'length', 'avg_biosynthesis_cost', 'freq_A',
       'freq_R', 'freq_N', 'freq_D', 'freq_C', 'freq_E', 'freq_Q', 'freq_G',
       'freq_H', 'freq_I', 'freq_L', 'freq_K', 'freq_M', 'freq_F', 'freq_P',
       'freq_S', 'freq_T', 'freq_W', 'freq_Y', 'freq_V',
       'Description', 'COG_labels', 'artificial_COGs', 'combined_COGs'], axis=1)
merged_df.to_csv("try3.csv")