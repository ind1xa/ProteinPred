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
                identifier = line.strip()[1:]  
                seq = []
            else:
                seq.append(line.strip().upper())
        if identifier:
            sequences[identifier] = "".join(seq) 
    return sequences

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
    
    cost = sum(AA_COSTS[aa] * aa_counts[aa] for aa in AA_COSTS)
    avg_cost = cost / total if total > 0 else 0
    
    return {
        "length": total,
        "avg_biosynthesis_cost": avg_cost
    }


def get_cog_features(emapper_dir):
    emapper_dir = Path(emapper_dir)
    emapper_files = list(emapper_dir.glob("*.emapper.annotations"))
    
    df_list = []
    
    for file in emapper_files:
        df = pd.read_csv(file, sep="\t", comment="#", low_memory=False)
        df['pid_tx'] = df['query'].apply(lambda x: x.split("\\t")[0])
        
        df["COG_labels"] = df["COG_category"].apply(lambda x: ''.join(list(x)) if pd.notnull(x) else "X")
        df["COG_labels"] = df["COG_labels"].replace("-", "X")
        print(df["COG_labels"])
        df["Description"] = df["Description"].fillna(" ")
        df["Description"] = df["Description"].replace("-", " ")
        
        df_list.append(df[['pid_tx', 'COG_labels', 'Description']])

    if not df_list:
        return pd.DataFrame(columns=['pid_tx', 'COG_labels', 'Description'])

    combined_df = pd.concat(df_list, ignore_index=True)

    def label_priority(label):
        if label == 'X':
            return 2
        elif label == 'S':
            return 1
        else:
            return 0

    combined_df['priority'] = combined_df['COG_labels'].apply(label_priority)

    combined_df.sort_values(by='priority', inplace=True)
    combined_df = combined_df.drop_duplicates(subset='pid_tx', keep='first').reset_index(drop=True)

    combined_df.drop(columns='priority', inplace=True)
    print(combined_df.head())
    
    return combined_df


def add_artificial_COGs():
    cluster_data = []
    with open('/lustre/group/NR-2025-03-003/Project/Data/cluster_analysis_with_euk.txt', 'r') as file:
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
                splitted = line.strip().split()
                pid_tx = splitted[0]
                current_cluster.append(pid_tx)        
            elif line.strip() == "--":
                continue
            elif line == "\n":
                if ignored_representative == False:
                    continue
                ignored_representative = False
                current_labels_list = list(current_labels)
                if len(current_labels_list) > 1 and "S" in current_labels_list and "X" not in current_labels_list:
                    current_labels_list.remove("S")
                if len(current_labels_list) > 1 and "X" in current_labels_list:
                    current_labels_list.remove("X")
                current_labels_list.sort()
                for pid_tx in current_cluster:
                    cluster_data.append((pid_tx, ''.join(current_labels_list)))
            else:
                # these are cluster cogs
                splitted = line.strip().split(",")
                for cog in splitted:
                    current_labels.add(cog)      

    cluster_df = pd.DataFrame(cluster_data, columns=["pid_tx", "artificial_COGs"])
    cluster_df["artificial_COGs"] = cluster_df["artificial_COGs"].replace("-", "X")
    return cluster_df

def COGs_combine(row):
    first = list(row["COG_labels"])
    second = list(row["artificial_COGs"])
    if len(first) == 1 and first[0] == "X" and len(second) == 1 and second[0] == "X":
        return "S"
    if len(first) == 1 and first[0] == "X" and len(second) == 1 and second[0] == "S":
        return "S"
    if len(first) == 1 and first[0] == "S" and len(second) == 1 and second[0] == "X":
        return "S"
    if len(first) == 1 and first[0] == "X":
        return "".join(second)
    if len(second) == 1 and second[0] == "X":
        return "".join(first)
    if len(first) == 1 and first[0] == "S":
        return "".join(second)
    if len(second) == 1 and second[0] == "S":
        return "".join(first)
    first_set = set(first)
    second_set = set(second)
    combination = first_set.union(second_set)
    combination_list = list(combination)
    if len(combination_list) > 2 and "S" in combination_list and "X"  in combination_list:
        combination_list.remove("S")
        combination_list.remove("X")
    if len(combination_list) > 1 and "S" in combination_list and "X" not in combination_list:
        combination_list.remove("S")
    if len(combination_list) > 1 and "X" in combination_list:
        combination_list.remove("X")
    combination_list.sort()
    return "".join(combination_list)


AA_COSTS = get_AA_costs()

seq_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/DB_all_2025")  

df_list = []
for fasta_file in seq_dir.glob("*.faa"):  
    sequences = read_fasta(fasta_file)
    
    rows = []

    for key, value in sequences.items():
        parts = key.split()
        pid_tx = parts[0].strip()  # 0000000004459871350
        refseq_id = parts[1].strip()
        seq = value  # sequence
        aa_features = compute_aa_features(seq)
    
        row = {'pid_tx': pid_tx, 'seq': seq, 'refseq_id': refseq_id, **aa_features}
        rows.append(row)

    df = pd.DataFrame(rows)
    df_list.append(df)
    print("ok")

pd.set_option('display.max_columns', None)
df = pd.concat(df_list)
other_df = get_cog_features("/lustre/group/NR-2025-03-003/Project/Data/emapper/")
print("progress1")
print(len(df))
print(len(other_df))
merged_df = pd.merge(df, other_df, on="pid_tx", how="left")
add_arts = add_artificial_COGs()
print("progress2")
merged_df = pd.merge(merged_df, add_arts, on="pid_tx", how="left")
print(len(merged_df))
merged_df["COG_labels"] = merged_df["COG_labels"].fillna("X")
merged_df["artificial_COGs"] = merged_df["artificial_COGs"].fillna("X")
merged_df["Description"] = merged_df["Description"].fillna(" ")
merged_df['combined_COGs'] = merged_df.apply(COGs_combine, axis=1)
merged_df["combined_COGs"] = merged_df["combined_COGs"].fillna("S")
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(merged_df["combined_COGs"])
# with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs_2.pkl", "wb") as f:
#     pickle.dump(mlb, f)
merged_df = merged_df.reindex(['pid_tx', 'refseq_id', 'seq', 'length', 'avg_biosynthesis_cost', 
       'Description', 'COG_labels', 'artificial_COGs', 'combined_COGs'], axis=1)
print(merged_df.head())
merged_df.to_csv("/lustre/group/NR-2025-03-003/Project/all_2025_with_euk.csv")