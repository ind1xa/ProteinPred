import pandas as pd
import numpy as np
from collections import Counter
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import re
from pathlib import Path

db = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025_with_euk.csv')

db.set_index('pid_tx', inplace=True)

results = []
with open("/lustre/group/NR-2025-03-003/Project/results_to_analyse_euk.log") as f:
    lines = f.readlines()

i = 0
while i < len(lines)-15:
    if lines[i].startswith("Instance"):
        if lines[i+2].startswith("/lustre"):
            i += 2
            continue
        instance_line = lines[i].strip()
        true_line = lines[i+1].strip()

        k_min = 4
        k_max = 9
        for k in range(k_min, k_max):
            if lines[i+k].startswith("Instance"):
                break

        prob_lines = ', '.join([lines[i+2+j].strip() for j in range(k-2)])
        i += k

        instance_id = instance_line.split("/")[-1]
        true_label, pred_label = true_line.split("      ")
        true_label = eval(true_label)
        pred_label = eval(pred_label)
        prob_str = prob_lines.replace("Predicted probability: ", "")
        prob_str_cleaned = re.sub(r'(?<=\d)\s+(?=\d)', ', ', prob_str)

        try:
            probs = np.array(eval(prob_str_cleaned))
        except Exception as e:
            print(f"Error parsing probabilities for {instance_id}: {e}")
            continue

        results.append({
            'instance': instance_id[:-4],
            'true_class': true_label,
            'pred_class': pred_label,
            'probs': probs
        })
    else:
        i += 1

df = pd.DataFrame(results)


# labels = sorted(df['true_class'].unique())
# cm = confusion_matrix(df['true_class'], df['pred_class'], labels=labels)

# plt.figure(figsize=(12, 10))
# sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap="YlGnBu")
# plt.xlabel("Predicted label")
# plt.ylabel("True label")
# plt.title("Confusion Matrix")
# plt.show()


confused = df[df['true_class'] != df['pred_class']]
df_exploded = confused.explode('true_class').explode('pred_class')
print(print(df_exploded[df_exploded['true_class'] == 'Y']))
confusion_counts = df_exploded.groupby(['true_class', 'pred_class']).size().reset_index(name='count')
# confusion_counts = confused.groupby(['true_class', 'pred_class']).size().reset_index(name='count')
confusion_counts = confusion_counts.sort_values(by='count', ascending=False)

print("Most frequent misclassifications:")
print(confusion_counts.head(20))

s_misclassified = df_exploded[df_exploded['true_class'] == 'S']
s_misclassified_high_prob = s_misclassified[s_misclassified['probs'].apply(lambda x: np.max(x)) > 0.999]
s_counts = s_misclassified_high_prob['pred_class'].value_counts()

print("\n'S' proteins most often misclassified as:")
print(s_counts)

df_exploded['max_prob'] = df_exploded['probs'].apply(lambda x: np.max(x))
avg_confidence = df_exploded.groupby(['instance', 'true_class', 'pred_class'])['max_prob'].mean().reset_index()

print("\nAverage confidence in misclassifications:")
print(avg_confidence.sort_values(by='max_prob', ascending=False).head(50))

confused_with_meta = avg_confidence.merge(db, left_on='instance', right_index=True, how='left')
print("\nSample misclassified proteins with metadata:")
print(confused_with_meta.head(50))

confused_with_meta = confused_with_meta.sort_values(by='max_prob', ascending=False)

borr_tx = set()
lactob_tx = set()
moll_tx = set()
myxo_tx = set()
archea_tx = set()
bact_tx = set()

borr_file = Path("/lustre/group/NR-2025-03-003/Project/Data/taxIds_Borr.txt")
lactob_file = Path("/lustre/group/NR-2025-03-003/Project/Data/taxIDs_Lactobacillales_new.txt")
moll_file = Path("/lustre/group/NR-2025-03-003/Project/Data/taxIds_M.txt")
myxo_file = Path("/lustre/group/NR-2025-03-003/Project/Data/taxIds_Myxo.txt")
archea_file = Path("/lustre/group/NR-2025-03-003/Project/Data/taxIds_A.txt")
bact_file = Path("/lustre/group/NR-2025-03-003/Project/Data/taxIds_B.txt")

with open(borr_file, "r") as f:
    f.readline()  
    for line in f:
        tx = line.strip().split("\t")[0]
        borr_tx.add(tx)

with open(lactob_file, "r") as f:
    f.readline()  
    for line in f:
        tx = line.strip().split("\t")[0]
        lactob_tx.add(tx)

with open(moll_file, "r") as f:
    f.readline()  
    for line in f:
        tx = line.strip().split("\t")[0]
        moll_tx.add(tx)

with open(myxo_file, "r") as f:
    for line in f:
        tx = line.strip().split("\t")[0]
        myxo_tx.add(tx)

with open(archea_file, "r") as f:
    for line in f:
        tx = line.strip().split("\t")[0]
        archea_tx.add(tx)

with open(bact_file, "r") as f:
    for line in f:
        tx = line.strip().split("\t")[0]
        bact_tx.add(tx)

borr_set = set()
lactob_set = set()
moll_set = set()
myxo_set = set()
other_set = set()
archea_set = set()
bact_set = set()
top_100_counter = 0 
for index, row in confused_with_meta.iterrows():
    pid = row['instance']
    tx = pid.split("|")[3]
    top_100_counter += 1
    if top_100_counter < 100:
        true_class = row['true_class']
        if true_class == 'S':
            print(row)
    if top_100_counter == 150:
        print("TOP 100")
        print(f"Borr: {len(borr_set)}, Lactobacillales: {len(lactob_set)}, Mollusca: {len(moll_set)}, Myxobacteria: {len(myxo_set)}, Other: {len(other_set)}, Archea: {len(archea_set)}, Bact: {len(bact_set)}")
    if tx in borr_tx:
        confused_with_meta.at[index, 'group'] = 'Borr'
        borr_set.add(pid)
    elif tx in lactob_tx:
        confused_with_meta.at[index, 'group'] = 'Lactobacillales'
        lactob_set.add(pid)
    elif tx in moll_tx:
        confused_with_meta.at[index, 'group'] = 'Mollusca'
        moll_set.add(pid)
    elif tx in myxo_tx:
        confused_with_meta.at[index, 'group'] = 'Myxobacteria'
        myxo_set.add(pid)
    elif tx in archea_tx:
        confused_with_meta.at[index, 'group'] = 'Archea'
        archea_set.add(pid)
    elif tx in bact_tx:
        confused_with_meta.at[index, 'group'] = 'Bacteria'
        bact_set.add(pid)
    else:
        confused_with_meta.at[index, 'group'] = 'Other'
        other_set.add(pid)

print("FINAL")
print(f"Borr: {len(borr_set)}, Lactobacillales: {len(lactob_set)}, Mollusca: {len(moll_set)}, Myxobacteria: {len(myxo_set)}, Archea: {len(archea_set)}, Bact: {len(bact_set)}, Other: {len(other_set)}")

confused_with_meta.to_csv("misclassified_with_metadata_euk.csv", index=False)

count_bor = 0
count_lactob = 0
count_moll = 0
count_myxo = 0
count_other = 0
count_archea = 0
count_bact = 0
for index, row in df.iterrows():
    pid = row['instance']
    tx = pid.split("|")[3]
    if tx in borr_tx:
        count_bor += 1
    elif tx in lactob_tx:
        count_lactob += 1
    elif tx in moll_tx:
        count_moll += 1
    elif tx in myxo_tx:
        count_myxo += 1
    elif tx in archea_tx:
        count_archea += 1
    elif tx in bact_tx:
        count_bact += 1
    else:
        count_other += 1

print("TOTAL")
print(f"Borr: {count_bor}, Lactobacillales: {count_lactob}, Mollusca: {count_moll}, Myxobacteria: {count_myxo}, Other: {count_other}, Archea: {count_archea}, Bact: {count_bact}")