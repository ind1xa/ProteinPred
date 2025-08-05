import pandas as pd

df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025_3.csv')
seq_length_dict = dict(zip(df['pid_tx'], df['seq'].apply(len)))


import re

predictions = []

with open('/lustre/group/NR-2025-03-003/Project/MODEL2_all/results_all_new_seed.log') as f:
    lines = f.readlines()

j = 0
while not lines[j].startswith('Instance'):
    j += 1

import ast

for i in range(j, len(lines), 2):
    instance_line = lines[i].strip()
    if not instance_line.startswith('Instance'):
        break
    labels = lines[i+1].strip().split('      ')
    true_label = ast.literal_eval(labels[0])
    pred_label = ast.literal_eval(labels[1])

    pid_tx = instance_line.split('/')[-1][:-4]
    seq_len = seq_length_dict.get(pid_tx)
    
    correct = true_label == pred_label

    if seq_len is not None:
        predictions.append({
            'pid_tx': pid_tx,
            'seq_len': seq_len,
            'true': true_label,
            'pred': pred_label,
            'correct': correct
        })

import pandas as pd

pred_df = pd.DataFrame(predictions)

threshold = 20
short_seqs = pred_df[pred_df['seq_len'] < threshold]
long_seqs = pred_df[pred_df['seq_len'] >= threshold]

short_accuracy = short_seqs['correct'].mean()
long_accuracy = long_seqs['correct'].mean()

print(f'Accuracy on short sequences (<{threshold}): {short_accuracy:.2%}')
print(len(short_seqs))
print(f'Accuracy on long sequences (≥{threshold}): {long_accuracy:.2%}')
print(len(long_seqs))

print(short_seqs)

pred_df['num_preds'] = pred_df['pred'].apply(len)
multi_preds_accuracy = pred_df[pred_df['num_preds'] > 1]['correct'].mean()

print(multi_preds_accuracy)

import matplotlib.pyplot as plt

pred_df['length_bin'] = pd.cut(pred_df['seq_len'], bins=[0,10,20,30,50,100,500])

accuracy_by_bin = pred_df.groupby('length_bin')['correct'].mean()

accuracy_by_bin.plot(kind='bar')
plt.ylabel('Accuracy')
plt.xlabel('Sequence Length')
plt.title('Model Accuracy by Sequence Length')
plt.show()