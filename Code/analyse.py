import pandas as pd

df = pd.read_csv('/lustre/group/NR-2025-03-003/Project/all_2025_3.csv')

results_path = "/lustre/group/NR-2025-03-003/Project/results_to_analyse.log"

instances = set()

with open(results_path, 'r') as f:
    lines = f.readlines()

all_s_df = pd.DataFrame(columns=['pid', 'seq'])

i = 0
while i < len(lines):
    if lines[i].startswith("Instance"):
        pid = lines[i].strip().split("/")[-1]
        
        if pid in instances:
            print("THERE ARE DUPLICATES")
            i += 2
            continue

        true_pred_line = lines[i+1].strip()
        true_label, pred_label = true_pred_line.split("      ")
        true_label = eval(true_label)
        pred_label = eval(pred_label)
        
        if 'S' in true_label and 'S' in pred_label:
            pid_tx = pid[:-4]
            seq, refseq = df.loc[df['pid_tx'] == pid_tx, ['seq', 'refseq_id']].values[0]
            print(f">{pid}\t{refseq}")
            print(seq)

        i += 2 
    else:
        i += 1