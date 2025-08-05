from collections import defaultdict


file_path = "/lustre/group/NR-2025-03-003/Project/predictions.txt"

misclassified = defaultdict(list)

with open(file_path, 'r') as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    if lines[i].startswith("Instance"):
        pid = lines[i].strip().split("/")[-1]

        true_pred_line = lines[i+1].strip()
        
        true_label, pred_label = true_pred_line.split("      ")
        true_label = true_label.strip("[]' ")
        pred_label = pred_label.strip("[]' ")
        
        if true_label == 'S' and pred_label != 'X' and pred_label != 'S':
            misclassified[pred_label].append(pid)

        i += 2 
    else:
        i += 1


for label, pids in misclassified.items():
    print(f"\nPredicted as '{label}': {len(pids)} instances")
    for pid in pids:
        print(f"  {pid}")
