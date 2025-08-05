from collections import defaultdict

file_path = "/lustre/group/NR-2025-03-003/Project/results_all_with_euk.log"

# nested dict: misclassifications[true_label][pred_label] = list of PIDs
misclassifications = defaultdict(lambda: defaultdict(list))
true_label_counts = defaultdict(int)

with open(file_path, 'r') as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    if lines[i].startswith("Instance"):
        pid = lines[i].strip().split(" ")[1]

        true_pred_line = lines[i+1].strip()
        try:
            true_label, pred_label = true_pred_line.split("      ")
            true_label = true_label.strip("[]' ")
            pred_label = pred_label.strip("[]' ")
        except ValueError:
            # in case line is malformed or missing
            i += 2
            continue

        true_label_counts[true_label] += 1

        if true_label != pred_label:
            misclassifications[true_label][pred_label].append(pid)

        i += 2  # move to next instance line
    else:
        i += 1

# Print results
# for true_label, pred_dict in misclassifications.items():
#     print(f"\nTrue label: '{true_label}'")
#     for pred_label, pids in pred_dict.items():
#         print(f"  Predicted as '{pred_label}': {len(pids)} instances")
#         # for pid in pids:
#         #     print(f"    {pid}")

with open("/lustre/group/NR-2025-03-003/Project/misclassification_summary.txt", "w") as out_file:
    for true_label, pred_dict in misclassifications.items():
        total_instances = true_label_counts[true_label]
        out_file.write(f"\nTrue label: '{true_label}'\n")
        for pred_label, pids in pred_dict.items():
            percentage = (len(pids) / total_instances)
            if percentage >= 0.005:
                out_file.write(f"  Predicted as '{pred_label}': {len(pids)} instances\n")
                # for pid in pids:
                #     out_file.write(f"    {pid}\n")
