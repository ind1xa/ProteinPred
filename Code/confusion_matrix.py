from collections import defaultdict
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import multilabel_confusion_matrix, classification_report, precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer



file_path = "/lustre/group/NR-2025-03-003/Project/results_to_analyse.log"

instances = set()
true_labels = []
pred_labels = []

with open(file_path, 'r') as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    if lines[i].startswith("Instance"):
        pid = lines[i].strip().split("/")[-1]
        

        if pid in instances:
            i += 2
            continue

        true_pred_line = lines[i+1].strip()
        true_label, pred_label = true_pred_line.split("      ")
        true_label = eval(true_label)
        pred_label = eval(pred_label)
        true_labels.append(true_label)
        pred_labels.append(pred_label)

        i += 2 
    else:
        i += 1

all_labels = sorted(list(set([label for sublist in true_labels + pred_labels for label in sublist])))

# Binarize the label lists for sklearn
mlb = MultiLabelBinarizer(classes=all_labels)
y_true = mlb.fit_transform(true_labels)
y_pred = mlb.transform(pred_labels)

# Compute multilabel confusion matrices
mcm = multilabel_confusion_matrix(y_true, y_pred)

# Show confusion matrix for each label
summary = []
for i, label in enumerate(mlb.classes_):
    tn, fp, fn, tp = mcm[i].ravel()
    print(f"\nLabel: {label}")
    print(f"TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    summary.append({
        'Label': label,
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'TN': tn
    })

df_summary = pd.DataFrame(summary)
print(df_summary)

plt.figure(figsize=(8, len(all_labels)*0.5+2))
sns.heatmap(df_summary.set_index('Label'), annot=True, fmt='d', cmap='YlGnBu_r')
plt.title('Confusion Matrix Values per Label')
plt.tight_layout()
plt.show()
plt.savefig('confusion_matrix_summary.png')

precision, recall, f1, support = precision_recall_fscore_support(
    y_true, y_pred, zero_division=0)

metrics_df = pd.DataFrame({
    'Label': mlb.classes_,
    'Precision': precision,
    'Recall': recall,
    'F1-score': f1,
    'Support': support
})

print(metrics_df)

# Plot heatmap of precision, recall, F1
plt.figure(figsize=(8, len(all_labels)*0.5+2))
sns.heatmap(metrics_df.set_index('Label').drop(columns='Support'),
            annot=True, fmt=".2f", cmap='YlGnBu_r')
plt.title('Per-Label Classification Metrics')
plt.tight_layout()
plt.show()
plt.savefig('classification_metrics_summary.png')