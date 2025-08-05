import torch
from torch.utils.data import DataLoader
import pickle
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, classification_report
from torch.utils.data import Dataset
import torch.nn as nn
from sklearn.model_selection import train_test_split
from scipy.special import expit


class ProteinDataset(Dataset):
    def __init__(self, file_paths, label_type="combined_cogs"):
        self.paths = file_paths
        self.label_type = label_type
        file = Path("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs_2.pkl")
        with open(file, "rb") as f:
            mlb = pickle.load(f)
        self.mlb = mlb
        self.label_names = mlb.classes_

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        while True:
            try:
                with open(self.paths[idx], "rb") as f:
                    data = pickle.load(f)
            except EOFError:
                print(f"Skipping empty or corrupted file")
                return self.__getitem__((idx + 1) % len(self.paths))
                

            energy = torch.tensor([data["aa_energy_avg"]], dtype=torch.float32)
            kmer1 = torch.tensor(data["1mer"], dtype=torch.float32)
            kmer2 = torch.tensor(data["2mer"], dtype=torch.float32)
            kmer3 = torch.tensor(data["3mer"], dtype=torch.float32)
            cost1mer_tot = torch.tensor(data["1mer_cost_tot"], dtype=torch.float32)
            cost2mer_tot = torch.tensor(data["2mer_cost_tot"], dtype=torch.float32)
            cost3mer_tot = torch.tensor(data["3mer_cost_tot"], dtype=torch.float32)
            cost2mer_avg = torch.tensor(data["2mer_cost_avg"], dtype=torch.float32)
            cost3mer_avg = torch.tensor(data["3mer_cost_avg"], dtype=torch.float32)
            cost1mer_dist = torch.tensor(data["1mer_cost_distribution"], dtype=torch.float32)
            cost2mer_dist = torch.tensor(data["2mer_cost_distribution"], dtype=torch.float32)
            cost3mer_dist = torch.tensor(data["3mer_cost_distribution"], dtype=torch.float32)
            desc = torch.tensor(data["description"], dtype=torch.float32)
            cog_calculated = torch.tensor([float(data["cog_calculated"])], dtype=torch.float32)

            y = data[self.label_type].copy()

            y = torch.tensor(y, dtype=torch.float32)

            return {
                "energy": energy,
                "kmer_1mer": kmer1,
                "kmer_2mer": kmer2,
                "kmer_3mer": kmer3,
                "cost_1tot": cost1mer_tot,
                "cost_2tot": cost2mer_tot,
                "cost_3tot": cost3mer_tot,
                "cost_2avg": cost2mer_avg,
                "cost_3avg": cost3mer_avg,
                "cost_1dist": cost1mer_dist,
                "cost_2dist": cost2mer_dist,
                "cost_3dist": cost3mer_dist,
                "description": desc,
                "cog_calculated": cog_calculated,
                "labels": y
            }
    


class MultiInputProteinClassifier(nn.Module):
    def __init__(self, energy_dim=1, 
                 kmer1_dim=20, kmer2_dim=400, kmer3_dim=8000, 
                 cost1tot_dim=20, cost2tot_dim=400, cost3tot_dim=8000, 
                 cost2avg_dim=400, cost3avg_dim=8000, 
                 cost1dist_dim=20, cost2dist_dim=20, cost3dist_dim=20,
                 desc_dim=512, cog_calc_dim=1, output_dim=25): #
        super().__init__()

        self.energy_branch = nn.Linear(energy_dim, 16)
        self.kmer1_branch = nn.Linear(kmer1_dim, 64)
        self.kmer2_branch = nn.Linear(kmer2_dim, 96)
        self.kmer3_branch = nn.Linear(kmer3_dim, 192)
        self.cost1tot_branch = nn.Linear(cost1tot_dim, 64)
        self.cost2tot_branch = nn.Linear(cost2tot_dim, 96)
        self.cost3tot_branch = nn.Linear(cost3tot_dim, 192)
        self.cost2avg_branch = nn.Linear(cost2avg_dim, 96)
        self.cost3avg_branch = nn.Linear(cost3avg_dim, 192)
        self.cost1dist_branch = nn.Linear(cost1dist_dim, 64)
        self.cost2dist_branch = nn.Linear(cost2dist_dim, 64)
        self.cost3dist_branch = nn.Linear(cost3dist_dim, 64)
        self.desc_branch = nn.Linear(desc_dim, 96)
        self.cog_calc_branch = nn.Linear(cog_calc_dim, 8)

        combined_dim = (16 + 64 + 96 + 192 + 64 + 96 + 192 +
                        96 + 192 + 64*3 + 96 + 8)

        # self.energy_branch = nn.Linear(energy_dim, 16)
        # self.kmer1_branch = nn.Linear(kmer1_dim, 64)
        # self.kmer2_branch = nn.Linear(kmer2_dim, 128)
        # self.kmer3_branch = nn.Linear(kmer3_dim, 256)
        # self.cost1tot_branch = nn.Linear(cost1tot_dim, 64)
        # self.cost2tot_branch = nn.Linear(cost2tot_dim, 128)
        # self.cost3tot_branch = nn.Linear(cost3tot_dim, 256)
        # self.cost2avg_branch = nn.Linear(cost2avg_dim, 128)
        # self.cost3avg_branch = nn.Linear(cost3avg_dim, 256)
        # self.cost1dist_branch = nn.Linear(cost1dist_dim, 64)
        # self.cost2dist_branch = nn.Linear(cost2dist_dim, 64)
        # self.cost3dist_branch = nn.Linear(cost3dist_dim, 64)
        # self.desc_branch = nn.Linear(desc_dim, 128)
        # self.cog_calc_branch = nn.Linear(cog_calc_dim, 8)

        # combined_dim = 16 + 64 + 128 + 256 + 64 + 128 + 256 + 128 + 256 + 64 + 64 + 64 + 128 + 8
        self.final = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, energy, kmer1, kmer2, kmer3, 
    cost1mer_tot, cost2mer_tot, cost3mer_tot, 
    cost2mer_avg, cost3mer_avg,  
    cost1dist, cost2dist, cost3dist, 
    desc, cog_calc): #
        energy_out = torch.relu(self.energy_branch(energy))
        kmer1_out = torch.relu(self.kmer1_branch(kmer1))
        kmer2_out = torch.relu(self.kmer2_branch(kmer2))
        kmer3_out = torch.relu(self.kmer3_branch(kmer3))
        cost1tot_out = torch.relu(self.cost1tot_branch(cost1mer_tot))
        cost2tot_out = torch.relu(self.cost2tot_branch(cost2mer_tot))
        cost3tot_out = torch.relu(self.cost3tot_branch(cost3mer_tot))
        cost2avg_out = torch.relu(self.cost2avg_branch(cost2mer_avg))
        cost3avg_out = torch.relu(self.cost3avg_branch(cost3mer_avg))
        cost1dist_out = torch.relu(self.cost1dist_branch(cost1dist))
        cost2dist_out = torch.relu(self.cost2dist_branch(cost2dist))
        cost3dist_out = torch.relu(self.cost3dist_branch(cost3dist))
        desc_out = torch.relu(self.desc_branch(desc))
        cog_calc_out = torch.relu(self.cog_calc_branch(cog_calc))

        combined = torch.cat([energy_out, kmer1_out, kmer2_out, kmer3_out,
        cost1tot_out, cost2tot_out, cost3tot_out, 
        cost2avg_out, cost3avg_out, 
        cost1dist_out, cost2dist_out, cost3dist_out, 
        desc_out, cog_calc_out], dim=1) #
        return self.final(combined)
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("/lustre/group/NR-2025-03-003/Project/MODEL2_all/val_paths_3_fix_labels.pkl", "rb") as f:
        val_paths = pickle.load(f)

val_dataset = ProteinDataset(val_paths)
val_loader = DataLoader(val_dataset, batch_size=32)

model = MultiInputProteinClassifier(output_dim=len(val_dataset[0]["labels"])).to(device)
checkpoint = torch.load("/lustre/group/NR-2025-03-003/Project/MODEL2_all/protein_model_3_fix_labels.pt")
# Usually the model weights are under 'model_state_dict' or 'state_dict'
if 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
elif 'state_dict' in checkpoint:
    state_dict = checkpoint['state_dict']
else:
    state_dict = checkpoint  # if saved checkpoint is just the state dict

new_state_dict = {}
for k, v in state_dict.items():
    if k.startswith('module.'):
        new_key = k[len('module.'):]
    else:
        new_key = k
    new_state_dict[new_key] = v

model.load_state_dict(new_state_dict)
model.eval()

val_loss = 0
y_true = []
y_pred = []
y_pred2 = []

with torch.no_grad():
    for batch in val_loader:
        energy = batch["energy"].to(device)
        kmer1 = batch["kmer_1mer"].to(device)
        kmer2 = batch["kmer_2mer"].to(device)
        kmer3 = batch["kmer_3mer"].to(device)
        # kmer4 = batch["kmer_4mer"].to(device)
        cost1_tot = batch["cost_1tot"].to(device)
        cost2_tot = batch["cost_2tot"].to(device)
        cost3_tot = batch["cost_3tot"].to(device)
        # cost4_tot = batch["cost_4tot"].to(device)
        cost2_avg = batch["cost_2avg"].to(device)
        cost3_avg = batch["cost_3avg"].to(device)
        # cost4_avg = batch["cost_4avg"].to(device)
        cost1_dist = batch["cost_1dist"].to(device)
        cost2_dist = batch["cost_2dist"].to(device)
        cost3_dist = batch["cost_3dist"].to(device)
        # cost4_dist = batch["cost_4dist"].to(device)
        # two_mer_dist_triangle = batch["two_mer_dist_triangle"].to(device)
        # two_mer_dist_triangle_norm = batch["two_mer_dist_triangle_norm"].to(device)
        desc = batch["description"].to(device)
        cog_calc = batch["cog_calculated"].to(device)
        y = batch["labels"].cpu().numpy()

        logits = model(energy, kmer1, kmer2, kmer3, #kmer4,
        cost1_tot, cost2_tot, cost3_tot, #cost4_tot,
        cost2_avg, cost3_avg, #cost4_avg,
        cost1_dist, cost2_dist, cost3_dist, #cost4_dist,
        # two_mer_dist_triangle, two_mer_dist_triangle_norm,
        desc, cog_calc).cpu().numpy() #
        # preds = (logits > 0).astype(int)

        # convert logits to probabilities
        # probs = 1 / (1 + np.exp(-logits))  # sigmoid manually since already numpy
        probs = expit(logits)   #better sigmoid, no overflow

        unknown_threshold = 0.8
        preds = (probs > unknown_threshold).astype(int)
        preds2 = probs

        unknown_mask = preds.sum(axis=1) == 0
        x_index = np.where(np.array(val_dataset.label_names) == "S")[0]
        x_index = x_index[0]
        preds[unknown_mask, x_index] = 1

        y_true.extend(y)
        y_pred.extend(preds)
        y_pred2.extend(preds2)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_pred2 = np.array(y_pred2)

def is_partial_match(yt, yp):
    if np.sum(yt) == 2 and np.sum(yp) == 2:
        return np.any(np.logical_and(yt, yp))
    if np.sum(yt) >= 3 and np.sum(np.logical_and(yt, yp)) >= 2:
        return True
    return False

def custom_eval_metric(y_true, y_pred, classes):
    num_classes = len(classes)
    conf_matrix = np.zeros((num_classes, num_classes))

    for yt, yp in zip(y_true, y_pred):
        if np.array_equal(yt, yp):
            conf_matrix[yt, yp] += 1  # exact match
        elif is_partial_match(yt, yp):
            conf_matrix[yt, yp] += 0.5  # partial match
        else:
            conf_matrix[yt, yp] += 0  # wrong

    metrics = {}
    total_TP = total_FP = total_FN = 0

    for cls in classes:
        TP = conf_matrix[cls, cls]
        FP = conf_matrix[:, cls].sum() - TP
        FN = conf_matrix[cls, :].sum() - TP

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[cls] = {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

        total_TP += TP
        total_FP += FP
        total_FN += FN

    # Macro average (mean of per-class metrics)
    macro_precision = np.mean([v['precision'] for v in metrics.values()])
    macro_recall = np.mean([v['recall'] for v in metrics.values()])
    macro_f1 = np.mean([v['f1'] for v in metrics.values()])

    # Micro average (aggregate all TPs, FPs, FNs first)
    micro_precision = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0.0
    micro_recall = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0.0
    micro_f1 = (2 * micro_precision * micro_recall) / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0

    metrics['macro'] = {
        'precision': macro_precision,
        'recall': macro_recall,
        'f1': macro_f1
    }

    metrics['micro'] = {
        'precision': micro_precision,
        'recall': micro_recall,
        'f1': micro_f1
    }

    rows = []
    support = {cls: y_true.count(cls) for cls in classes}

    for cls in classes:
        row = {
            'precision': metrics[cls]['precision'],
            'recall': metrics[cls]['recall'],
            'f1-score': metrics[cls]['f1'],
            'support': support[cls]
        }
        rows.append(pd.Series(row, name=str(cls)))

    total_support = sum(support.values())
    for avg_type in ['micro', 'macro']:
        row = {
            'precision': metrics[avg_type]['precision'],
            'recall': metrics[avg_type]['recall'],
            'f1-score': metrics[avg_type]['f1'],
            'support': total_support
        }
        rows.append(pd.Series(row, name=f'{avg_type} avg'))

    df = pd.DataFrame(rows)
    print(df.round(2))
    return df['f1-score'][-2]

# print("Macro F1:", f1_score(y_true, y_pred, average="macro"))
# print("Micro F1:", f1_score(y_true, y_pred, average="micro"))

# print(classification_report(y_true, y_pred, target_names=val_dataset.label_names))

custom_eval_metric(y_true, y_pred, val_dataset.label_names)

print(f"True      Pred")
for i in range(len(y_true)):
    true_indices = np.where(y_true[i] == 1)[0]
    pred_indices = np.where(y_pred[i] == 1)[0]

    feature = val_dataset.paths[i]

    true_labels = [val_dataset.label_names[j] for j in true_indices]
    pred_labels = [val_dataset.label_names[j] for j in pred_indices]

    print(f"Instance {feature}")
    print(f"{true_labels}      {pred_labels}")

thresholds = np.linspace(0.1, 0.9, 18)  # Test thresholds from 0.1 to 0.9
best_score = 0
best_threshold = 0

def evaluate_with_threshold(y_true, probs, threshold):
    preds = (probs > threshold).astype(int)

    unknown_mask = preds.sum(axis=1) == 0
    x_index = np.where(np.array(val_dataset.label_names) == "S")[0]
    x_index = x_index[0]
    preds[unknown_mask, x_index] = 1
    
    score = custom_eval_metric(y_true, preds, val_dataset.label_names)

    print(f"Threshold: {threshold:.2f}")
    print(f"Micro F1: {score:.4f}")
    return score

for threshold in thresholds:
    score = evaluate_with_threshold(y_true, y_pred2, threshold)
    print(f"Threshold: {threshold:.2f}, F1 score: {score:.4f}")
    
    if score > best_score:
        best_score = score
        best_threshold = threshold

print(f"Best Threshold: {best_threshold:.2f} with F1 score: {best_score:.4f}")
