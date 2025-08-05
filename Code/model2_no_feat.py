from torch.utils.data import Dataset
import torch
import pickle
from pathlib import Path
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
import torch
from sklearn.metrics import f1_score, classification_report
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
            # kmer1 = torch.tensor(data["1mer"], dtype=torch.float32)
            # kmer2 = torch.tensor(data["2mer"], dtype=torch.float32)
            # kmer3 = torch.tensor(data["3mer"], dtype=torch.float32)
            # similar_1mer = torch.tensor(data["1mer_similar_counts"], dtype=torch.float32)
            # similar_2mer = torch.tensor(data["2mer_similar_counts"], dtype=torch.float32)
            # similar_3mer = torch.tensor(data["3mer_similar_counts"], dtype=torch.float32)
            # kmer4 = torch.tensor(data["4mer"], dtype=torch.float32)
            cost1mer_tot = torch.tensor(data["1mer_cost_tot"], dtype=torch.float32)
            cost2mer_tot = torch.tensor(data["2mer_cost_tot"], dtype=torch.float32)
            cost3mer_tot = torch.tensor(data["3mer_cost_tot"], dtype=torch.float32)
            # cost4mer_tot = torch.tensor(data["4mer_cost_tot"], dtype=torch.float32)
            cost2mer_avg = torch.tensor(data["2mer_cost_avg"], dtype=torch.float32)
            cost3mer_avg = torch.tensor(data["3mer_cost_avg"], dtype=torch.float32)
            # cost4mer_avg = torch.tensor(data["4mer_cost_avg"], dtype=torch.float32)
            cost1mer_dist = torch.tensor(data["1mer_cost_distribution"], dtype=torch.float32)
            cost2mer_dist = torch.tensor(data["2mer_cost_distribution"], dtype=torch.float32)
            cost3mer_dist = torch.tensor(data["3mer_cost_distribution"], dtype=torch.float32)
            # cost4mer_dist = torch.tensor(data["4mer_cost_distribution"], dtype=torch.float32)
            two_mer_dist_triangle = torch.tensor(data["two_mer_dist_triangle"], dtype=torch.float32)
            # two_mer_dist_triangle_norm = torch.tensor(data["two_mer_dist_triangle_norm"], dtype=torch.float32)
            desc = torch.tensor(data["description"], dtype=torch.float32)
            cog_calculated = torch.tensor([float(data["cog_calculated"])], dtype=torch.float32)

            y = data[self.label_type].copy()

            y = torch.tensor(y, dtype=torch.float32)

            return {
                "energy": energy,
                # "kmer_1mer": kmer1,
                # "kmer_2mer": kmer2,
                # "kmer_3mer": kmer3,
                # "similar_1mer": similar_1mer,
                # "similar_2mer": similar_2mer,
                # "similar_3mer": similar_3mer,
                # "kmer_4mer": kmer4,
                "cost_1tot": cost1mer_tot,
                "cost_2tot": cost2mer_tot,
                "cost_3tot": cost3mer_tot,
                # "cost_4tot": cost4mer_tot,
                "cost_2avg": cost2mer_avg,
                "cost_3avg": cost3mer_avg,
                # "cost_4avg": cost4mer_avg,
                "cost_1dist": cost1mer_dist,
                "cost_2dist": cost2mer_dist,
                "cost_3dist": cost3mer_dist,
                # "cost_4dist": cost4mer_dist,
                "two_mer_dist_triangle": two_mer_dist_triangle,
                # "two_mer_dist_triangle_norm": two_mer_dist_triangle_norm,
                "description": desc,
                "cog_calculated": cog_calculated,
                "labels": y
            }
    


class MultiInputProteinClassifier(nn.Module):
    def __init__(self, energy_dim=1, 
                #  kmer1_dim=20, kmer2_dim=400, kmer3_dim=8000, kmer4_dim=160000,
                #  similar_1mer_dim=20, similar_2mer_dim=400, similar_3mer_dim=8000,
                 cost1tot_dim=20, cost2tot_dim=400, cost3tot_dim=8000, #cost4tot_dim=160000,
                 cost2avg_dim=400, cost3avg_dim=8000, #cost4avg_dim=160000,
                 cost1dist_dim=20, cost2dist_dim=20, cost3dist_dim=20, #cost4dist_dim=20,
                 two_mer_dist_tr_dim=80200, #two_mer_dist_tr_norm_dim=80200,
                 desc_dim=512, 
                 cog_calc_dim=1, output_dim=24): #
        super().__init__()

        self.energy_branch = nn.Linear(energy_dim, 16)
        # self.kmer1_branch = nn.Linear(kmer1_dim, 64)
        # self.kmer2_branch = nn.Linear(kmer2_dim, 96)
        # self.kmer3_branch = nn.Linear(kmer3_dim, 192)
        # self.kmer4_branch = nn.Linear(kmer4_dim, 256)
        # self.similar_1mer_branch = nn.Linear(similar_1mer_dim, 64)
        # self.similar_2mer_branch = nn.Linear(similar_2mer_dim, 96)
        # self.similar_3mer_branch = nn.Linear(similar_3mer_dim, 192)
        self.cost1tot_branch = nn.Linear(cost1tot_dim, 64)
        self.cost2tot_branch = nn.Linear(cost2tot_dim, 96)
        self.cost3tot_branch = nn.Linear(cost3tot_dim, 192)
        self.cost2avg_branch = nn.Linear(cost2avg_dim, 96)
        self.cost3avg_branch = nn.Linear(cost3avg_dim, 192)
        self.cost1dist_branch = nn.Linear(cost1dist_dim, 64)
        self.cost2dist_branch = nn.Linear(cost2dist_dim, 64)
        self.cost3dist_branch = nn.Linear(cost3dist_dim, 64)
        self.two_mer_dist_tr_branch = nn.Linear(two_mer_dist_tr_dim, 256)
        # self.two_mer_dist_tr_norm_branch = nn.Linear(two_mer_dist_tr_norm_dim, 256)
        self.desc_branch = nn.Linear(desc_dim, 96)
        self.cog_calc_branch = nn.Linear(cog_calc_dim, 8)

        combined_dim = (16 + 64 + 96 + 192 +# 64 + 96 + 192 + 64 + 96 + 192 +
                        + 96 + 192 + 64*3 
                        + 256 + 8 + 96) #+ 256

        self.final = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
        # self.final = nn.Sequential(
        #     nn.Linear(combined_dim, 1024),
        #     nn.ReLU(),
        #     nn.Dropout(0.4),
        #     nn.Linear(1024, 512),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, output_dim)
        # )

    def forward(self, energy, #kmer1, kmer2, kmer3, kmer4,
    # similar_1mer, similar_2mer, similar_3mer,
    cost1mer_tot, cost2mer_tot, cost3mer_tot, #cost4mer_tot,
    cost2mer_avg, cost3mer_avg, #cost4mer_avg,
    cost1dist, cost2dist, cost3dist, #cost4dist,
    two_mer_dist_triangle, #two_mer_dist_triangle_norm,
    desc, 
    cog_calc): #
        energy_out = torch.relu(self.energy_branch(energy))
        # kmer1_out = torch.relu(self.kmer1_branch(kmer1))
        # kmer2_out = torch.relu(self.kmer2_branch(kmer2))
        # kmer3_out = torch.relu(self.kmer3_branch(kmer3))
        # similar_1mer_out = torch.relu(self.similar_1mer_branch(similar_1mer))
        # similar_2mer_out = torch.relu(self.similar_2mer_branch(similar_2mer))
        # similar_3mer_out = torch.relu(self.similar_3mer_branch(similar_3mer))
        # kmer4_out = torch.relu(self.kmer4_branch(kmer4))
        cost1tot_out = torch.relu(self.cost1tot_branch(cost1mer_tot))
        cost2tot_out = torch.relu(self.cost2tot_branch(cost2mer_tot))
        cost3tot_out = torch.relu(self.cost3tot_branch(cost3mer_tot))
        # cost4tot_out = torch.relu(self.cost4tot_branch(cost4mer_tot))
        cost2avg_out = torch.relu(self.cost2avg_branch(cost2mer_avg))
        cost3avg_out = torch.relu(self.cost3avg_branch(cost3mer_avg))
        # cost4avg_out = torch.relu(self.cost4avg_branch(cost4mer_avg))
        cost1dist_out = torch.relu(self.cost1dist_branch(cost1dist))
        cost2dist_out = torch.relu(self.cost2dist_branch(cost2dist))
        cost3dist_out = torch.relu(self.cost3dist_branch(cost3dist))
        # cost4dist_out = torch.relu(self.cost4dist_branch(cost4dist))
        two_mer_dist_tr_out = torch.relu(self.two_mer_dist_tr_branch(two_mer_dist_triangle))
        # two_mer_dist_tr_norm_out = torch.relu(self.two_mer_dist_tr_norm_branch(two_mer_dist_triangle_norm))
        desc_out = torch.relu(self.desc_branch(desc))
        cog_calc_out = torch.relu(self.cog_calc_branch(cog_calc))

        combined = torch.cat([energy_out, #kmer1_out, kmer2_out, kmer3_out, kmer4_out,
        # similar_1mer_out, similar_2mer_out, similar_3mer_out,
        cost1tot_out, cost2tot_out, cost3tot_out, #cost4tot_out,
        cost2avg_out, cost3avg_out, #cost4avg_out,
        cost1dist_out, cost2dist_out, cost3dist_out, #cost4dist_out,
        two_mer_dist_tr_out, #two_mer_dist_tr_norm_out,
        desc_out, 
        cog_calc_out], dim=1) #
        return self.final(combined)
    

def split_paths_by_label(all_paths, label_type="combined_cogs", test_size=0.16, ignore_labels={"S"}):
    mlb_path = Path("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs_2.pkl")
    with open(mlb_path, "rb") as f:
        mlb = pickle.load(f)
    label_names = mlb.classes_
    ignore_indices = [i for i, label in enumerate(label_names) if label in ignore_labels]

    train_candidats, val_paths = train_test_split(all_paths, test_size=test_size, random_state=41)

    train_paths = []
    skipped_paths = []

    for path in train_candidats:
        with open(path, "rb") as f:
            try:
                data = pickle.load(f)
            except Exception as e:
                print(f"Error loading {path}: {e}")
                continue

        y = data[label_type].copy()
        y = np.array(y)
        y[ignore_indices] = 0

        if y.sum() == 0:
            skipped_paths.append(path)
        else:
            train_paths.append(path)

    print(f"Total usable samples: {len(train_paths) + len(val_paths)}")
    print(f"Training samples: {len(train_paths)}")
    print(f"Validation samples: {len(val_paths)}")
    print(f"Skipped samples: {len(skipped_paths)}")

    return train_paths, val_paths, skipped_paths


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# all_paths = sorted(list(Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_3").glob("*.pkl")))
all_paths_potential = sorted(list(Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_3").glob("*.pkl")))
borr_tx = set()
borr_file = Path("/lustre/group/NR-2025-03-003/Project/Data/taxIDs_Lactobacillales_new.txt")
with open(borr_file, "r") as f:
    f.readline()  # Skip header
    for line in f:
        tx = line.strip().split("\t")[0]
        borr_tx.add(tx)

all_paths = []
for path in all_paths_potential:
    name = path.name.split("/")[-1]
    tx = name.split("|")[3]
    if tx in borr_tx:
        all_paths.append(path)

train_paths, val_paths, skipped_paths = split_paths_by_label(all_paths)

with open("/lustre/group/NR-2025-03-003/Project/MODEL2_all/train_paths_add_blosum.pkl", "wb") as f:
    pickle.dump(train_paths, f)
with open("/lustre/group/NR-2025-03-003/Project/MODEL2_all/val_paths_add_blosum.pkl", "wb") as f:
    pickle.dump(val_paths, f)

train_dataset = ProteinDataset(train_paths)
val_dataset = ProteinDataset(val_paths)

print(f"Training dataset size: {len(train_dataset)}")
print(f"Validation dataset size: {len(val_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=128)

model = MultiInputProteinClassifier(output_dim=len(train_dataset[0]["labels"]))
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)
model = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()

for epoch in range(3):
    model.train()
    total_loss = 0
    for batch in train_loader:
        energy = batch["energy"].to(device)
        # kmer1 = batch["kmer_1mer"].to(device)
        # kmer2 = batch["kmer_2mer"].to(device)
        # kmer3 = batch["kmer_3mer"].to(device)
        # similar_1mer = batch["similar_1mer"].to(device)
        # similar_2mer = batch["similar_2mer"].to(device)
        # similar_3mer = batch["similar_3mer"].to(device)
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
        two_mer_dist_triangle = batch["two_mer_dist_triangle"].to(device)
        # two_mer_dist_triangle_norm = batch["two_mer_dist_triangle_norm"].to(device)
        desc = batch["description"].to(device)
        cog_calc = batch["cog_calculated"].to(device)
        y = batch["labels"].to(device)

        logits = model(energy, #kmer1, kmer2, kmer3, kmer4,
        # similar_1mer, similar_2mer, similar_3mer,
        cost1_tot, cost2_tot, cost3_tot, #cost4_tot,
        cost2_avg, cost3_avg, #cost4_avg,
        cost1_dist, cost2_dist, cost3_dist, #cost4_dist,
        two_mer_dist_triangle, #two_mer_dist_triangle_norm,
        desc,
        cog_calc) #
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

torch.save(model.state_dict(), "/lustre/group/NR-2025-03-003/Project/MODEL2_all/protein_model_add_blosum.pt")

model.eval()
val_loss = 0
y_true = []
y_pred = []
y_pred2 = []

with torch.no_grad():
    for batch in val_loader:
        energy = batch["energy"].to(device)
        # kmer1 = batch["kmer_1mer"].to(device)
        # kmer2 = batch["kmer_2mer"].to(device)
        # kmer3 = batch["kmer_3mer"].to(device)
        # similar_1mer = batch["similar_1mer"].to(device)
        # similar_2mer = batch["similar_2mer"].to(device)
        # similar_3mer = batch["similar_3mer"].to(device)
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
        two_mer_dist_triangle = batch["two_mer_dist_triangle"].to(device)
        # two_mer_dist_triangle_norm = batch["two_mer_dist_triangle_norm"].to(device)
        desc = batch["description"].to(device)
        cog_calc = batch["cog_calculated"].to(device)
        y = batch["labels"].cpu().numpy()

        logits = model(energy, #kmer1, kmer2, kmer3, kmer4,
        # similar_1mer, similar_2mer, similar_3mer,
        cost1_tot, cost2_tot, cost3_tot, #cost4_tot,
        cost2_avg, cost3_avg, #cost4_avg,
        cost1_dist, cost2_dist, cost3_dist, #cost4_dist,
        two_mer_dist_triangle, #two_mer_dist_triangle_norm,
        desc, 
        cog_calc).cpu().numpy() #
        # preds = (logits > 0).astype(int)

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

print("Macro F1:", f1_score(y_true, y_pred, average="macro"))
print("Micro F1:", f1_score(y_true, y_pred, average="micro"))

print(classification_report(y_true, y_pred, target_names=val_dataset.label_names))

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
    
    score = f1_score(y_true, preds, average="macro")

    print(f"Threshold: {threshold:.2f}")
    print(f"Macro F1: {score:.4f}")
    print(f"Micro F1: {f1_score(y_true, preds, average='micro'):.4f}")
    print(classification_report(y_true, preds, target_names=val_dataset.label_names))
    return score

for threshold in thresholds:
    score = evaluate_with_threshold(y_true, y_pred2, threshold)
    print(f"Threshold: {threshold:.2f}, F1 score: {score:.4f}")
    
    if score > best_score:
        best_score = score
        best_threshold = threshold

print(f"Best Threshold: {best_threshold:.2f} with F1 score: {best_score:.4f}")