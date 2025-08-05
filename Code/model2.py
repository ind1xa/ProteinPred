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


class ProteinDataset(Dataset):
    def __init__(self, file_paths, label_type="combined_cogs", max_len=1024):
        self.paths = file_paths
        self.label_type = label_type
        file = Path("/lustre/group/NR-2025-03-003/Project/Encodings_Borr/mlb_all.pkl")
        with open(file, "rb") as f:
            mlb = pickle.load(f)
        self.mlb = mlb
        self.label_names = mlb.classes_
        self.max_len = max_len

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        while True:
            with open(self.paths[idx], "rb") as f:
                data = pickle.load(f)

            seq = torch.tensor(data["seq_embedding"], dtype=torch.float32)
            L = seq.shape[0]
            if L > self.max_len:
                seq = seq[:self.max_len]
            else:
                pad_len = self.max_len - L
                seq = np.pad(seq, ((0, pad_len), (0, 0)), mode="constant")
                seq = torch.tensor(seq, dtype=torch.float32)
            aa_freq = torch.tensor(data["aa_freq"], dtype=torch.float32).view(-1)
            energy = torch.tensor([data["aa_energy_avg"]], dtype=torch.float32)
            kmer2 = torch.tensor(data["kmer_2mer"], dtype=torch.float32)
            kmer3 = torch.tensor(data["kmer_3mer"], dtype=torch.float32)
            desc = torch.tensor(data["description"], dtype=torch.float32)
            cog_calculated = torch.tensor([float(data["cog_calculated"])], dtype=torch.float32)

            y = data[self.label_type].copy()

            y = torch.tensor(y, dtype=torch.float32)

            return {
                "seq_embedding": seq,
                "aa_freq": aa_freq,
                "energy": energy,
                "kmer_2mer": kmer2,
                "kmer_3mer": kmer3,
                "description": desc,
                "cog_calculated": cog_calculated,
                "labels": y
            }
    


class MultiInputProteinClassifier(nn.Module):
    def __init__(self, seq_emb_dim=1024, aa_freq_dim=20, energy_dim=1, 
                kmer2_dim=400, kmer3_dim=8000, desc_dim=512, cog_calc_dim=1, output_dim=21): #
        super().__init__()

        self.seq_branch = nn.Linear(seq_emb_dim, 512)
        self.aa_branch = nn.Linear(aa_freq_dim, 64)
        self.energy_branch = nn.Linear(energy_dim, 16)
        self.kmer2_branch = nn.Linear(kmer2_dim, 128)
        self.kmer3_branch = nn.Linear(kmer3_dim, 256)
        self.desc_branch = nn.Linear(desc_dim, 128)
        self.cog_calc_branch = nn.Linear(cog_calc_dim, 8)

        combined_dim = 512 + 64 + 16 + 128 + 256 + 128 + 8 # 
        self.final = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, seq_emb, aa_freq, energy, kmer2, kmer3, desc, cog_calc): #
        seq_out = torch.relu(self.seq_branch(seq_emb.mean(dim=1)))
        aa_out = torch.relu(self.aa_branch(aa_freq))
        energy_out = torch.relu(self.energy_branch(energy))
        kmer2_out = torch.relu(self.kmer2_branch(kmer2))
        kmer3_out = torch.relu(self.kmer3_branch(kmer3))
        desc_out = torch.relu(self.desc_branch(desc))
        cog_calc_out = torch.relu(self.cog_calc_branch(cog_calc))

        combined = torch.cat([seq_out, aa_out, energy_out, kmer2_out, kmer3_out, desc_out, cog_calc_out], dim=1) #
        return self.final(combined)
    

def split_paths_by_label(all_paths, label_type="combined_cogs", test_size=0.12, ignore_labels={"X", "S"}):
    mlb_path = Path("/lustre/group/NR-2025-03-003/Project/Encodings_Borr/mlb_all.pkl")
    with open(mlb_path, "rb") as f:
        mlb = pickle.load(f)
    label_names = mlb.classes_
    ignore_indices = [i for i, label in enumerate(label_names) if label in ignore_labels]

    train_candidats, val_paths = train_test_split(all_paths, test_size=test_size, random_state=42)

    train_paths = []
    skipped_paths = []

    for path in train_candidats:
        with open(path, "rb") as f:
            data = pickle.load(f)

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

all_paths = sorted(list(Path("/lustre/group/NR-2025-03-003/Project/Final_Borr_DB_2").glob("*.pkl")))

train_paths, val_paths, skipped_paths = split_paths_by_label(all_paths)

print("ASSERT")
print(len(set(train_paths).intersection(set(val_paths))))

exit()


with open("/lustre/group/NR-2025-03-003/Project/MODEL2/train_paths.pkl", "wb") as f:
    pickle.dump(train_paths, f)
with open("/lustre/group/NR-2025-03-003/Project/MODEL2/val_paths.pkl", "wb") as f:
    pickle.dump(val_paths, f)

train_dataset = ProteinDataset(train_paths)
val_dataset = ProteinDataset(val_paths)

print(f"Training dataset size: {len(train_dataset)}")
print(f"Validation dataset size: {len(val_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

model = MultiInputProteinClassifier(output_dim=len(train_dataset[0]["labels"])).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()

for epoch in range(3):
    model.train()
    total_loss = 0
    for batch in train_loader:
        seq_emb = batch["seq_embedding"].to(device)
        aa_freq = batch["aa_freq"].to(device)
        energy = batch["energy"].to(device)
        kmer2 = batch["kmer_2mer"].to(device)
        kmer3 = batch["kmer_3mer"].to(device)
        desc = batch["description"].to(device)
        cog_calc = batch["cog_calculated"].to(device)
        y = batch["labels"].to(device)

        logits = model(seq_emb, aa_freq, energy, kmer2, kmer3, desc, cog_calc) #
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

torch.save(model.state_dict(), "/lustre/group/NR-2025-03-003/Project/MODEL2/protein_model.pt")

model.eval()
val_loss = 0
y_true = []
y_pred = []

with torch.no_grad():
    for batch in val_loader:
        seq_emb = batch["seq_embedding"].to(device)
        aa_freq = batch["aa_freq"].to(device)
        energy = batch["energy"].to(device)
        kmer2 = batch["kmer_2mer"].to(device)
        kmer3 = batch["kmer_3mer"].to(device)
        desc = batch["description"].to(device)
        cog_calc = batch["cog_calculated"].to(device)
        y = batch["labels"].cpu().numpy()

        logits = model(seq_emb, aa_freq, energy, kmer2, kmer3, desc, cog_calc).cpu().numpy() #
        # preds = (logits > 0).astype(int)


        # Convert logits to probabilities
        probs = 1 / (1 + np.exp(-logits))  # sigmoid manually since already numpy

        # Max prob per sample
        max_probs = probs.max(axis=1)

        unknown_threshold = 0.5
        unknown_mask = max_probs < unknown_threshold

        preds = (probs > 0.5).astype(int)

        # Set 'X' label if present, or zero otherwise
        x_index = np.where(np.array(val_dataset.label_names) == "S")[0]
        if len(x_index) > 0:
            x_index = x_index[0]
            preds[unknown_mask, :] = 0
            preds[unknown_mask, x_index] = 1
        else:
            preds[unknown_mask, :] = 0

        y_true.extend(y)
        y_pred.extend(preds)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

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