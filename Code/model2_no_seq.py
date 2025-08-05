from torch.utils.data import Dataset
import torch
import pickle
from pathlib import Path
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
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

            energy = torch.tensor([data["aa_energy_avg"]], dtype=torch.float32)
            desc = torch.tensor(data["description"], dtype=torch.float32)
            cog_calculated = torch.tensor([float(data["cog_calculated"])], dtype=torch.float32)

            y = data[self.label_type].copy()
            y = torch.tensor(y, dtype=torch.float32)

            return {
                "seq_embedding": seq,
                "energy": energy,
                "description": desc,
                "cog_calculated": cog_calculated,
                "labels": y
            }


class MultiInputProteinClassifier(nn.Module):
    def __init__(self, seq_emb_dim=1024, energy_dim=1, desc_dim=512, cog_calc_dim=1, output_dim=21):
        super().__init__()

        self.seq_branch = nn.Linear(seq_emb_dim, 512)
        self.energy_branch = nn.Linear(energy_dim, 16)
        self.desc_branch = nn.Linear(desc_dim, 128)
        self.cog_calc_branch = nn.Linear(cog_calc_dim, 8)

        combined_dim = 512 + 16 + 128 + 8
        self.final = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, seq_emb, energy, desc, cog_calc):
        seq_out = torch.relu(self.seq_branch(seq_emb.mean(dim=1)))
        energy_out = torch.relu(self.energy_branch(energy))
        desc_out = torch.relu(self.desc_branch(desc))
        cog_calc_out = torch.relu(self.cog_calc_branch(cog_calc))

        combined = torch.cat([seq_out, energy_out, desc_out, cog_calc_out], dim=1)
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

all_paths = sorted(list(Path("/lustre/group/NR-2025-03-003/Project/Final_Borr_DB").glob("*.pkl")))

train_paths, val_paths, skipped_paths = split_paths_by_label(all_paths)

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
        energy = batch["energy"].to(device)
        desc = batch["description"].to(device)
        cog_calc = batch["cog_calculated"].to(device)
        y = batch["labels"].to(device)

        logits = model(seq_emb, energy, desc, cog_calc)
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
        energy = batch["energy"].to(device)
        desc = batch["description"].to(device)
        cog_calc = batch["cog_calculated"].to(device)
        y = batch["labels"].cpu().numpy()

        logits = model(seq_emb, energy, desc, cog_calc).cpu().numpy()

        probs = 1 / (1 + np.exp(-logits))

        max_probs = probs.max(axis=1)
        unknown_threshold = 0.5
        unknown_mask = max_probs < unknown_threshold

        preds = (probs > 0.5).astype(int)

        x_index = np.where(np.array(val_dataset.label_names) == "X")[0]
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
