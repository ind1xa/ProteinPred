from torch.utils.data import Dataset
import torch
import pickle
from pathlib import Path
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

class ProteinDataset(Dataset):
    def __init__(self, file_paths, label_type="combined_cogs", max_len=1024):
        self.paths = file_paths
        self.label_type = label_type
        self.max_len = max_len
        file = Path("/lustre/group/NR-2025-03-003/Project/Encodings/mlb_all.pkl")
        with open(file, "rb") as f:
            mlb = pickle.load(f)
        self.mlb = mlb
        self.label_names = mlb.classes_

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        while True:
            with open(self.paths[idx], "rb") as f:
                data = pickle.load(f)

            seq = data["seq_embedding"]
            L = seq.shape[0]
            if L > self.max_len:
                seq = seq[:self.max_len]
            else:
                pad_len = self.max_len - L
                seq = np.pad(seq, ((0, pad_len), (0, 0)), mode="constant")

            x = torch.tensor(seq, dtype=torch.float32)  # (max_len, 1024)
            y = data[self.label_type].copy()            # e.g., "combined_cogs"
            data.pop("artificial_cogs", None)
            data.pop("cogs", None)

            ignore_labels = {"X", "S"}
            ignore_indices = [i for i, label in enumerate(self.label_names) if label in ignore_labels]
            y[ignore_indices] = 0

            if y.sum() == 0:
                idx = (idx + 1) % len(self)  # move to next sample
                continue  # try again

            y = torch.tensor(y, dtype=torch.float32)

            return {"x": x, "y": y}

            # return {
            #     "x": torch.tensor(seq, dtype=torch.float32),  # (max_len, 1024)
            #     "y": torch.tensor(data[self.label_type], dtype=torch.float32)
            # }


class SimpleProteinClassifier(nn.Module):
    def __init__(self, input_dim=1024, output_dim=21):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):  # x: (B, L, 1024)
        pooled = x.mean(dim=1)  # mean pool over sequence length
        return self.classifier(pooled)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

all_paths = sorted(list(Path("/lustre/group/NR-2025-03-003/Project/Final_Borr_DB").glob("*.pkl")))

train_paths, val_paths = train_test_split(all_paths, test_size=0.2, random_state=42)

with open("/lustre/group/NR-2025-03-003/Project/MLP/train_paths.pkl", "wb") as f:
    pickle.dump(train_paths, f)
with open("/lustre/group/NR-2025-03-003/Project/MLP/val_paths.pkl", "wb") as f:
    pickle.dump(val_paths, f)

train_dataset = ProteinDataset(train_paths)
val_dataset = ProteinDataset(val_paths)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

# dataset = ProteinDataset("/lustre/group/NR-2025-03-003/Project/Final_Borr_DB", label_type="combined_cogs")
# loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = SimpleProteinClassifier(input_dim=1024, output_dim=len(train_dataset[0]["y"])).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()  # for multi-label classification

for epoch in range(3):
    model.train()
    total_loss = 0
    for batch in train_loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)

        logits = model(x)
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}: Loss = {total_loss / len(train_loader):.4f}")

torch.save(model.state_dict(), "/lustre/group/NR-2025-03-003/Project/MLP/protein_model.pt")
# model.load_state_dict(torch.load("/lustre/group/NR-2025-03-003/Project/MLP/protein_model.pt"))
model.eval()
val_loss = 0
y_true = []
y_pred = []

with torch.no_grad():
    for batch in val_loader:
        x = batch["x"].to(device)
        y = batch["y"].cpu().numpy()
        logits = model(x).cpu().numpy()
        preds = (logits > 0).astype(int)

        y_true.extend(y)
        y_pred.extend(preds)

# y_true = np.concatenate(y_true)
# y_pred = np.concatenate(y_pred)

decoded_true = val_dataset.mlb.inverse_transform(np.array(y_true))
decoded_pred = val_dataset.mlb.inverse_transform(np.array(y_pred))

print("Val F1 (macro):", f1_score(y_true, y_pred, average="macro"))
print("Val F1 (micro):", f1_score(y_true, y_pred, average="micro"))

for i in range(len(decoded_pred)):
    print(f"True: {decoded_true[i]}  |  Pred: {decoded_pred[i]}")

