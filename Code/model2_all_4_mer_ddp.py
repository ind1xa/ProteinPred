import os
import pickle
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from scipy.special import expit

import torch
import torch.nn as nn
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP


# -------- Dataset class -------- #
class ProteinDataset(Dataset):
    def __init__(self, file_paths, label_type="combined_cogs"):
        self.paths = file_paths
        self.label_type = label_type
        with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs_2.pkl", "rb") as f:
            self.mlb = pickle.load(f)
        self.label_names = self.mlb.classes_

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with open(self.paths[idx], "rb") as f:
            data = pickle.load(f)

        features = {
            "energy": torch.tensor([data["aa_energy_avg"]], dtype=torch.float32),
            "kmer_1mer": torch.tensor(data["1mer"], dtype=torch.float32),
            "kmer_2mer": torch.tensor(data["2mer"], dtype=torch.float32),
            "kmer_3mer": torch.tensor(data["3mer"], dtype=torch.float32),
            "kmer_4mer": torch.tensor(data["4mer"], dtype=torch.float32),
            "cost_1tot": torch.tensor(data["1mer_cost_tot"], dtype=torch.float32),
            "cost_2tot": torch.tensor(data["2mer_cost_tot"], dtype=torch.float32),
            "cost_3tot": torch.tensor(data["3mer_cost_tot"], dtype=torch.float32),
            "cost_4tot": torch.tensor(data["4mer_cost_tot"], dtype=torch.float32),
            "cost_2avg": torch.tensor(data["2mer_cost_avg"], dtype=torch.float32),
            "cost_3avg": torch.tensor(data["3mer_cost_avg"], dtype=torch.float32),
            "cost_4avg": torch.tensor(data["4mer_cost_avg"], dtype=torch.float32),
            "cost_1dist": torch.tensor(data["1mer_cost_distribution"], dtype=torch.float32),
            "cost_2dist": torch.tensor(data["2mer_cost_distribution"], dtype=torch.float32),
            "cost_3dist": torch.tensor(data["3mer_cost_distribution"], dtype=torch.float32),
            "cost_4dist": torch.tensor(data["4mer_cost_distribution"], dtype=torch.float32),
            "two_mer_dist_triangle": torch.tensor(data["two_mer_dist_triangle"], dtype=torch.float32),
            "two_mer_dist_triangle_norm": torch.tensor(data["two_mer_dist_triangle_norm"], dtype=torch.float32),
            "description": torch.tensor(data["description"], dtype=torch.float32),
            "cog_calculated": torch.tensor([float(data["cog_calculated"])], dtype=torch.float32),
            "labels": torch.tensor(data[self.label_type], dtype=torch.float32)
        }
        return features


# -------- Model -------- #
class MultiInputProteinClassifier(nn.Module):
    def __init__(self, output_dim):
        super().__init__()

        def fc(in_f, out_f): return nn.Linear(in_f, out_f)

        self.energy_branch = fc(1, 16)
        self.kmer1_branch = fc(20, 64)
        self.kmer2_branch = fc(400, 96)
        self.kmer3_branch = fc(8000, 192)
        self.kmer4_branch = fc(160000, 512)
        self.cost1tot_branch = fc(20, 64)
        self.cost2tot_branch = fc(400, 96)
        self.cost3tot_branch = fc(8000, 192)
        self.cost4tot_branch = fc(160000, 512)
        self.cost2avg_branch = fc(400, 96)
        self.cost3avg_branch = fc(8000, 192)
        self.cost4avg_branch = fc(160000, 512)
        self.cost1dist_branch = fc(20, 64)
        self.cost2dist_branch = fc(20, 64)
        self.cost3dist_branch = fc(20, 64)
        self.cost4dist_branch = fc(20, 64)
        self.two_mer_dist_tr_branch = fc(80200, 256)
        self.two_mer_dist_tr_norm_branch = fc(80200, 256)
        self.desc_branch = fc(512, 96)
        self.cog_calc_branch = fc(1, 8)

        combined_dim = (16 + 64 + 96 + 192 + 512 + 64 + 96 + 192 + 512 +
                        96 + 192 + 512 + 64 + 64 + 64 + 64 + 256 + 256 + 96 + 8)

        self.final = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, **x):
        relu = torch.relu
        f = lambda k: relu(getattr(self, f"{k}_branch")(x[k]))

        combined = torch.cat([f(k) for k in x if k != "labels"], dim=1)
        return self.final(combined)


# -------- Split function -------- #
def split_paths_by_label(all_paths, label_type="combined_cogs", test_size=0.16, ignore_labels={"S"}):
    with open("/lustre/group/NR-2025-03-003/Project/Encodings_all/mlb_cogs_2.pkl", "rb") as f:
        mlb = pickle.load(f)
    label_names = mlb.classes_
    ignore_indices = [i for i, label in enumerate(label_names) if label in ignore_labels]

    train_candidates, val_paths = train_test_split(all_paths, test_size=test_size, random_state=113)
    train_paths, skipped_paths = [], []

    for path in train_candidates:
        with open(path, "rb") as f:
            data = pickle.load(f)
        y = np.array(data[label_type])
        y[ignore_indices] = 0
        (train_paths if y.sum() else skipped_paths).append(path)

    print(f"Training samples: {len(train_paths)} / Validation samples: {len(val_paths)} / Skipped: {len(skipped_paths)}")
    return train_paths, val_paths


# -------- Main DDP function -------- #
def ddp_train(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    all_paths = sorted(Path("/lustre/group/NR-2025-03-003/Project/Final_DB_all_2025_3").glob("*.pkl"))
    train_paths, val_paths = split_paths_by_label(all_paths)

    train_set = ProteinDataset(train_paths)
    val_set = ProteinDataset(val_paths)

    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_set, batch_size=32, sampler=train_sampler)
    val_loader = DataLoader(val_set, batch_size=32)

    model = MultiInputProteinClassifier(output_dim=len(train_set[0]["labels"])).to(rank)
    model = DDP(model, device_ids=[rank])

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(3):
        model.train()
        train_sampler.set_epoch(epoch)
        total_loss = 0.0
        for batch in train_loader:
            inputs = {k: v.to(rank) for k, v in batch.items()}
            logits = model(**inputs)
            loss = loss_fn(logits, inputs["labels"])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if rank == 0:
            print(f"Epoch {epoch+1} | Loss: {total_loss / len(train_loader):.4f}")
            
    dist.barrier()  # sync all processes before validation

    if rank == 0:
        torch.save(model.module.state_dict(), "/lustre/group/NR-2025-03-003/Project/MODEL2_all/protein_model_4mer_gpu_ddp.pt")
        print("Model saved.")

        model.eval()
        val_loss = 0
        y_true, y_pred, y_pred2 = [], [], []

        with torch.no_grad():
            for batch in val_loader:
                inputs = {k: v.to(rank) for k, v in batch.items()}
                logits = model.module(**inputs).cpu().numpy()
                probs = expit(logits)

                unknown_threshold = 0.8
                preds = (probs > unknown_threshold).astype(int)

                unknown_mask = preds.sum(axis=1) == 0
                x_index = np.where(np.array(val_set.label_names) == "S")[0][0]
                preds[unknown_mask, x_index] = 1

                y_true.extend(inputs["labels"].cpu().numpy())
                y_pred.extend(preds)
                y_pred2.extend(probs)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_pred2 = np.array(y_pred2)

        print("Macro F1:", f1_score(y_true, y_pred, average="macro"))
        print("Micro F1:", f1_score(y_true, y_pred, average="micro"))
        print(classification_report(y_true, y_pred, target_names=val_set.label_names))

        print(f"True      Pred")
        for i in range(len(y_true)):
            true_indices = np.where(y_true[i] == 1)[0]
            pred_indices = np.where(y_pred[i] == 1)[0]

            feature = val_set.paths[i]
            true_labels = [val_set.label_names[j] for j in true_indices]
            pred_labels = [val_set.label_names[j] for j in pred_indices]

            print(f"Instance {feature}")
            print(f"{true_labels}      {pred_labels}")

        thresholds = np.linspace(0.1, 0.9, 18)
        best_score, best_threshold = 0, 0

        def evaluate_with_threshold(y_true, probs, threshold):
            preds = (probs > threshold).astype(int)
            unknown_mask = preds.sum(axis=1) == 0
            x_index = np.where(np.array(val_set.label_names) == "S")[0][0]
            preds[unknown_mask, x_index] = 1

            score = f1_score(y_true, preds, average="macro")
            print(f"Threshold: {threshold:.2f}")
            print(f"Macro F1: {score:.4f}")
            print(f"Micro F1: {f1_score(y_true, preds, average='micro'):.4f}")
            print(classification_report(y_true, preds, target_names=val_set.label_names))
            return score

        for threshold in thresholds:
            score = evaluate_with_threshold(y_true, y_pred2, threshold)
            print(f"Threshold: {threshold:.2f}, F1 score: {score:.4f}")
            if score > best_score:
                best_score = score
                best_threshold = threshold

        print(f"Best Threshold: {best_threshold:.2f} with F1 score: {best_score:.4f}")

    dist.destroy_process_group()


# -------- Launch DDP -------- #
if __name__ == "__main__":
    world_size = torch.cuda.device_count()
    mp.spawn(ddp_train, args=(world_size,), nprocs=world_size)
