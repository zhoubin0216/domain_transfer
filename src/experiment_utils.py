from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "Dataset"
SPLIT_DIR = ROOT / "outputs" / "splits"


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_split_json(domain: str, seed: int = 42):
    split_path = SPLIT_DIR / f"{domain}_split_seed{seed}.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    with open(split_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_prefix_mapping(domain: str, scale: str):
    csv_path = DATASET_DIR / f"dataset_cut_{scale}" / f"{domain}_landscape_mapping.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Mapping CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    prefix_to_meta = {}
    for _, row in df.iterrows():
        category = str(row["Category"]).lower()
        resolution = str(row["Resolution"])
        image_index = f"{int(row['Image_Index']):03d}"
        prefix = f"{category}_{resolution}_{image_index}_"

        prefix_to_meta[prefix] = {
            "original_filename": row["Original_Filename"],
            "category": row["Category"],
            "resolution": row["Resolution"],
            "image_index": int(row["Image_Index"]),
            "total_patches": int(row["Total_Patches"]),
            "original_path": row["Original_Path"],
        }

    return df, prefix_to_meta


def load_feature_bank(domain: str, scale: str, model_type: str):
    """
    Returns:
        features: np.ndarray, shape [num_patches, feat_dim]
        patch_df: pd.DataFrame with patch-level metadata
        class_names: list[str] in label-id order
    """
    npz_path = DATASET_DIR / f"{domain}_features_{scale}_{model_type}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Feature file not found: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    features = data["features"].astype(np.float32)
    labels = data["labels"].astype(np.int64)
    filenames = data["filenames"].astype(str)

    _, prefix_to_meta = _build_prefix_mapping(domain, scale)

    rows = []
    for idx, (fname, label) in enumerate(zip(filenames, labels)):
        prefix = fname.rsplit("_", 1)[0] + "_"
        if prefix not in prefix_to_meta:
            raise KeyError(f"Patch filename prefix not found in mapping CSV: {prefix}")

        meta = prefix_to_meta[prefix]
        rows.append({
            "patch_row_index": idx,
            "patch_filename": fname,
            "original_filename": meta["original_filename"],
            "category": meta["category"],
            "label": int(label),
            "prefix": prefix,
            "resolution": meta["resolution"],
            "image_index": meta["image_index"],
        })

    patch_df = pd.DataFrame(rows)

    # Validate category <-> label is one-to-one
    pair_df = patch_df[["category", "label"]].drop_duplicates()
    cat_to_nlabels = pair_df.groupby("category")["label"].nunique()
    label_to_ncats = pair_df.groupby("label")["category"].nunique()

    if cat_to_nlabels.max() != 1 or label_to_ncats.max() != 1:
        raise ValueError("Category-label mapping is not one-to-one.")

    class_names = (
        pair_df.sort_values("label")["category"].tolist()
    )

    return features, patch_df, class_names


def build_train_test_arrays(domain: str, scale: str, model_type: str, train_pct: int, seed: int = 42):
    """
    train_pct: 100 or 10
    """
    if train_pct not in [100, 10]:
        raise ValueError("train_pct must be 100 or 10")

    split = load_split_json(domain, seed=seed)
    features, patch_df, class_names = load_feature_bank(domain, scale, model_type)

    if train_pct == 100:
        train_paintings = set(split["train_paintings"])
    else:
        train_paintings = set(split["train_10pct_paintings"])

    test_paintings = set(split["test_paintings"])

    train_mask = patch_df["original_filename"].isin(train_paintings).values
    test_mask = patch_df["original_filename"].isin(test_paintings).values

    train_df = patch_df.loc[train_mask].reset_index(drop=True)
    test_df = patch_df.loc[test_mask].reset_index(drop=True)

    X_train = features[train_mask]
    y_train = train_df["label"].to_numpy(dtype=np.int64)

    X_test = features[test_mask]
    y_test_patch = test_df["label"].to_numpy(dtype=np.int64)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Empty train/test set after split.")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "train_df": train_df,
        "X_test": X_test,
        "y_test_patch": y_test_patch,
        "test_df": test_df,
        "class_names": class_names,
        "num_train_paintings": train_df["original_filename"].nunique(),
        "num_test_paintings": test_df["original_filename"].nunique(),
    }


def standardize_features(X_train: np.ndarray, X_test: np.ndarray):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0

    X_train_std = ((X_train - mean) / std).astype(np.float32)
    X_test_std = ((X_test - mean) / std).astype(np.float32)

    return X_train_std, X_test_std, mean.astype(np.float32), std.astype(np.float32)


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim1: int, hidden_dim2: int, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim2, num_classes)

    def forward(self, x):
        z = self.feature_extractor(x)
        logits = self.classifier(z)
        return logits


def make_dataloader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool):
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).long()
    ds = TensorDataset(X_tensor, y_tensor)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def train_model(
    model,
    X_train,
    y_train,
    device,
    epochs=50,
    batch_size=128,
    lr=1e-3,
    weight_decay=1e-4,
    freeze_feature_extractor=False,
):
    if freeze_feature_extractor:
        for p in model.feature_extractor.parameters():
            p.requires_grad = False
        params = model.classifier.parameters()
    else:
        params = model.parameters()

    loader = make_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    history = []
    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.shape[0]
            n_seen += xb.shape[0]

        epoch_loss = running_loss / max(n_seen, 1)
        history.append({"epoch": epoch, "train_loss": epoch_loss})

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d}/{epochs} | train_loss = {epoch_loss:.6f}")

    return model, pd.DataFrame(history)


@torch.no_grad()
def predict_patch_probabilities(model, X: np.ndarray, batch_size: int, device):
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X).float()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_probs = []
    for (xb,) in loader:
        xb = xb.to(device)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_probs, axis=0)


def compute_classification_metrics(y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_accuracy = {}
    row_sums = cm.sum(axis=1)
    for i, class_name in enumerate(class_names):
        if row_sums[i] == 0:
            per_class_accuracy[class_name] = None
        else:
            per_class_accuracy[class_name] = float(cm[i, i] / row_sums[i])

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": cm.tolist(),
    }


def aggregate_patch_probs_to_paintings(patch_probs: np.ndarray, patch_df: pd.DataFrame, class_names):
    """
    Average softmax probabilities over patches for each painting.
    Returns one row per painting.
    """
    temp = patch_df[["original_filename", "category", "label"]].copy().reset_index(drop=True)
    temp["patch_row_local"] = np.arange(len(temp))

    records = []
    grouped = temp.groupby("original_filename", sort=False)

    for original_filename, group in grouped:
        idxs = group["patch_row_local"].to_numpy()
        mean_probs = patch_probs[idxs].mean(axis=0)

        true_label = int(group["label"].iloc[0])
        true_category = group["category"].iloc[0]
        pred_label = int(np.argmax(mean_probs))
        pred_category = class_names[pred_label]

        row = {
            "original_filename": original_filename,
            "true_label": true_label,
            "true_category": true_category,
            "pred_label": pred_label,
            "pred_category": pred_category,
            "num_patches": int(len(group)),
        }

        for i, class_name in enumerate(class_names):
            row[f"prob_{class_name}"] = float(mean_probs[i])

        records.append(row)

    return pd.DataFrame(records)


def plot_confusion_matrix(cm, class_names, title, save_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_json(obj, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
