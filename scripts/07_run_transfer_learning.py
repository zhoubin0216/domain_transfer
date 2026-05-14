from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")

from src.experiment_utils import (
    get_device,
    build_train_test_arrays,
    MLPClassifier,
    train_model,
    predict_patch_probabilities,
    compute_classification_metrics,
    aggregate_patch_probs_to_paintings,
    plot_confusion_matrix,
    save_json,
)

BEST_CSV = ROOT / "outputs" / "summary" / "best_setups_by_model_domain.csv"
TRANSFER_DIR = ROOT / "outputs" / "transfer"
TRANSFER_DIR.mkdir(parents=True, exist_ok=True)


def load_checkpoint(ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    return ckpt


def other_domain(domain: str) -> str:
    return "chinese" if domain == "western" else "western"


def main():
    if not BEST_CSV.exists():
        raise FileNotFoundError(f"Best setup CSV not found: {BEST_CSV}")

    best_df = pd.read_csv(BEST_CSV)

    for _, row in best_df.iterrows():
        model = row["model"]
        source_domain = row["domain"]
        source_exp_name = row["experiment_name"]
        scale = row["scale"]
        target_domain = other_domain(source_domain)

        print("\n" + "=" * 100)
        print(f"Transfer: {source_exp_name}  ==>  target={target_domain}")
        print("=" * 100)

        ckpt_path = ROOT / "outputs" / "baselines" / source_exp_name / "model.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = load_checkpoint(ckpt_path)

        # Load target-domain data using same model type and same scale as source best setup
        bundle = build_train_test_arrays(
            domain=target_domain,
            scale=scale,
            model_type=model,
            train_pct=100,
            seed=42,
        )

        X_train = bundle["X_train"]
        y_train = bundle["y_train"]
        train_df = bundle["train_df"]

        X_test = bundle["X_test"]
        test_df = bundle["test_df"]

        target_class_names = bundle["class_names"]
        num_target_classes = len(target_class_names)

        print("Target data summary:")
        print(f"  X_train shape: {X_train.shape}")
        print(f"  X_test shape:  {X_test.shape}")
        print(f"  train paintings: {bundle['num_train_paintings']}")
        print(f"  test paintings:  {bundle['num_test_paintings']}")
        print(f"  target_class_names: {target_class_names}")

        # IMPORTANT:
        # Use source normalization because the source-trained feature extractor is reused.
        train_mean = np.array(ckpt["train_mean"], dtype=np.float32)
        train_std = np.array(ckpt["train_std"], dtype=np.float32)
        train_std[train_std < 1e-8] = 1.0

        X_train_std = ((X_train - train_mean) / train_std).astype(np.float32)
        X_test_std = ((X_test - train_mean) / train_std).astype(np.float32)

        # Rebuild source model architecture
        model_obj = MLPClassifier(
            input_dim=ckpt["input_dim"],
            hidden_dim1=ckpt["hidden_dim1"],
            hidden_dim2=ckpt["hidden_dim2"],
            num_classes=len(ckpt["class_names"]),   # source num classes
            dropout=ckpt["dropout"],
        )
        model_obj.load_state_dict(ckpt["model_state_dict"])

        # Replace the last classifier layer for the target label space
        hidden_dim2 = ckpt["hidden_dim2"]
        model_obj.classifier = torch.nn.Linear(hidden_dim2, num_target_classes)

        device = get_device()
        model_obj.to(device)

        # Reuse source hyperparameters
        source_cfg = ckpt["config"]
        epochs = int(source_cfg["epochs"])
        batch_size = int(source_cfg["batch_size"])
        lr = float(source_cfg["lr"])
        weight_decay = float(source_cfg["weight_decay"])

        print("Transfer training config:")
        print(f"  epochs = {epochs}")
        print(f"  batch_size = {batch_size}")
        print(f"  lr = {lr}")
        print(f"  weight_decay = {weight_decay}")
        print("  freeze_feature_extractor = True")

        model_obj, history_df = train_model(
            model=model_obj,
            X_train=X_train_std,
            y_train=y_train,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            freeze_feature_extractor=True,
        )

        # Train patch-level metrics on target training data
        train_patch_probs = predict_patch_probabilities(
            model=model_obj,
            X=X_train_std,
            batch_size=batch_size,
            device=device,
        )
        train_patch_pred = train_patch_probs.argmax(axis=1)
        train_patch_metrics = compute_classification_metrics(
            y_true=y_train,
            y_pred=train_patch_pred,
            class_names=target_class_names,
        )

        # Test painting-level metrics on target test data
        test_patch_probs = predict_patch_probabilities(
            model=model_obj,
            X=X_test_std,
            batch_size=batch_size,
            device=device,
        )

        test_image_df = aggregate_patch_probs_to_paintings(
            patch_probs=test_patch_probs,
            patch_df=test_df,
            class_names=target_class_names,
        )

        test_image_metrics = compute_classification_metrics(
            y_true=test_image_df["true_label"].to_numpy(),
            y_pred=test_image_df["pred_label"].to_numpy(),
            class_names=target_class_names,
        )

        run_name = f"{source_exp_name}__to__{target_domain}"
        out_dir = TRANSFER_DIR / run_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save history
        history_df.to_csv(out_dir / "train_history.csv", index=False)

        # Save target painting-level predictions
        test_image_df.to_csv(out_dir / "test_image_predictions.csv", index=False)

        # Save confusion matrix plots
        plot_confusion_matrix(
            train_patch_metrics["confusion_matrix"],
            class_names=target_class_names,
            title=f"Train Patch Confusion | transfer | {run_name}",
            save_path=out_dir / "train_patch_confusion.png",
        )
        plot_confusion_matrix(
            test_image_metrics["confusion_matrix"],
            class_names=target_class_names,
            title=f"Test Painting Confusion | transfer | {run_name}",
            save_path=out_dir / "test_painting_confusion.png",
        )

        # Save checkpoint
        transfer_ckpt = {
            "model_state_dict": model_obj.state_dict(),
            "input_dim": ckpt["input_dim"],
            "hidden_dim1": ckpt["hidden_dim1"],
            "hidden_dim2": ckpt["hidden_dim2"],
            "dropout": ckpt["dropout"],
            "class_names": target_class_names,
            "source_experiment_name": source_exp_name,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "scale": scale,
            "normalization": "source_train_mean_std",
            "config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "weight_decay": weight_decay,
                "freeze_feature_extractor": True,
            },
        }
        torch.save(transfer_ckpt, out_dir / "model.pt")

        # Save metrics json
        metrics = {
            "run_name": run_name,
            "model": model,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "source_experiment_name": source_exp_name,
            "scale": scale,
            "normalization": "source_train_mean_std",
            "data_summary": {
                "num_train_patches": int(X_train.shape[0]),
                "num_test_patches": int(X_test.shape[0]),
                "num_train_paintings": int(bundle["num_train_paintings"]),
                "num_test_paintings": int(bundle["num_test_paintings"]),
                "target_class_names": target_class_names,
            },
            "train_patch_metrics": train_patch_metrics,
            "test_painting_metrics": test_image_metrics,
        }
        save_json(metrics, out_dir / "metrics.json")

        print("\nFINAL TRANSFER RESULTS")
        print(f"Run: {run_name}")
        print(f"Train patch accuracy: {train_patch_metrics['accuracy']:.4f}")
        print(f"Train patch macro-F1: {train_patch_metrics['macro_f1']:.4f}")
        print(f"Test painting accuracy: {test_image_metrics['accuracy']:.4f}")
        print(f"Test painting macro-F1: {test_image_metrics['macro_f1']:.4f}")
        print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()
