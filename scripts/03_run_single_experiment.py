from pathlib import Path
import sys
import argparse
import json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import pandas as pd

from src.experiment_utils import (
    set_seed,
    get_device,
    build_train_test_arrays,
    standardize_features,
    MLPClassifier,
    train_model,
    predict_patch_probabilities,
    compute_classification_metrics,
    aggregate_patch_probs_to_paintings,
    plot_confusion_matrix,
    save_json,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, required=True, choices=["western", "chinese"])
    parser.add_argument("--scale", type=str, required=True, choices=["h", "l"])
    parser.add_argument("--model", type=str, required=True, choices=["cnn", "vit"])
    parser.add_argument("--train_pct", type=int, required=True, choices=[100, 10])

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--hidden_dim1", type=int, default=256)
    parser.add_argument("--hidden_dim2", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)

    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()

    print("=" * 80)
    print("Running single experiment")
    print("=" * 80)
    print(vars(args))
    print(f"device = {device}")

    bundle = build_train_test_arrays(
        domain=args.domain,
        scale=args.scale,
        model_type=args.model,
        train_pct=args.train_pct,
        seed=args.seed,
    )

    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    train_df = bundle["train_df"]

    X_test = bundle["X_test"]
    y_test_patch = bundle["y_test_patch"]
    test_df = bundle["test_df"]

    class_names = bundle["class_names"]

    print("\nData summary:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  X_test shape:  {X_test.shape}")
    print(f"  train paintings: {bundle['num_train_paintings']}")
    print(f"  test paintings:  {bundle['num_test_paintings']}")
    print(f"  class_names: {class_names}")

    X_train_std, X_test_std, mean, std = standardize_features(X_train, X_test)

    input_dim = X_train_std.shape[1]
    num_classes = len(class_names)

    model = MLPClassifier(
        input_dim=input_dim,
        hidden_dim1=args.hidden_dim1,
        hidden_dim2=args.hidden_dim2,
        num_classes=num_classes,
        dropout=args.dropout,
    )

    exp_name = f"{args.model}_{args.domain}_{args.scale}_{args.train_pct}"
    out_dir = ROOT / "outputs" / "baselines" / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, history_df = train_model(
        model=model,
        X_train=X_train_std,
        y_train=y_train,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        freeze_feature_extractor=False,
    )

    # --- Train patch-level evaluation ---
    train_patch_probs = predict_patch_probabilities(
        model=model,
        X=X_train_std,
        batch_size=args.batch_size,
        device=device,
    )
    train_patch_pred = train_patch_probs.argmax(axis=1)
    train_patch_metrics = compute_classification_metrics(
        y_true=y_train,
        y_pred=train_patch_pred,
        class_names=class_names,
    )

    # --- Test patch probs, then aggregate to painting-level ---
    test_patch_probs = predict_patch_probabilities(
        model=model,
        X=X_test_std,
        batch_size=args.batch_size,
        device=device,
    )

    test_image_df = aggregate_patch_probs_to_paintings(
        patch_probs=test_patch_probs,
        patch_df=test_df,
        class_names=class_names,
    )

    test_image_metrics = compute_classification_metrics(
        y_true=test_image_df["true_label"].to_numpy(),
        y_pred=test_image_df["pred_label"].to_numpy(),
        class_names=class_names,
    )

    # Save history
    history_path = out_dir / "train_history.csv"
    history_df.to_csv(history_path, index=False)

    # Save predictions
    test_pred_path = out_dir / "test_image_predictions.csv"
    test_image_df.to_csv(test_pred_path, index=False)

    # Save confusion matrix plots
    plot_confusion_matrix(
        train_patch_metrics["confusion_matrix"],
        class_names=class_names,
        title=f"Train Patch Confusion | {exp_name}",
        save_path=out_dir / "train_patch_confusion.png",
    )
    plot_confusion_matrix(
        test_image_metrics["confusion_matrix"],
        class_names=class_names,
        title=f"Test Painting Confusion | {exp_name}",
        save_path=out_dir / "test_painting_confusion.png",
    )

    # Save checkpoint
    ckpt = {
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "hidden_dim1": args.hidden_dim1,
        "hidden_dim2": args.hidden_dim2,
        "dropout": args.dropout,
        "class_names": class_names,
        "train_mean": mean,
        "train_std": std,
        "config": vars(args),
    }
    ckpt_path = out_dir / "model.pt"
    torch.save(ckpt, ckpt_path)

    # Save metrics json
    metrics = {
        "experiment_name": exp_name,
        "config": vars(args),
        "data_summary": {
            "num_train_patches": int(X_train.shape[0]),
            "num_test_patches": int(X_test.shape[0]),
            "num_train_paintings": int(bundle["num_train_paintings"]),
            "num_test_paintings": int(bundle["num_test_paintings"]),
            "class_names": class_names,
        },
        "train_patch_metrics": train_patch_metrics,
        "test_painting_metrics": test_image_metrics,
    }
    metrics_path = out_dir / "metrics.json"
    save_json(metrics, metrics_path)

    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"Experiment: {exp_name}")
    print(f"Train patch accuracy: {train_patch_metrics['accuracy']:.4f}")
    print(f"Train patch macro-F1: {train_patch_metrics['macro_f1']:.4f}")
    print(f"Test painting accuracy: {test_image_metrics['accuracy']:.4f}")
    print(f"Test painting macro-F1: {test_image_metrics['macro_f1']:.4f}")
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
