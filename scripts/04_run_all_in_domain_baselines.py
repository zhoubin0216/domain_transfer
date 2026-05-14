from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "03_run_single_experiment.py"

EXPERIMENTS = [
    # CNN
    {"domain": "western", "scale": "h", "model": "cnn", "train_pct": 100},
    {"domain": "chinese", "scale": "h", "model": "cnn", "train_pct": 100},
    {"domain": "western", "scale": "l", "model": "cnn", "train_pct": 100},
    {"domain": "chinese", "scale": "l", "model": "cnn", "train_pct": 100},
    {"domain": "western", "scale": "h", "model": "cnn", "train_pct": 10},
    {"domain": "chinese", "scale": "h", "model": "cnn", "train_pct": 10},
    {"domain": "western", "scale": "l", "model": "cnn", "train_pct": 10},
    {"domain": "chinese", "scale": "l", "model": "cnn", "train_pct": 10},

    # VIT
    {"domain": "western", "scale": "h", "model": "vit", "train_pct": 100},
    {"domain": "chinese", "scale": "h", "model": "vit", "train_pct": 100},
    {"domain": "western", "scale": "l", "model": "vit", "train_pct": 100},
    {"domain": "chinese", "scale": "l", "model": "vit", "train_pct": 100},
    {"domain": "western", "scale": "h", "model": "vit", "train_pct": 10},
    {"domain": "chinese", "scale": "h", "model": "vit", "train_pct": 10},
    {"domain": "western", "scale": "l", "model": "vit", "train_pct": 10},
    {"domain": "chinese", "scale": "l", "model": "vit", "train_pct": 10},
]

FIXED_ARGS = {
    "seed": 42,
    "epochs": 50,
    "batch_size": 128,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "hidden_dim1": 256,
    "hidden_dim2": 128,
    "dropout": 0.2,
}


def main():
    total = len(EXPERIMENTS)

    for idx, exp in enumerate(EXPERIMENTS, start=1):
        exp_name = f"{exp['model']}_{exp['domain']}_{exp['scale']}_{exp['train_pct']}"
        print("\n" + "=" * 100)
        print(f"[{idx}/{total}] Running {exp_name}")
        print("=" * 100)

        cmd = [
            sys.executable,
            str(SCRIPT),
            "--domain", exp["domain"],
            "--scale", exp["scale"],
            "--model", exp["model"],
            "--train_pct", str(exp["train_pct"]),
            "--seed", str(FIXED_ARGS["seed"]),
            "--epochs", str(FIXED_ARGS["epochs"]),
            "--batch_size", str(FIXED_ARGS["batch_size"]),
            "--lr", str(FIXED_ARGS["lr"]),
            "--weight_decay", str(FIXED_ARGS["weight_decay"]),
            "--hidden_dim1", str(FIXED_ARGS["hidden_dim1"]),
            "--hidden_dim2", str(FIXED_ARGS["hidden_dim2"]),
            "--dropout", str(FIXED_ARGS["dropout"]),
        ]

        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise RuntimeError(f"Experiment failed: {exp_name}")

    print("\n" + "=" * 100)
    print("All 16 in-domain experiments finished successfully.")
    print("=" * 100)


if __name__ == "__main__":
    main()
