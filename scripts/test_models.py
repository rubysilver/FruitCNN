from fruitvision.config import (
    DATA_DIR,
    CUSTOM_IMAGES_DIR,
    OUTPUT_DIR,
    BATCH_SIZE,
    VAL_SPLIT,
    IMG_SIZE,
    RANDOM_SEED,
)
from fruitvision.utils import set_seed, device
from fruitvision.data import build_loaders
from fruitvision.models import build_model
from fruitvision.engine import evaluate

import os
import torch
import pandas as pd

SPLIT = "test"  # "val" "test"
MODELS = ["scratch_cnn"]


def main():
    set_seed(RANDOM_SEED)
    _, val_loader, test_loader, class_names, mean, std = build_loaders(
        DATA_DIR, CUSTOM_IMAGES_DIR, VAL_SPLIT, IMG_SIZE, BATCH_SIZE
    )

    loader = test_loader if SPLIT == "test" else val_loader
    if loader is None:
        print("[INFO] No /Test directory.")
        return

    dev = device()
    rows = []
    for name in MODELS:
        ckpt = os.path.join(OUTPUT_DIR, f"best_{name}.pt")
        if not os.path.isfile(ckpt):
            print(f"[WARN] Missing checkpoint {ckpt}; skipping.")
            continue
        model = build_model(name, len(class_names)).to(dev)
        state = torch.load(ckpt, map_location=dev)
        model.load_state_dict(state["model"])
        acc, prec, rec, f1, *_ = evaluate(model, loader, dev)
        print(
            f"[{SPLIT.upper()}] {name}: acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}"
        )
        rows.append(
            {
                "model": name,
                f"{SPLIT}_acc": acc,
                f"{SPLIT}_precision_macro": prec,
                f"{SPLIT}_recall_macro": rec,
                f"{SPLIT}_f1_macro": f1,
            }
        )

    if rows:
        out_csv = os.path.join(OUTPUT_DIR, f"testing/results_{SPLIT}_selected.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[SAVE] {out_csv}")


if __name__ == "__main__":
    main()
