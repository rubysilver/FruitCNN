from fruitvision.config import (
    DATA_DIR,
    CUSTOM_IMAGES_DIR,
    OUTPUT_DIR,
    EPOCHS,
    BATCH_SIZE,
    VAL_SPLIT,
    LEARNING_RATE,
    WEIGHT_DECAY,
    IMG_SIZE,
    PATIENCE,
    RANDOM_SEED,
    MODELS_TO_RUN,
)
from fruitvision.utils import set_seed, device, ensure_dir
from fruitvision.data import build_loaders
from fruitvision.engine import train_one_model
import os, pandas as pd

"""For training all the models."""


def main():
    print("[INFO] Setting seed")
    set_seed(RANDOM_SEED)
    print(f"[INFO] Ensuring {OUTPUT_DIR} exists.")
    ensure_dir(OUTPUT_DIR)
    print(f"[INFO] Loading data.")
    train_loader, val_loader, test_loader, class_names, mean, std = build_loaders(
        DATA_DIR, CUSTOM_IMAGES_DIR, VAL_SPLIT, IMG_SIZE, BATCH_SIZE
    )
    dev = device()
    results = []
    for name in MODELS_TO_RUN:
        print(f"\n========== Training {name} ({EPOCHS} epochs) ==========")
        # train_one_model returns statistics on how well a model performs
        results.append(
            train_one_model(
                name,
                len(class_names),
                train_loader,
                val_loader,
                class_names,
                dev,
                OUTPUT_DIR,
                EPOCHS,
                LEARNING_RATE,
                WEIGHT_DECAY,
                PATIENCE,
            )
        )
    pd.DataFrame(results).to_csv(os.path.join(OUTPUT_DIR, "results.csv"), index=False)
    print(f"[DONE] Training complete. Output is in: ${OUTPUT_DIR}.")


if __name__ == "__main__":
    main()

# python -m scripts.train.py
