import matplotlib.pyplot as plt
import numpy as np


def _plot_cm(cm, classes, normalize, out_path, title):
    if normalize:
        cm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-9)

    n = len(classes)
    per_tick = 0.25
    base = 6
    side = max(10, min(base + per_tick * n, 48))

    plt.figure(figsize=(side, side))
    im = plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    tick = np.arange(n)
    plt.xticks(tick, classes, rotation=90)
    plt.yticks(tick, classes)

    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()
