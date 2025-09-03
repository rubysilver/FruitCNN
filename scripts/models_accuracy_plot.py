import os, pandas as pd, matplotlib.pyplot as plt, torch
from fruitvision.models import build_model
from fruitvision.config import DATA_DIR, OUTPUT_DIR
from torchvision.datasets import ImageFolder

train_dir = os.path.join(DATA_DIR, "Training")
num_classes = len(ImageFolder(train_dir).classes)

models = ["scratch_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"]
rows = []
for m in models:
    model = build_model(m, num_classes)
    rows.append(
        {"model": m, "params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    )
df_params = pd.DataFrame(rows)

csv = os.path.join(OUTPUT_DIR, "results_test.csv")
metric_col = "test_acc"
if not os.path.isfile(csv):
    csv = os.path.join(OUTPUT_DIR, "results.csv")
    metric_col = "val_acc"
df_res = pd.read_csv(csv)

df = df_params.merge(df_res, on="model", how="left")
x = df["params_m"]
y = df[metric_col]

plt.figure(figsize=(6, 4))
plt.scatter(x, y)
for i, r in df.iterrows():
    plt.text(r["params_m"] + 0.05, r[metric_col], r["model"], fontsize=8)
plt.xlabel("Parameters (millions)")
plt.ylabel(metric_col)
plt.title("Model size vs accuracy")
plt.tight_layout()
plt.show()
