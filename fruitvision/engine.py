import os, time, torch, torch.nn as nn, numpy as np, pandas as pd
from dataclasses import dataclass, asdict
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from .models import build_model
from .plot import _plot_cm


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float
    val_acc: float
    val_precision_macro: float
    val_recall_macro: float
    val_f1_macro: float
    lr: float


def evaluate(model, loader, device):
    model.eval()

    all_preds = []
    all_tgts = []
    total_loss = 0.0
    crit = nn.CrossEntropyLoss(label_smoothing=0.0)
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = crit(logits, yb)
            total_loss += loss.item() * xb.size(0)
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_tgts.append(yb.cpu().numpy())

    y_true = np.concatenate(all_tgts)
    y_pred = np.concatenate(all_preds)
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    avg_loss = total_loss / max(len(loader.dataset), 1)

    return (
        round(acc, 3),
        round(precision, 3),
        round(recall, 3),
        round(f1, 3),
        y_true,
        y_pred,
        round(avg_loss, 4),
    )


def train_one_model(
    model_name,
    num_classes,
    train_loader,
    val_loader,
    class_names,
    device,
    out_dir,
    epochs,
    lr,
    weight_decay,
    patience,
):
    model = build_model(model_name, num_classes).to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_f1 = -1.0
    best_epoch = -1
    no_imp = 0
    best_path = os.path.join(out_dir, f"best_{model_name}.pt")
    hist = []
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss = 0.0

        for xb, yb in tqdm(
            train_loader, desc=f"[{model_name}] Epoch {epoch}/{epochs}", leave=False
        ):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(xb)
                loss = crit(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * xb.size(0)

        sch.step()
        tr_loss = run_loss / max(len(train_loader.dataset), 1)
        acc, prec, rec, f1, y_true, y_pred, val_loss = evaluate(
            model, val_loader, device
        )

        hist.append(
            asdict(
                EpochMetrics(
                    epoch,
                    tr_loss,
                    val_loss,
                    acc,
                    prec,
                    rec,
                    f1,
                    opt.param_groups[0]["lr"],
                )
            )
        )

        if f1 > best_f1 + 1e-5:
            best_f1 = f1
            best_epoch = epoch
            no_imp = 0
            torch.save({"model": model.state_dict(), "epoch": epoch}, best_path)
        else:
            no_imp += 1

        print(
            f"[{model_name}] Epoch {epoch}: train_loss={tr_loss:.4f} val_loss={val_loss:.4f} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}"
        )

        if no_imp >= patience:
            print(
                f"[{model_name}] Early stopping at epoch {epoch} (best @ {best_epoch})."
            )
            break

    return _evaluate_final_model(
        model_name=model_name,
        model=model,
        val_loader=val_loader,
        class_names=class_names,
        device=device,
        out_dir=out_dir,
        num_classes=num_classes,
        history_rows=hist,
        start_time=start,
        best_path=best_path,
    )


def _evaluate_final_model(
    model_name,
    model,
    val_loader,
    class_names,
    device,
    out_dir,
    num_classes,
    history_rows,
    start_time,
    best_path,
):
    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state["model"])

    acc, prec, rec, f1, y_true, y_pred, val_loss = evaluate(model, val_loader, device)

    pd.DataFrame(history_rows).to_csv(
        os.path.join(out_dir, f"history_{model_name}.csv"), index=False
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    _plot_cm(
        cm,
        class_names,
        False,
        os.path.join(out_dir, f"confusion_matrix_{model_name}.png"),
        f"Confusion Matrix — {model_name}",
    )
    _plot_cm(
        cm,
        class_names,
        True,
        os.path.join(out_dir, f"confusion_matrix_norm_{model_name}.png"),
        f"Confusion Matrix (Normalized) — {model_name}",
    )

    with open(
        os.path.join(out_dir, f"classification_report_{model_name}.txt"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write(
            classification_report(
                y_true, y_pred, target_names=class_names, zero_division=0
            )
        )

    dur = time.time() - start_time

    return {
        "model": model_name,
        "best_epoch": int(state.get("epoch", -1)),
        "val_acc": float(acc),
        "val_precision_macro": float(prec),
        "val_recall_macro": float(rec),
        "val_f1_macro": float(f1),
        "train_time_sec": float(dur),
        "classes": class_names,
        "num_classes": len(class_names),
    }
