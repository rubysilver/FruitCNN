import os, numpy as np, json, torch, torchvision
from typing import List, Tuple, Dict
from torch.utils.data import DataLoader, Dataset, Subset, ConcatDataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.model_selection import StratifiedShuffleSplit
from .config import NUM_WORKERS, RANDOM_SEED, OUTPUT_DIR
from .utils import ensure_dir


def detect_dirs(data_dir: str) -> Tuple[str, str]:
    cand_train = [
        os.path.join(data_dir, "Training"),
        os.path.join(data_dir, "train"),
        data_dir,
    ]
    train_dir = None
    for p in cand_train:
        if os.path.isdir(p):
            sub = [n for n in os.listdir(p) if os.path.isdir(os.path.join(p, n))]
            if len(sub) >= 2:
                train_dir = p
                break
    if train_dir is None:
        raise FileNotFoundError("Could not find a valid training directory.")
    cand_test = [os.path.join(data_dir, "Test"), os.path.join(data_dir, "test")]
    test_dir = None
    for p in cand_test:
        if os.path.isdir(p):
            test_dir = p
            break
    return train_dir, test_dir


class CustomImageListDataset(Dataset):
    def __init__(self, items: List[Tuple[str, int]], transform=None):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]

        try:
            img = torchvision.io.read_image(path).float() / 255.0
        except Exception as e:
            print(f"\n🚨 ERROR loading: {path}")
            print(f"Error details: {e}")
            print(f"File exists: {os.path.exists(path)}")
            if os.path.exists(path):
                print(f"File size: {os.path.getsize(path)} bytes")

            try:
                from PIL import Image

                with Image.open(path) as pil_img:
                    print(f"PIL says format is: {pil_img.format}")
            except Exception as pil_e:
                print(f"PIL also can't read it: {pil_e}")

            raise e

        if self.transform is not None:
            img = transforms.ToPILImage()(img)
            img = self.transform(img)
        return img, label


def compute_mean_std(dataset: Dataset, num_samples: int = 5000):
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=NUM_WORKERS)
    n = 0
    mean = torch.zeros(3)
    sq_mean = torch.zeros(3)
    for x, _ in loader:
        bs = x.size(0)
        x = x.view(bs, x.size(1), -1)
        mean += x.mean(dim=(0, 2)).cpu() * bs
        sq_mean += (x**2).mean(dim=(0, 2)).cpu() * bs
        n += bs
        if n >= num_samples:
            break
    mean /= max(n, 1)
    sq_mean /= max(n, 1)
    std = (sq_mean - mean**2).sqrt()
    return mean.tolist(), std.tolist()


def build_transforms(img_size, mean, std):
    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02
            ),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.25),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tfms, eval_tfms


def stratified_split_indices(targets: List[int], val_size: float, seed: int):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    idx = np.arange(len(targets))
    y = np.array(targets)
    train_idx, val_idx = next(sss.split(idx, y))
    return train_idx.tolist(), val_idx.tolist()


def loader_from_subset(
    dataset: Dataset, indices: List[int], batch_size: int, shuffle: bool
):
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )


def collect_custom_items(custom_dir: str, class_to_idx: Dict[str, int]):
    items = []
    added = {}
    if not os.path.isdir(custom_dir):
        return items
    for cls in os.listdir(custom_dir):
        cls_dir = os.path.join(custom_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        if cls not in class_to_idx:
            print(
                f"[WARN] Custom images contain class '{cls}' not in base dataset. Skipping."
            )
            continue
        lbl = class_to_idx[cls]
        for fn in os.listdir(cls_dir):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                path = os.path.join(cls_dir, fn)
                if os.path.isfile(path):
                    items.append((path, lbl))
                    added[cls] = added.get(cls, 0) + 1
    if items:
        ensure_dir(OUTPUT_DIR)

        with open(
            os.path.join(OUTPUT_DIR, "custom_added.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(
                {"counts_per_class": added, "total": len(items)},
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"[INFO] Added {len(items)} custom images across {len(added)} classes.")
    return items


def build_mapped_test_loader(test_dir, eval_tfms, class_to_idx, batch_size: int):
    if not (test_dir and os.path.isdir(test_dir)):
        return None
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    items = []
    missing = []
    extras = []
    for cls, idx in class_to_idx.items():
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.isdir(cls_dir):
            missing.append(cls)
            continue
        for fn in sorted(os.listdir(cls_dir)):
            if fn.lower().endswith(exts):
                items.append((os.path.join(cls_dir, fn), idx))
    for cls in sorted(os.listdir(test_dir)):
        if os.path.isdir(os.path.join(test_dir, cls)) and cls not in class_to_idx:
            extras.append(cls)
    if missing:
        print(
            f"[WARN] {len(missing)} training classes missing in Test/: {missing[:5]}..."
        )
    if extras:
        print(f"[WARN] {len(extras)} extra classes in Test/: {extras[:5]}...")
    if not items:
        print("[WARN] No test images.")
        return None
    ds = CustomImageListDataset(items, transform=eval_tfms)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )


def build_loaders(data_dir, custom_dir, val_split, img_size, batch_size):
    train_dir, test_dir = detect_dirs(data_dir)
    tmp_tfms = transforms.Compose(
        [transforms.Resize((img_size, img_size)), transforms.ToTensor()]
    )
    tmp_ds = ImageFolder(train_dir, transform=tmp_tfms)
    mean, std = compute_mean_std(tmp_ds, num_samples=min(5000, len(tmp_ds)))

    print(f"[INFO] Computed mean={mean}, std={std}.")
    train_tfms, eval_tfms = build_transforms(img_size, mean, std)
    base_train = ImageFolder(train_dir, transform=train_tfms)
    class_names = base_train.classes
    class_to_idx = base_train.class_to_idx

    print(f"[INFO] Training classes detected: {len(class_names)}")
    custom_items = collect_custom_items(custom_dir, class_to_idx)

    if custom_items:
        custom_ds = CustomImageListDataset(custom_items, transform=train_tfms)
        train_dataset = ConcatDataset([base_train, custom_ds])
        targets = [y for _, y in base_train.samples] + [lbl for _, lbl in custom_items]
    else:
        train_dataset = base_train
        targets = [y for _, y in base_train.samples]

    train_idx, val_idx = stratified_split_indices(targets, val_split, RANDOM_SEED)
    train_loader = loader_from_subset(
        train_dataset, train_idx, batch_size, shuffle=True
    )
    base_val = ImageFolder(train_dir, transform=eval_tfms)

    if custom_items:
        custom_val = CustomImageListDataset(custom_items, transform=eval_tfms)
        val_dataset = ConcatDataset([base_val, custom_val])
    else:
        val_dataset = base_val

    val_loader = DataLoader(
        Subset(val_dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = build_mapped_test_loader(
        test_dir, eval_tfms, class_to_idx, batch_size
    )

    return train_loader, val_loader, test_loader, class_names, mean, std
