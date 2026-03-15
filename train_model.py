"""
SMART DEPTH VISION — CNN Model Training
-----------------------------------------
Trains a MobileNetV2-based classifier on NYU dataset
Input: RGB image (3ch) + Depth map (1ch) = 4 channel input
Output: 0 = 2D, 1 = 3D

Run: python train_model.py
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from pathlib import Path
from tqdm import tqdm
import json
import time
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────
NYU_IMAGES  = r"C:\Users\Ankush\Desktop\Btech\Capstone\Capstone_project\extracted\images"
NYU_DEPTHS  = r"C:\Users\Ankush\Desktop\Btech\Capstone\Capstone_project\extracted\depths"
NYU_LABELS  = r"C:\Users\Ankush\Desktop\Btech\Capstone\Capstone_project\extracted\labels"
MODEL_OUT   = r"C:\Users\Ankush\Desktop\Btech\Capstone\results\model"

# Training config
BATCH_SIZE  = 16
EPOCHS      = 20
LR          = 0.0001
IMG_SIZE    = 224
VAL_SPLIT   = 0.15   # 15% validation
TEST_SPLIT  = 0.10   # 10% test

# NYU class definitions
FLAT_2D_CLASS_IDS = {11, 19, 25, 26, 30}
SKIP_CLASS_IDS    = {0, 1, 2, 22}

# ─────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────
class NYUDepthDataset(Dataset):
    def __init__(self, samples, augment=False):
        """
        samples: list of (img_path, depth_path, label) tuples
        label: 0 = 2D, 1 = 3D
        """
        self.samples = samples
        self.augment = augment
        self.img_size = IMG_SIZE

        # Normalize transforms
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406, 0.5],  # RGB + depth means
            std =[0.229, 0.224, 0.225, 0.25]   # RGB + depth stds
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, depth_path, label = self.samples[idx]

        # Load RGB image
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        # Load depth map
        depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
        depth = cv2.resize(depth, (self.img_size, self.img_size))

        # Normalize depth to 0-1
        depth = depth.astype(np.float32)
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 0:
            depth = (depth - d_min) / (d_max - d_min)
        else:
            depth = np.zeros_like(depth)

        # Augmentation
        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                img   = np.fliplr(img).copy()
                depth = np.fliplr(depth).copy()

            # Random brightness
            if np.random.rand() > 0.5:
                factor = np.random.uniform(0.8, 1.2)
                img = np.clip(img * factor, 0, 255).astype(np.uint8)

        # Convert to tensor — stack RGB + depth as 4-channel input
        img_tensor   = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        depth_tensor = torch.from_numpy(depth).unsqueeze(0)
        x = torch.cat([img_tensor, depth_tensor], dim=0)  # (4, H, W)
        x = self.normalize(x)

        return x, torch.tensor(label, dtype=torch.long)


# ─────────────────────────────────────────────────────────
#  MODEL — MobileNetV2 modified for 4-channel input
# ─────────────────────────────────────────────────────────
class DepthAwareClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        # Load pretrained MobileNetV2
        base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

        # Modify first conv layer to accept 4 channels instead of 3
        old_conv = base.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=4,          # RGB + Depth
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )

        # Copy pretrained RGB weights, initialize depth channel
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight  # RGB channels
            new_conv.weight[:, 3]  = old_conv.weight[:, 0]  # depth init from R channel

        base.features[0][0] = new_conv

        # Replace classifier head
        in_features = base.classifier[1].in_features
        base.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

        self.model = base

    def forward(self, x):
        return self.model(x)


# ─────────────────────────────────────────────────────────
#  DATA PREPARATION
# ─────────────────────────────────────────────────────────
def get_label(label_path):
    """Get 2D/3D ground truth from NYU label image."""
    label_img = cv2.imread(str(label_path), cv2.IMREAD_ANYDEPTH)
    if label_img is None:
        return None

    unique, counts = np.unique(label_img, return_counts=True)
    valid = ~np.isin(unique, list(SKIP_CLASS_IDS))
    unique = unique[valid]
    counts = counts[valid]

    if len(unique) == 0:
        return None

    dominant = int(unique[np.argmax(counts)])
    return 0 if dominant in FLAT_2D_CLASS_IDS else 1  # 0=2D, 1=3D


def prepare_data():
    """Build list of (img_path, depth_path, label) for all images."""
    print("[Data] Scanning dataset...")
    img_dir   = Path(NYU_IMAGES)
    depth_dir = Path(NYU_DEPTHS)
    label_dir = Path(NYU_LABELS)

    samples = []
    skipped = 0

    for img_path in sorted(img_dir.glob("*.png")):
        stem       = img_path.stem
        depth_path = depth_dir / f"{stem}.png"
        label_path = label_dir / f"{stem}.png"

        if not depth_path.exists() or not label_path.exists():
            skipped += 1
            continue

        label = get_label(label_path)
        if label is None:
            skipped += 1
            continue

        samples.append((img_path, depth_path, label))

    # Count classes
    n_2d = sum(1 for _, _, l in samples if l == 0)
    n_3d = sum(1 for _, _, l in samples if l == 1)

    print(f"  Total samples : {len(samples)}")
    print(f"  2D samples    : {n_2d}")
    print(f"  3D samples    : {n_3d}")
    print(f"  Skipped       : {skipped}")

    return samples, n_2d, n_3d


def split_data(samples):
    """Split into train/val/test sets."""
    np.random.seed(42)
    np.random.shuffle(samples)

    n = len(samples)
    n_test = int(n * TEST_SPLIT)
    n_val  = int(n * VAL_SPLIT)

    test_samples  = samples[:n_test]
    val_samples   = samples[n_test:n_test + n_val]
    train_samples = samples[n_test + n_val:]

    print(f"\n[Split] Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")
    return train_samples, val_samples, test_samples


# ─────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = out.argmax(dim=1)
        correct += (pred == y).sum().item()
        total   += y.size(0)

    return total_loss / len(loader), correct / total * 100


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out  = model(x)
            loss = criterion(out, y)

            total_loss += loss.item()
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total   += y.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return total_loss / len(loader), correct / total * 100, all_preds, all_labels


# ─────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────
def main():
    print("=" * 58)
    print("   SMART DEPTH VISION — CNN Model Training")
    print("=" * 58)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Device] Using: {device}")

    # Output folder
    out_dir = Path(MODEL_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Prepare data ───────────────────────────────────────
    samples, n_2d, n_3d = prepare_data()
    train_s, val_s, test_s = split_data(samples)

    # ── Datasets ───────────────────────────────────────────
    train_ds = NYUDepthDataset(train_s, augment=True)
    val_ds   = NYUDepthDataset(val_s,   augment=False)
    test_ds  = NYUDepthDataset(test_s,  augment=False)

    # Weighted sampler to handle class imbalance
    train_labels = [s[2] for s in train_s]
    class_counts = [train_labels.count(0), train_labels.count(1)]
    weights = [1.0 / class_counts[l] for l in train_labels]
    sampler = WeightedRandomSampler(weights, len(weights))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    # ── Model ──────────────────────────────────────────────
    print("\n[Model] Building DepthAwareClassifier (MobileNetV2 + Depth)...")
    model = DepthAwareClassifier(num_classes=2).to(device)

    # Weighted loss for class imbalance
    total = n_2d + n_3d
    w_2d = total / (2 * n_2d)
    w_3d = total / (2 * n_3d)
    class_weights = torch.tensor([w_2d, w_3d], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Class weights: 2D={w_2d:.2f}, 3D={w_3d:.2f}")

    # ── Training loop ──────────────────────────────────────
    print(f"\n[Training] {EPOCHS} epochs | Batch: {BATCH_SIZE} | LR: {LR}\n")

    best_val_acc = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, _, _ = eval_epoch(
            model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(out_dir / "best_model.pth"))
            tag = " ← BEST"
        else:
            tag = ""

        print(f"  Epoch {epoch:2d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | "
              f"{elapsed:.1f}s{tag}")

    # ── Final test evaluation ──────────────────────────────
    print("\n[Testing] Loading best model for final evaluation...")
    model.load_state_dict(torch.load(str(out_dir / "best_model.pth")))
    _, test_acc, test_preds, test_labels = eval_epoch(
        model, test_loader, criterion, device)

    # Confusion matrix
    tp = sum(1 for p, l in zip(test_preds, test_labels) if p==1 and l==1)
    tn = sum(1 for p, l in zip(test_preds, test_labels) if p==0 and l==0)
    fp = sum(1 for p, l in zip(test_preds, test_labels) if p==1 and l==0)
    fn = sum(1 for p, l in zip(test_preds, test_labels) if p==0 and l==1)

    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print("\n" + "=" * 58)
    print("         FINAL TEST RESULTS")
    print("=" * 58)
    print(f"  Test Accuracy  : {test_acc:.2f}%")
    print(f"  Precision      : {precision:.2f}%")
    print(f"  Recall         : {recall:.2f}%")
    print(f"  F1 Score       : {f1:.2f}%")
    print(f"\n  Confusion Matrix:")
    print(f"  TP={tp}  FN={fn}")
    print(f"  FP={fp}  TN={tn}")
    print(f"\n  Best Val Accuracy : {best_val_acc:.2f}%")
    print("=" * 58)

    # ── Save results ───────────────────────────────────────
    results = {
        "test_accuracy":  round(test_acc, 2),
        "precision":      round(precision, 2),
        "recall":         round(recall, 2),
        "f1_score":       round(f1, 2),
        "best_val_acc":   round(best_val_acc, 2),
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "training_history": history,
        "config": {
            "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "lr": LR, "img_size": IMG_SIZE,
            "train_samples": len(train_s),
            "val_samples": len(val_s),
            "test_samples": len(test_s)
        }
    }

    with open(str(out_dir / "training_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Saved] Model → {out_dir}/best_model.pth")
    print(f"[Saved] Results → {out_dir}/training_results.json")
    print("\n  Compare with rule-based approach:")
    print(f"  Rule-based accuracy : 87.23%")
    print(f"  Trained CNN accuracy: {test_acc:.2f}%")


if __name__ == "__main__":
    main()
