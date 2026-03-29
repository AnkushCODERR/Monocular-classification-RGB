"""
SMART DEPTH VISION — CNN Model Training v2
-------------------------------------------
Trains MobileNetV2 classifier using DepthAnything V2 depth maps
instead of sensor depth from NYU dataset.

Key improvement: Model trained on same depth type used at inference
(DAv2 estimated depth) instead of sensor depth — better alignment.

Run: python train_model_dav2.py
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from PIL import Image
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
MODEL_OUT   = r"C:\Users\Ankush\Desktop\Btech\Capstone\results\model_dav2"

DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"

BATCH_SIZE  = 16
EPOCHS      = 20
LR          = 0.0001
IMG_SIZE    = 224
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.10

FLAT_2D_CLASS_IDS = {11, 19, 25, 26, 30}
SKIP_CLASS_IDS    = {0, 1, 2, 22}


# ─────────────────────────────────────────────────────────
#  DEPTH ANYTHING V2 — Estimate depth for training
# ─────────────────────────────────────────────────────────
def load_depth_model(device):
    """Load DepthAnything V2 for generating training depth maps."""
    print("[DepthAnything V2] Loading depth model for training...")
    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_NAME)
    depth_model = AutoModelForDepthEstimation.from_pretrained(
        DEPTH_MODEL_NAME).to(device)
    depth_model.eval()
    print("[DepthAnything V2] Loaded successfully!")
    return depth_model, processor


def estimate_depth_dav2(img_bgr, depth_model, processor, device):
    """Generate depth map using DepthAnything V2."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()
              if isinstance(v, torch.Tensor)}

    with torch.no_grad():
        outputs = depth_model(**inputs)
        predicted_depth = outputs.predicted_depth

    prediction = F.interpolate(
        predicted_depth.unsqueeze(1),
        size=img_bgr.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    depth = prediction.cpu().numpy().astype(np.float32)
    return depth


# ─────────────────────────────────────────────────────────
#  PRE-GENERATE DEPTH MAPS
# ─────────────────────────────────────────────────────────
def pregenerate_depth_maps(samples, depth_model, processor, device, cache_dir):
    """
    Pre-generate DAv2 depth maps for all training images and cache them.
    This avoids running DAv2 on every epoch — much faster training.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[Cache] Pre-generating DAv2 depth maps → {cache_dir}")
    print(f"[Cache] This runs once and caches results for fast training")

    missing = []
    for img_path, _, _ in samples:
        cache_path = cache_dir / f"{img_path.stem}_dav2.npy"
        if not cache_path.exists():
            missing.append((img_path, cache_path))

    if len(missing) == 0:
        print(f"[Cache] All {len(samples)} depth maps already cached! ✅")
        return

    print(f"[Cache] Generating {len(missing)} depth maps...")

    for img_path, cache_path in tqdm(missing, desc="Generating DAv2 depths", ncols=70):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        depth = estimate_depth_dav2(img, depth_model, processor, device)
        np.save(str(cache_path), depth)

    print(f"[Cache] Done! All depth maps cached ✅")


# ─────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────
class NYUDepthDAv2Dataset(Dataset):
    def __init__(self, samples, cache_dir, augment=False):
        self.samples   = samples
        self.cache_dir = Path(cache_dir)
        self.augment   = augment
        self.img_size  = IMG_SIZE
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406, 0.5],
            std =[0.229, 0.224, 0.225, 0.25]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, _, label = self.samples[idx]

        # Load RGB
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        # Load cached DAv2 depth
        cache_path = self.cache_dir / f"{img_path.stem}_dav2.npy"
        if cache_path.exists():
            depth = np.load(str(cache_path))
        else:
            depth = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)

        depth = cv2.resize(depth, (self.img_size, self.img_size))

        # Normalize depth to 0-1
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 0:
            depth = (depth - d_min) / (d_max - d_min)
        else:
            depth = np.zeros_like(depth)

        # Augmentation
        if self.augment:
            if np.random.rand() > 0.5:
                img   = np.fliplr(img).copy()
                depth = np.fliplr(depth).copy()
            if np.random.rand() > 0.5:
                factor = np.random.uniform(0.8, 1.2)
                img = np.clip(img * factor, 0, 255).astype(np.uint8)

        # To tensor — 4 channel (RGB + DAv2 depth)
        img_tensor   = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        depth_tensor = torch.from_numpy(depth.astype(np.float32)).unsqueeze(0)
        x = torch.cat([img_tensor, depth_tensor], dim=0)
        x = self.normalize(x)

        return x, torch.tensor(label, dtype=torch.long)


# ─────────────────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────────────────
class DepthAwareClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

        old_conv = base.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=4,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3]  = old_conv.weight[:, 0]

        base.features[0][0] = new_conv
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
#  DATA PREP
# ─────────────────────────────────────────────────────────
def get_label(label_path):
    label_img = cv2.imread(str(label_path), cv2.IMREAD_ANYDEPTH)
    if label_img is None:
        return None
    unique, counts = np.unique(label_img, return_counts=True)
    valid   = ~np.isin(unique, list(SKIP_CLASS_IDS))
    unique  = unique[valid]
    counts  = counts[valid]
    if len(unique) == 0:
        return None
    dominant = int(unique[np.argmax(counts)])
    return 0 if dominant in FLAT_2D_CLASS_IDS else 1


def prepare_data():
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

    n_2d = sum(1 for _, _, l in samples if l == 0)
    n_3d = sum(1 for _, _, l in samples if l == 1)
    print(f"  Total: {len(samples)} | 2D: {n_2d} | 3D: {n_3d} | Skipped: {skipped}")
    return samples, n_2d, n_3d


def split_data(samples):
    np.random.seed(42)
    np.random.shuffle(samples)
    n       = len(samples)
    n_test  = int(n * TEST_SPLIT)
    n_val   = int(n * VAL_SPLIT)
    test_s  = samples[:n_test]
    val_s   = samples[n_test:n_test + n_val]
    train_s = samples[n_test + n_val:]
    print(f"[Split] Train: {len(train_s)} | Val: {len(val_s)} | Test: {len(test_s)}")
    return train_s, val_s, test_s


# ─────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (out.argmax(1) == y).sum().item()
        total      += y.size(0)
    return total_loss / len(loader), correct / total * 100


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out  = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()
            pred        = out.argmax(1)
            correct    += (pred == y).sum().item()
            total      += y.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return total_loss / len(loader), correct / total * 100, all_preds, all_labels


# ─────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("   SMART DEPTH VISION — CNN Training v2 (DAv2 Depth)")
    print("=" * 60)

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Device] Using: {device}")

    out_dir   = Path(MODEL_OUT)
    cache_dir = out_dir / "depth_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare data
    samples, n_2d, n_3d = prepare_data()
    train_s, val_s, test_s = split_data(samples)

    # Load DAv2 and pre-generate depth maps
    depth_model_dav2, processor = load_depth_model(device)
    all_samples = train_s + val_s + test_s
    pregenerate_depth_maps(all_samples, depth_model_dav2, processor, device, cache_dir)

    # Free DAv2 GPU memory before training
    del depth_model_dav2
    torch.cuda.empty_cache()
    print("\n[Memory] DAv2 unloaded — GPU memory freed for training")

    # Datasets
    train_ds = NYUDepthDAv2Dataset(train_s, cache_dir, augment=True)
    val_ds   = NYUDepthDAv2Dataset(val_s,   cache_dir, augment=False)
    test_ds  = NYUDepthDAv2Dataset(test_s,  cache_dir, augment=False)

    # Weighted sampler for class imbalance
    train_labels  = [s[2] for s in train_s]
    class_counts  = [train_labels.count(0), train_labels.count(1)]
    weights       = [1.0 / class_counts[l] for l in train_labels]
    sampler       = WeightedRandomSampler(weights, len(weights))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,   num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,   num_workers=0)

    # Model
    print("\n[Model] Building DepthAwareClassifier (MobileNetV2 + DAv2 Depth)...")
    model = DepthAwareClassifier(num_classes=2).to(device)

    total   = n_2d + n_3d
    w_2d    = total / (2 * n_2d)
    w_3d    = total / (2 * n_3d)
    weights_tensor = torch.tensor([w_2d, w_3d], dtype=torch.float32).to(device)
    criterion  = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer  = optim.Adam(model.parameters(), lr=LR)
    scheduler  = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    print(f"  Parameters    : {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Class weights : 2D={w_2d:.2f}, 3D={w_3d:.2f}")

    # Training
    print(f"\n[Training] {EPOCHS} epochs | Batch: {BATCH_SIZE} | LR: {LR}\n")

    best_val_acc = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss,   val_acc, _, _ = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(out_dir / "best_model_dav2.pth"))
            tag = " ← BEST"
        else:
            tag = ""

        print(f"  Epoch {epoch:2d}/{EPOCHS} | "
              f"Train: {train_acc:.1f}% | Val: {val_acc:.1f}% | "
              f"{elapsed:.1f}s{tag}")

    # Final test
    print("\n[Testing] Loading best model...")
    model.load_state_dict(torch.load(str(out_dir / "best_model_dav2.pth")))
    _, test_acc, preds, labels = eval_epoch(model, test_loader, criterion, device)

    tp = sum(1 for p,l in zip(preds,labels) if p==1 and l==1)
    tn = sum(1 for p,l in zip(preds,labels) if p==0 and l==0)
    fp = sum(1 for p,l in zip(preds,labels) if p==1 and l==0)
    fn = sum(1 for p,l in zip(preds,labels) if p==0 and l==1)

    precision = tp / (tp+fp) * 100 if (tp+fp) > 0 else 0
    recall    = tp / (tp+fn) * 100 if (tp+fn) > 0 else 0
    f1        = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0

    print("\n" + "=" * 60)
    print("         FINAL TEST RESULTS")
    print("=" * 60)
    print(f"  Test Accuracy  : {test_acc:.2f}%")
    print(f"  Precision      : {precision:.2f}%")
    print(f"  Recall         : {recall:.2f}%")
    print(f"  F1 Score       : {f1:.2f}%")
    print(f"\n  Confusion Matrix:")
    print(f"  TP={tp}  FN={fn}")
    print(f"  FP={fp}  TN={tn}")
    print(f"\n  Best Val Accuracy : {best_val_acc:.2f}%")
    print("=" * 60)
    print(f"\n  Previous CNN (sensor depth) : 88.89%")
    print(f"  New CNN (DAv2 depth)        : {test_acc:.2f}%")

    results = {
        "test_accuracy": round(test_acc, 2),
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1_score": round(f1, 2),
        "best_val_acc": round(best_val_acc, 2),
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "depth_model": DEPTH_MODEL_NAME,
        "training_history": history,
        "config": {
            "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "lr": LR, "img_size": IMG_SIZE,
            "train_samples": len(train_s),
            "val_samples": len(val_s),
            "test_samples": len(test_s)
        }
    }

    with open(str(out_dir / "training_results_dav2.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Saved] Model  → {out_dir}/best_model_dav2.pth")
    print(f"[Saved] Results→ {out_dir}/training_results_dav2.json")


if __name__ == "__main__":
    main()
