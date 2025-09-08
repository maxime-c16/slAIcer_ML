#!/usr/bin/env python3
"""
🚀 Splash Detection - Continue Training Script
==============================================
A streamlined script for continuing training with auto-labeled data.
Much faster than Jupyter notebooks with full multiprocessing support.

Usage:
    python continue_training.py --model checkpoints/splash_model_best.pt --data ./auto_labels --epochs 5

Features:
- ✅ Apple M4 MPS optimization
- ✅ Mixed precision training (AMP)  
- ✅ Parallel data loading (num_workers=4)
- ✅ Auto-labeled data preprocessing
- ✅ Continued training with lower learning rate
- ✅ Progress tracking and checkpointing
"""

import os
import sys
import argparse
import random
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any
import shutil

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import segmentation_models_pytorch as smp
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# Set random seeds for reproducibility
def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

set_seeds()

# Configuration
IMG_SIZE = 512
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
USE_AMP = True  # Mixed precision for speed

print(f"🔥 Device: {DEVICE}")
print(f"⚡️ Mixed Precision: {USE_AMP}")

# Data preprocessing functions
def preprocess_auto_labeled_data(auto_labels_path: str) -> List[Dict]:
    """
    Preprocess auto-labeled data by renaming 'frames' to 'images' directories
    and validating the structure.
    """
    auto_labels_path = Path(auto_labels_path)
    processed_datasets = []
    
    if not auto_labels_path.exists():
        print(f"❌ Auto-labels path {auto_labels_path} doesn't exist")
        return processed_datasets
    
    print(f"🔄 Preprocessing auto-labeled data in {auto_labels_path}")
    
    for subdir in auto_labels_path.iterdir():
        if not subdir.is_dir():
            continue
            
        frames_dir = subdir / "frames"
        images_dir = subdir / "images"
        masks_dir = subdir / "masks"
        
        # Rename frames to images if needed
        if frames_dir.exists() and not images_dir.exists():
            print(f"   🔄 Renaming {frames_dir} → {images_dir}")
            frames_dir.rename(images_dir)
        
        # Validate structure
        if images_dir.exists() and masks_dir.exists():
            image_count = len(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
            mask_count = len(list(masks_dir.glob("*.jpg")) + list(masks_dir.glob("*.png")))
            
            if image_count > 0 and mask_count > 0:
                processed_datasets.append({
                    'name': subdir.name,
                    'path': str(subdir),
                    'image_count': image_count,
                    'mask_count': mask_count
                })
                print(f"   ✅ {subdir.name}: {image_count} images, {mask_count} masks")
            else:
                print(f"   ⚠️  {subdir.name}: Empty dataset")
        else:
            print(f"   ❌ {subdir.name}: Missing images/ or masks/ directory")
    
    return processed_datasets

def load_dataset_pairs_multi(dataset_path: str) -> List[Tuple[Path, Path]]:
    """
    Load image-mask pairs from either single directory or multi-directory structure.
    Handles auto-labeled data with multiple subdirectories.
    """
    dataset_path = Path(dataset_path)
    pairs = []
    
    def load_pairs_from_single_dir(path: Path) -> List[Tuple[Path, Path]]:
        """Load pairs from a single directory with images/ and masks/ subdirs"""
        images_dir = path / "images"
        masks_dir = path / "masks"
        
        if not (images_dir.exists() and masks_dir.exists()):
            return []
        
        pairs = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for img_path in images_dir.iterdir():
            if img_path.suffix.lower() in image_extensions:
                # Try different mask naming patterns
                base_name = img_path.stem
                for mask_ext in ['.png', '.jpg', '.jpeg']:
                    mask_path = masks_dir / f"{base_name}{mask_ext}"
                    if mask_path.exists():
                        pairs.append((img_path, mask_path))
                        break
        
        return pairs
    
    # Check if this is a multi-directory structure (like auto_labels)
    subdirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    has_subdirs_with_images = any((d / "images").exists() for d in subdirs)
    
    if has_subdirs_with_images:
        # Multi-directory structure - process each subdirectory
        print(f"📁 Multi-directory structure detected in {dataset_path}")
        for subdir in subdirs:
            subdir_pairs = load_pairs_from_single_dir(subdir)
            pairs.extend(subdir_pairs)
            if subdir_pairs:
                print(f"   📊 {subdir.name}: {len(subdir_pairs)} pairs")
    else:
        # Single directory structure
        pairs = load_pairs_from_single_dir(dataset_path)
    
    print(f"✅ Total pairs loaded: {len(pairs)}")
    return pairs

# Data transforms
def get_train_transforms(img_size: int = IMG_SIZE):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.85, 1.15), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.RandomGamma(p=0.5),
        A.CLAHE(p=0.3),
        A.GaussNoise(var_limit=(5.0, 30.0), mean=0, p=0.3),
        A.Normalize(),
        ToTensorV2(),
    ])

def get_val_transforms(img_size: int = IMG_SIZE):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(),
        ToTensorV2(),
    ])

# Dataset class
class SplashSegDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], transforms=None):
        self.pairs = pairs
        self.transforms = transforms

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        
        # Load and convert images
        img = np.array(Image.open(img_path).convert('RGB'))
        mask = np.array(Image.open(mask_path).convert('L'))
        mask = (mask > 127).astype('float32')  # Binary mask
        
        # Apply transforms
        if self.transforms:
            augmented = self.transforms(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask'].unsqueeze(0).float()
        else:
            img = ToTensorV2()(image=img)['image']
            mask = torch.tensor(mask).unsqueeze(0).float()

        return img, mask

# Model creation
def create_model(encoder_name: str = 'resnet34', device=DEVICE):
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights='imagenet',
        in_channels=3,
        classes=1,
        activation=None
    )
    return model.to(device)

# Metrics
def dice_coefficient(pred, target, eps=1e-7):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    target = target.float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    return ((2 * inter + eps) / (union + eps)).mean().item()

def iou_score(pred, target, eps=1e-7):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    target = target.float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = (pred + target - pred*target).sum(dim=(1,2,3))
    return ((inter + eps) / (union + eps)).mean().item()

# Training functions
def train_one_epoch(model, dataloader, optimizer, criterion, scaler, device=DEVICE):
    """Train model for one epoch with mixed precision"""
    model.train()
    running_loss = 0.0
    dice_scores = []
    
    pbar = tqdm(dataloader, desc="Training")
    for imgs, masks in pbar:
        imgs, masks = imgs.to(device), masks.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass
        if USE_AMP and device.type == 'cuda':
            with torch.cuda.amp.autocast():
                preds = model(imgs)
                loss = criterion(preds, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # MPS doesn't support AMP, so use regular training
            preds = model(imgs)
            loss = criterion(preds, masks)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        dice_scores.append(dice_coefficient(preds, masks))
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'dice': f"{dice_scores[-1]:.4f}"
        })
    
    avg_loss = running_loss / len(dataloader)
    avg_dice = np.mean(dice_scores)
    return avg_loss, avg_dice

def validate_model(model, dataloader, criterion, device=DEVICE):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    dice_scores = []
    iou_scores = []
    
    with torch.no_grad():
        for imgs, masks in tqdm(dataloader, desc="Validating"):
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            loss = criterion(preds, masks)
            
            running_loss += loss.item()
            dice_scores.append(dice_coefficient(preds, masks))
            iou_scores.append(iou_score(preds, masks))
    
    avg_loss = running_loss / len(dataloader)
    avg_dice = np.mean(dice_scores)
    avg_iou = np.mean(iou_scores)
    
    return avg_loss, avg_dice, avg_iou

def continue_training(model_path: str, data_path: str, epochs: int = 5, 
                     batch_size: int = 8, learning_rate: float = 1e-5,
                     output_dir: str = "checkpoints"):
    """
    Continue training a pre-trained model with new auto-labeled data
    """
    print(f"\n🚀 Starting continued training")
    print(f"📂 Model: {model_path}")
    print(f"📁 Data: {data_path}")
    print(f"⏱️  Epochs: {epochs}")
    print(f"📦 Batch size: {batch_size}")
    print(f"📈 Learning rate: {learning_rate}")
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Preprocess auto-labeled data
    print(f"\n🔄 Preprocessing auto-labeled data...")
    processed_datasets = preprocess_auto_labeled_data(data_path)
    if not processed_datasets:
        print(f"❌ No valid datasets found in {data_path}")
        return
    
    # Load data pairs
    print(f"\n📊 Loading dataset pairs...")
    all_pairs = load_dataset_pairs_multi(data_path)
    if not all_pairs:
        print(f"❌ No image-mask pairs found")
        return
    
    # Split data (80% train, 20% val for continued training)
    random.shuffle(all_pairs)
    split_idx = int(0.8 * len(all_pairs))
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]
    
    print(f"📊 Data splits:")
    print(f"   Train: {len(train_pairs)} pairs")
    print(f"   Val:   {len(val_pairs)} pairs")
    
    # Create datasets and dataloaders
    print(f"\n⚡️ Creating data loaders...")
    train_dataset = SplashSegDataset(train_pairs, transforms=get_train_transforms())
    val_dataset = SplashSegDataset(val_pairs, transforms=get_val_transforms())
    
    # Use more workers for scripts (much faster than notebooks)
    num_workers = 4 if sys.platform != 'win32' else 0
    pin_memory = DEVICE.type == 'cuda'  # Only use pin_memory for CUDA, not MPS
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0
    )
    
    print(f"✅ Data loaders created (workers: {num_workers})")
    
    # Load pre-trained model
    print(f"\n🤖 Loading pre-trained model...")
    model = create_model('resnet34', device=DEVICE)
    
    if Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=DEVICE)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Loaded model from checkpoint")
        else:
            model.load_state_dict(checkpoint)
            print(f"✅ Loaded model weights")
    else:
        print(f"❌ Model file {model_path} not found")
        return
    
    # Setup training
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler() if USE_AMP and DEVICE.type == 'cuda' else None
    
    print(f"\n🏋️ Training setup complete!")
    print(f"   Criterion: BCEWithLogitsLoss")
    print(f"   Optimizer: AdamW (lr={learning_rate})")
    print(f"   Scheduler: ReduceLROnPlateau")
    print(f"   Mixed Precision: {USE_AMP and DEVICE.type == 'cuda'}")
    
    # Training loop
    best_dice = 0.0
    history = []
    
    print(f"\n🚀 Starting training loop...")
    for epoch in range(epochs):
        print(f"\n📅 Epoch {epoch + 1}/{epochs}")
        print("-" * 50)
        
        # Train
        train_loss, train_dice = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, DEVICE
        )
        
        # Validate
        val_loss, val_dice, val_iou = validate_model(
            model, val_loader, criterion, DEVICE
        )
        
        # Scheduler step
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr < old_lr:
            print(f"🔥 Learning rate reduced: {old_lr:.2e} → {new_lr:.2e}")
        
        # Log metrics
        print(f"\n📊 Epoch {epoch + 1} Results:")
        print(f"   Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
        print(f"   Val Loss:   {val_loss:.4f}, Val Dice:   {val_dice:.4f}, Val IoU: {val_iou:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_dice': val_dice,
            'val_iou': val_iou
        }
        
        # Save regular checkpoint
        checkpoint_path = output_dir / f"continued_epoch_{epoch + 1:02d}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            best_path = output_dir / "splash_model_continued_best.pt"
            torch.save(checkpoint, best_path)
            print(f"🏆 New best model! Dice: {best_dice:.4f} -> {best_path}")
        
        # Store history
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_dice': train_dice,
            'val_loss': val_loss,
            'val_dice': val_dice,
            'val_iou': val_iou
        })
    
    print(f"\n🎉 Training completed!")
    print(f"🏆 Best validation Dice: {best_dice:.4f}")
    print(f"💾 Best model saved to: {output_dir / 'splash_model_continued_best.pt'}")
    
    return history

def main():
    parser = argparse.ArgumentParser(description='Continue training splash detection model')
    parser.add_argument('--model', '-m', required=True, help='Path to pre-trained model (.pt file)')
    parser.add_argument('--data', '-d', required=True, help='Path to auto-labeled data directory')
    parser.add_argument('--epochs', '-e', type=int, default=5, help='Number of epochs (default: 5)')
    parser.add_argument('--batch-size', '-b', type=int, default=8, help='Batch size (default: 8)')
    parser.add_argument('--learning-rate', '-lr', type=float, default=1e-5, help='Learning rate (default: 1e-5)')
    parser.add_argument('--output', '-o', default='checkpoints', help='Output directory for checkpoints')
    
    args = parser.parse_args()
    
    print("🌊 Splash Detection - Continue Training")
    print("=" * 50)
    
    # Start training
    history = continue_training(
        model_path=args.model,
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_dir=args.output
    )
    
    if history:
        print(f"\n📈 Training History:")
        for record in history:
            print(f"   Epoch {record['epoch']}: "
                  f"Val Dice={record['val_dice']:.4f}, "
                  f"Val Loss={record['val_loss']:.4f}")

if __name__ == '__main__':
    main()
