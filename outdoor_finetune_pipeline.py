#!/usr/bin/env python3
"""
🌊 Outdoor Splash Detection - Domain Adaptation Pipeline
=====================================================
Complete pipeline for outdoor fine-tuning with domain adaptation techniques.

Features:
- 🎬 Raw video processing with auto-labeling (90-95% confidence)
- 🎯 Domain-specific augmentations for outdoor robustness
- 🏋️ Progressive fine-tuning with indoor knowledge preservation
- 📊 Real-time performance monitoring and analysis
- ⏸️ Kill switch and pause functionality
- 🔄 Checkpoint recovery and resume training
- 📈 Comprehensive statistics and breakdown

Usage:
    python outdoor_finetune_pipeline.py \
        --videos ./outdoor_videos \
        --model checkpoints/splash_model_final_best.pt \
        --indoor-data ./auto_labels \
        --confidence 0.92 \
        --epochs 5
"""

import os
import sys
import argparse
import signal
import time
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import shutil
import tempfile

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
import cv2
import xml.etree.ElementTree as ET


def mask_to_polygon(mask):
    """Convert binary mask to polygon coordinates for CVAT"""
    contours, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    polygons = []
    for contour in contours:
        # Simplify contour to reduce points
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        
        if len(approx) >= 3:  # Valid polygon needs at least 3 points
            # Flatten coordinates
            polygon = approx.reshape(-1, 2).tolist()
            polygons.append(polygon)
    
    return polygons


def create_cvat_annotation(video_name: str, frames_dir: Path, masks_dir: Path, output_path: Path):
    """Create CVAT-compatible XML annotation file using polygons (not RLE)"""
    frame_files = sorted(list(frames_dir.glob("*.jpg")))
    image_info_list = []
    
    for frame_idx, frame_file in enumerate(frame_files):
        mask_file = masks_dir / f"{frame_file.stem}.png"
        
        if mask_file.exists():
            # Read mask
            mask = cv2.imread(str(mask_file), 0)
            if mask is not None and mask.max() > 0:
                # Convert mask to binary
                binary_mask = (mask > 127).astype(np.uint8)
                
                # Convert to polygons
                polygons = mask_to_polygon(binary_mask)
                
                if polygons:  # Only add if we have valid polygons
                    # Get image dimensions
                    img = cv2.imread(str(frame_file))
                    height, width = img.shape[:2]
                    
                    image_info = {
                        'name': frame_file.name,
                        'width': width,
                        'height': height,
                        'frame_number': frame_idx,
                        'polygons': polygons
                    }
                    image_info_list.append(image_info)
    
    # Create XML using the same function as splash.py
    create_cvat_xml_annotation(image_info_list, output_path, class_name='splash')


def create_cvat_xml_annotation(image_info_list, output_path, class_name='splash', video_info=None):
    """Create CVAT-compatible XML annotation file with proper frame ordering"""
    # Create root element
    annotations = ET.Element("annotations")
    
    # Add version info
    version = ET.SubElement(annotations, "version")
    version.text = "1.1"
    
    # Add meta information
    meta = ET.SubElement(annotations, "meta")
    
    task = ET.SubElement(meta, "task")
    
    # Task info
    id_elem = ET.SubElement(task, "id")
    id_elem.text = "1"
    
    name_elem = ET.SubElement(task, "name")
    name_elem.text = "Splash Auto-labelling (Deep Learning)"
    
    # Add video info if available
    if video_info:
        segments = ET.SubElement(task, "segments")
        segment = ET.SubElement(segments, "segment")
        
        segment_id = ET.SubElement(segment, "id")
        segment_id.text = "1"
        
        start_frame = ET.SubElement(segment, "start")
        start_frame.text = "0"
        
        stop_frame = ET.SubElement(segment, "stop")
        stop_frame.text = str(video_info.get('total_frames', len(image_info_list) - 1))
        
        url = ET.SubElement(segment, "url")
        url.text = video_info.get('video_name', 'video')
    
    # Labels
    labels = ET.SubElement(task, "labels")
    label = ET.SubElement(labels, "label")
    
    label_name = ET.SubElement(label, "name")
    label_name.text = class_name
    
    label_color = ET.SubElement(label, "color")
    label_color.text = "#ff0000"
    
    # Sort image_info_list by frame number to ensure proper ordering
    sorted_images = sorted(image_info_list, key=lambda x: x.get('frame_number', 0))
    
    # Add images and annotations
    for idx, image_info in enumerate(sorted_images):
        image_elem = ET.SubElement(annotations, "image")
        
        # Use frame number as ID for proper ordering
        frame_number = image_info.get('frame_number', idx)
        image_elem.set("id", str(frame_number))
        image_elem.set("name", image_info['name'])
        image_elem.set("width", str(image_info['width']))
        image_elem.set("height", str(image_info['height']))
        
        # Add frame-specific attributes
        if 'timestamp' in image_info:
            image_elem.set("timestamp", f"{image_info['timestamp']:.3f}")
        
        # Add polygons for this image
        for poly_idx, polygon in enumerate(image_info['polygons']):
            polygon_elem = ET.SubElement(image_elem, "polygon")
            polygon_elem.set("label", class_name)
            polygon_elem.set("points", ";".join([f"{x},{y}" for x, y in polygon]))
            polygon_elem.set("z_order", "0")
    
    # Write XML file
    tree = ET.ElementTree(annotations)
    tree.write(output_path, encoding='utf-8', xml_declaration=True)
    print(f"✅ Created CVAT annotation: {output_path}")


def mask_to_rle(mask):
    """Convert binary mask to RLE format"""
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


def ask_user_continue(phase_name: str, description: str = "") -> bool:
    """Ask user if they want to continue to the next phase"""
    print(f"\n{'='*60}")
    print(f"🔄 PHASE COMPLETED: {phase_name}")
    if description:
        print(f"📝 {description}")
    print(f"{'='*60}")
    
    while True:
        response = input(f"\n➡️  Continue to next phase? (y/n/status): ").lower().strip()
        if response in ['y', 'yes']:
            return True
        elif response in ['n', 'no']:
            print("❌ Pipeline stopped by user")
            return False
        elif response == 'status':
            print(f"📍 Current phase: {phase_name}")
            print(f"🎯 Available commands: y/yes (continue), n/no (stop), status (show current phase)")
        else:
            print("❓ Please enter 'y' (yes), 'n' (no), or 'status'")

# Global flags for control
PAUSE_TRAINING = False
KILL_TRAINING = False
CURRENT_PHASE = "Initializing"

def signal_handler(signum, frame):
    """Handle interrupt signals"""
    global KILL_TRAINING
    print(f"\n\n⚠️  Signal {signum} received! Gracefully stopping...")
    KILL_TRAINING = True

def setup_signal_handlers():
    """Setup signal handlers for graceful shutdown"""
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

def pause_handler():
    """Interactive pause/resume handler"""
    global PAUSE_TRAINING, KILL_TRAINING
    while not KILL_TRAINING:
        try:
            command = input().strip().lower()
            if command == 'pause':
                PAUSE_TRAINING = True
                print("⏸️  Training paused. Type 'resume' to continue or 'quit' to stop.")
            elif command == 'resume':
                PAUSE_TRAINING = False
                print("▶️  Training resumed.")
            elif command in ['quit', 'stop', 'kill']:
                KILL_TRAINING = True
                print("🛑 Training will stop after current batch.")
            elif command == 'status':
                print(f"📊 Current phase: {CURRENT_PHASE}")
                print(f"⏸️  Paused: {PAUSE_TRAINING}")
        except EOFError:
            break
        except KeyboardInterrupt:
            KILL_TRAINING = True
            break

# Configuration
IMG_SIZE = 512
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
USE_AMP = True

print(f"🔥 Device: {DEVICE}")
print(f"⚡️ Mixed Precision: {USE_AMP}")

# Set random seeds
def set_seeds(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

set_seeds()

# Video processing functions
def extract_frames(video_path: Path, output_dir: Path, frame_interval: int = 1):
    """Extract frames from video with specified interval"""
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    frames_extracted = 0
    frame_idx = 0
    
    print(f"📹 Video: {video_path.name}")
    print(f"   📊 Total frames: {frame_count}, FPS: {fps:.2f}")
    
    with tqdm(total=frame_count, desc="Extracting frames") as pbar:
        while True:
            if KILL_TRAINING:
                break
                
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % frame_interval == 0:
                frame_filename = f"frame_{frame_idx:06d}.jpg"
                frame_path = output_dir / frame_filename
                cv2.imwrite(str(frame_path), frame)
                frames_extracted += 1
            
            frame_idx += 1
            pbar.update(1)
    
    cap.release()
    print(f"✅ Extracted {frames_extracted} frames")
    return frames_extracted

def create_model(encoder_name: str = 'resnet34', device=DEVICE):
    """Create U-Net model"""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights='imagenet',
        in_channels=3,
        classes=1,
        activation=None
    )
    return model.to(device)

def load_model(model_path: str):
    """Load trained model from checkpoint"""
    model = create_model(device=DEVICE)
    
    if Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Model loaded from checkpoint")
        else:
            model.load_state_dict(checkpoint)
            print(f"✅ Model loaded from weights")
        
        model.eval()
        return model
    else:
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

def predict_masks(model, frames_dir: Path, masks_dir: Path, confidence_threshold: float = 0.9):
    """Predict masks for frames with high confidence filtering"""
    masks_dir.mkdir(parents=True, exist_ok=True)
    
    transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(),
        ToTensorV2(),
    ])
    
    frame_files = list(frames_dir.glob("*.jpg")) + list(frames_dir.glob("*.png"))
    high_confidence_count = 0
    
    model.eval()
    with torch.no_grad():
        for frame_path in tqdm(frame_files, desc="Predicting masks"):
            if KILL_TRAINING:
                break
                
            # Load and preprocess image
            img = np.array(Image.open(frame_path).convert('RGB'))
            original_size = img.shape[:2]
            
            transformed = transform(image=img)
            img_tensor = transformed['image'].unsqueeze(0).to(DEVICE)
            
            # Predict
            pred = model(img_tensor)
            pred_prob = torch.sigmoid(pred).cpu().numpy()[0, 0]
            
            # Check confidence
            max_confidence = pred_prob.max()
            
            if max_confidence >= confidence_threshold:
                # Convert to binary mask
                mask = (pred_prob > 0.5).astype(np.uint8) * 255
                
                # Resize back to original size
                mask_resized = cv2.resize(mask, (original_size[1], original_size[0]), 
                                        interpolation=cv2.INTER_NEAREST)
                
                # Save mask
                mask_filename = frame_path.stem + ".png"
                mask_path = masks_dir / mask_filename
                cv2.imwrite(str(mask_path), mask_resized)
                
                high_confidence_count += 1
    
    print(f"✅ Generated {high_confidence_count} high-confidence masks ({confidence_threshold*100:.0f}%+ confidence)")
    return high_confidence_count

def process_videos(videos_path: Path, model_path: str, output_dir: Path, 
                  confidence_threshold: float = 0.9, frame_interval: int = 1):
    """Process all videos in directory"""
    global CURRENT_PHASE
    CURRENT_PHASE = "Video Processing"
    
    model = load_model(model_path)
    
    video_stats = []
    total_frames = 0
    total_masks = 0
    
    # Find all video files
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}
    if videos_path.is_file():
        video_files = [videos_path]
    else:
        video_files = [f for f in videos_path.rglob("*") if f.suffix.lower() in video_extensions]
    
    print(f"🎬 Found {len(video_files)} videos to process")
    
    for video_path in video_files:
        if KILL_TRAINING:
            break
            
        video_name = video_path.stem
        video_output_dir = output_dir / video_name
        frames_dir = video_output_dir / "frames"
        masks_dir = video_output_dir / "masks"
        
        print(f"\n🎬 Processing: {video_name}")
        
        # Extract frames
        num_frames = extract_frames(video_path, frames_dir, frame_interval)
        total_frames += num_frames
        
        if KILL_TRAINING:
            break
            
        # Generate masks
        num_masks = predict_masks(model, frames_dir, masks_dir, confidence_threshold)
        total_masks += num_masks
        
        # Create CVAT XML annotation
        xml_path = video_output_dir / f"{video_name}_annotations.xml"
        create_cvat_annotation(video_name, frames_dir, masks_dir, xml_path)
        
        # Statistics
        detection_rate = (num_masks / num_frames * 100) if num_frames > 0 else 0
        video_stats.append({
            'name': video_name,
            'frames': num_frames,
            'masks': num_masks,
            'detection_rate': detection_rate
        })
        
        print(f"📊 {video_name}: {num_masks}/{num_frames} frames ({detection_rate:.1f}% detection rate)")
    
    return video_stats, total_frames, total_masks

# Data loading functions
def load_dataset_pairs(dataset_path: Path) -> List[Tuple[Path, Path]]:
    """Load image-mask pairs from dataset directory"""
    pairs = []
    
    def load_pairs_from_single_dir(path: Path) -> List[Tuple[Path, Path]]:
        frames_dir = path / "frames"
        images_dir = path / "images" 
        masks_dir = path / "masks"
        
        # Use frames if it exists, otherwise images
        source_dir = frames_dir if frames_dir.exists() else images_dir
        
        if not (source_dir.exists() and masks_dir.exists()):
            return []
        
        pairs = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for img_path in source_dir.iterdir():
            if img_path.suffix.lower() in image_extensions:
                base_name = img_path.stem
                for mask_ext in ['.png', '.jpg', '.jpeg']:
                    mask_path = masks_dir / f"{base_name}{mask_ext}"
                    if mask_path.exists():
                        pairs.append((img_path, mask_path))
                        break
        
        return pairs
    
    # Check if multi-directory structure
    subdirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    has_subdirs_with_images = any((d / "images").exists() or (d / "frames").exists() for d in subdirs)
    
    if has_subdirs_with_images:
        print(f"📁 Multi-directory structure detected")
        for subdir in subdirs:
            subdir_pairs = load_pairs_from_single_dir(subdir)
            pairs.extend(subdir_pairs)
            if subdir_pairs:
                print(f"   📊 {subdir.name}: {len(subdir_pairs)} pairs")
    else:
        pairs = load_pairs_from_single_dir(dataset_path)
    
    return pairs

# Outdoor-specific augmentations
def get_outdoor_train_transforms(img_size: int = IMG_SIZE):
    """Advanced outdoor-specific augmentations"""
    return A.Compose([
        A.Resize(img_size, img_size),
        
        # Lighting variations (outdoor specific)
        A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.7),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.6),
        A.RandomGamma(gamma_limit=(70, 130), p=0.5),
        A.CLAHE(clip_limit=4.0, p=0.4),
        
        # Camera shake and motion simulation
        A.MotionBlur(blur_limit=7, p=0.4),
        A.GaussianBlur(blur_limit=3, p=0.3),
        A.OpticalDistortion(distort_limit=0.1, shift_limit=0.05, p=0.3),
        
        # Weather and environmental effects
        A.GaussNoise(var_limit=(10, 50), p=0.5),
        A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
        A.Emboss(alpha=(0.2, 0.5), strength=(0.2, 0.7), p=0.2),
        
        # Geometric variations (handheld camera)
        A.HorizontalFlip(p=0.5),
        A.Affine(
            scale=(0.8, 1.2), 
            translate_percent=(-0.1, 0.1), 
            rotate=(-25, 25),
            shear=(-10, 10),
            p=0.6
        ),
        A.Perspective(scale=(0.05, 0.1), p=0.3),
        
        # Final normalization
        A.Normalize(),
        ToTensorV2(),
    ])

def get_val_transforms(img_size: int = IMG_SIZE):
    """Validation transforms"""
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(),
        ToTensorV2(),
    ])

# Dataset class
class OutdoorSplashDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], transforms=None, domain_label: str = "unknown"):
        self.pairs = pairs
        self.transforms = transforms
        self.domain_label = domain_label

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        
        # Load images
        img = np.array(Image.open(img_path).convert('RGB'))
        mask = np.array(Image.open(mask_path).convert('L'))
        mask = (mask > 127).astype('float32')
        
        # Apply transforms
        if self.transforms:
            augmented = self.transforms(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask'].unsqueeze(0).float()
        else:
            img = ToTensorV2()(image=img)['image']
            mask = torch.tensor(mask).unsqueeze(0).float()

        return img, mask

# Metrics and evaluation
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

def domain_adaptive_loss(pred_indoor, pred_outdoor, target_indoor, target_outdoor, 
                        indoor_weight=0.4, outdoor_weight=0.6):
    """Domain-adaptive loss function"""
    criterion = nn.BCEWithLogitsLoss()
    
    indoor_loss = criterion(pred_indoor, target_indoor) if len(pred_indoor) > 0 else 0
    outdoor_loss = criterion(pred_outdoor, target_outdoor) if len(pred_outdoor) > 0 else 0
    
    return indoor_weight * indoor_loss + outdoor_weight * outdoor_loss

# Training functions
def train_one_epoch_adaptive(model, indoor_loader, outdoor_loader, optimizer, scaler, device=DEVICE):
    """Train with domain adaptation"""
    global PAUSE_TRAINING, KILL_TRAINING, CURRENT_PHASE
    CURRENT_PHASE = "Training"
    
    model.train()
    running_loss = 0.0
    dice_scores = []
    
    # Create iterators
    indoor_iter = iter(indoor_loader) if indoor_loader else None
    outdoor_iter = iter(outdoor_loader) if outdoor_loader else None
    
    # Calculate total batches
    total_batches = (len(indoor_loader) if indoor_loader else 0) + (len(outdoor_loader) if outdoor_loader else 0)
    
    pbar = tqdm(total=total_batches, desc="Training (Domain Adaptive)")
    batch_count = 0
    
    while batch_count < total_batches and not KILL_TRAINING:
        # Handle pause
        while PAUSE_TRAINING and not KILL_TRAINING:
            time.sleep(1)
        
        if KILL_TRAINING:
            break
            
        # Alternate between indoor and outdoor batches
        indoor_batch = None
        outdoor_batch = None
        
        # Get indoor batch
        if indoor_iter:
            try:
                indoor_imgs, indoor_masks = next(indoor_iter)
                indoor_batch = (indoor_imgs.to(device), indoor_masks.to(device))
            except StopIteration:
                indoor_iter = None
        
        # Get outdoor batch
        if outdoor_iter:
            try:
                outdoor_imgs, outdoor_masks = next(outdoor_iter)
                outdoor_batch = (outdoor_imgs.to(device), outdoor_masks.to(device))
            except StopIteration:
                outdoor_iter = None
        
        if indoor_batch is None and outdoor_batch is None:
            break
        
        optimizer.zero_grad()
        
        # Forward pass with domain adaptation
        total_loss = 0
        
        if indoor_batch is not None:
            indoor_imgs, indoor_masks = indoor_batch
            indoor_preds = model(indoor_imgs)
            indoor_loss = nn.BCEWithLogitsLoss()(indoor_preds, indoor_masks)
            total_loss += 0.4 * indoor_loss  # Lower weight for indoor (preserve knowledge)
            dice_scores.append(dice_coefficient(indoor_preds, indoor_masks))
        
        if outdoor_batch is not None:
            outdoor_imgs, outdoor_masks = outdoor_batch
            outdoor_preds = model(outdoor_imgs)
            outdoor_loss = nn.BCEWithLogitsLoss()(outdoor_preds, outdoor_masks)
            total_loss += 0.6 * outdoor_loss  # Higher weight for outdoor (learn new domain)
            dice_scores.append(dice_coefficient(outdoor_preds, outdoor_masks))
        
        # Backward pass
        if USE_AMP and device.type == 'cuda':
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            optimizer.step()
        
        running_loss += total_loss.item()
        batch_count += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{total_loss.item():.4f}",
            'dice': f"{np.mean(dice_scores[-10:]):.4f}" if dice_scores else "0.0000"
        })
        pbar.update(1)
    
    pbar.close()
    
    avg_loss = running_loss / max(batch_count, 1)
    avg_dice = np.mean(dice_scores) if dice_scores else 0.0
    
    return avg_loss, avg_dice

def validate_model_domains(model, indoor_loader, outdoor_loader, device=DEVICE):
    """Validate on both domains separately"""
    global CURRENT_PHASE
    CURRENT_PHASE = "Validation"
    
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    
    results = {}
    
    # Validate indoor
    if indoor_loader:
        indoor_loss = 0.0
        indoor_dice = []
        indoor_iou = []
        
        with torch.no_grad():
            for imgs, masks in tqdm(indoor_loader, desc="Validating Indoor"):
                if KILL_TRAINING:
                    break
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                loss = criterion(preds, masks)
                
                indoor_loss += loss.item()
                indoor_dice.append(dice_coefficient(preds, masks))
                indoor_iou.append(iou_score(preds, masks))
        
        results['indoor'] = {
            'loss': indoor_loss / len(indoor_loader),
            'dice': np.mean(indoor_dice),
            'iou': np.mean(indoor_iou)
        }
    
    # Validate outdoor
    if outdoor_loader:
        outdoor_loss = 0.0
        outdoor_dice = []
        outdoor_iou = []
        
        with torch.no_grad():
            for imgs, masks in tqdm(outdoor_loader, desc="Validating Outdoor"):
                if KILL_TRAINING:
                    break
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                loss = criterion(preds, masks)
                
                outdoor_loss += loss.item()
                outdoor_dice.append(dice_coefficient(preds, masks))
                outdoor_iou.append(iou_score(preds, masks))
        
        results['outdoor'] = {
            'loss': outdoor_loss / len(outdoor_loader),
            'dice': np.mean(outdoor_dice),
            'iou': np.mean(outdoor_iou)
        }
    
    return results

def save_training_stats(stats_file: Path, epoch: int, train_metrics: dict, val_metrics: dict, 
                       video_stats: list, lr: float):
    """Save comprehensive training statistics"""
    stats = {
        'timestamp': datetime.now().isoformat(),
        'epoch': epoch,
        'learning_rate': lr,
        'training': train_metrics,
        'validation': val_metrics,
        'video_processing': video_stats
    }
    
    # Load existing stats if file exists
    all_stats = []
    if stats_file.exists():
        try:
            with open(stats_file, 'r') as f:
                all_stats = json.load(f)
        except:
            all_stats = []
    
    all_stats.append(stats)
    
    with open(stats_file, 'w') as f:
        json.dump(all_stats, f, indent=2)

def print_comprehensive_analysis(epoch: int, train_metrics: dict, val_metrics: dict, 
                               video_stats: list, best_dice: float):
    """Print detailed analysis"""
    print(f"\n{'='*60}")
    print(f"📊 EPOCH {epoch} - COMPREHENSIVE ANALYSIS")
    print(f"{'='*60}")
    
    # Training metrics
    print(f"\n🏋️ TRAINING METRICS:")
    print(f"   Loss: {train_metrics.get('loss', 0):.4f}")
    print(f"   Dice: {train_metrics.get('dice', 0):.4f}")
    
    # Validation metrics by domain
    print(f"\n🎯 VALIDATION METRICS:")
    
    if 'indoor' in val_metrics:
        indoor = val_metrics['indoor']
        print(f"   🏠 INDOOR DOMAIN:")
        print(f"      Loss: {indoor['loss']:.4f}")
        print(f"      Dice: {indoor['dice']:.4f} ({indoor['dice']*100:.1f}%)")
        print(f"      IoU:  {indoor['iou']:.4f}")
    
    if 'outdoor' in val_metrics:
        outdoor = val_metrics['outdoor']
        print(f"   🌊 OUTDOOR DOMAIN:")
        print(f"      Loss: {outdoor['loss']:.4f}")
        print(f"      Dice: {outdoor['dice']:.4f} ({outdoor['dice']*100:.1f}%)")
        print(f"      IoU:  {outdoor['iou']:.4f}")
        
        # Performance gap analysis
        if 'indoor' in val_metrics:
            gap = val_metrics['indoor']['dice'] - outdoor['dice']
            print(f"   📊 DOMAIN GAP: {gap:.4f} ({gap*100:.1f}%)")
            if gap < 0.05:
                print(f"      ✅ Excellent domain adaptation!")
            elif gap < 0.10:
                print(f"      👍 Good domain adaptation")
            else:
                print(f"      ⚠️  Large domain gap - needs more outdoor data")
    
    # Video processing stats
    if video_stats:
        print(f"\n🎬 VIDEO PROCESSING STATISTICS:")
        total_frames = sum(v['frames'] for v in video_stats)
        total_masks = sum(v['masks'] for v in video_stats)
        avg_detection = np.mean([v['detection_rate'] for v in video_stats])
        
        print(f"   📊 Total videos: {len(video_stats)}")
        print(f"   🖼️  Total frames: {total_frames}")
        print(f"   🎯 Total masks: {total_masks}")
        print(f"   📈 Avg detection rate: {avg_detection:.1f}%")
        
        # Top and bottom performers
        sorted_videos = sorted(video_stats, key=lambda x: x['detection_rate'], reverse=True)
        print(f"   🏆 Best performer: {sorted_videos[0]['name']} ({sorted_videos[0]['detection_rate']:.1f}%)")
        print(f"   ⚠️  Worst performer: {sorted_videos[-1]['name']} ({sorted_videos[-1]['detection_rate']:.1f}%)")
    
    # Best model tracking
    print(f"\n🏆 BEST MODEL TRACKING:")
    print(f"   Current best Dice: {best_dice:.4f} ({best_dice*100:.1f}%)")
    
    print(f"\n{'='*60}")

def outdoor_finetune_pipeline(videos_path: str, model_path: str, indoor_data_path: str,
                            output_dir: str = "outdoor_training", confidence: float = 0.92,
                            epochs: int = 5, batch_size: int = 6, learning_rate: float = 2e-6):
    """Complete outdoor fine-tuning pipeline"""
    global CURRENT_PHASE, KILL_TRAINING
    
    setup_signal_handlers()
    
    # Start interactive control thread
    control_thread = threading.Thread(target=pause_handler, daemon=True)
    control_thread.start()
    
    print("🎯 Interactive Controls:")
    print("   Type 'pause' to pause training")
    print("   Type 'resume' to resume training") 
    print("   Type 'quit' to stop training")
    print("   Type 'status' to check current phase")
    print("=" * 50)
    
    try:
        videos_path = Path(videos_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Phase 1: Video processing and auto-labeling
        CURRENT_PHASE = "Video Processing & Auto-labeling"
        print(f"\n🎬 PHASE 1: Video processing with {confidence*100:.0f}% confidence threshold")
        
        outdoor_data_dir = output_dir / "outdoor_auto_labeled"
        video_stats, total_frames, total_masks = process_videos(
            videos_path, model_path, outdoor_data_dir, confidence
        )
        
        if KILL_TRAINING:
            print("🛑 Training stopped during video processing")
            return
        
        print(f"\n📊 Video processing completed:")
        print(f"   🎬 Videos processed: {len(video_stats)}")
        print(f"   🖼️  Total frames: {total_frames}")
        print(f"   🎯 High-confidence masks: {total_masks}")
        print(f"   📈 Overall detection rate: {(total_masks/total_frames*100):.1f}%")
        
        # Interactive pause after video processing
        if not ask_user_continue("Video Processing & Auto-labeling", 
                                f"Generated {total_masks} masks from {total_frames} frames with CVAT XML annotations"):
            return
        
        # Phase 2: Data loading and preparation
        CURRENT_PHASE = "Data Loading & Preparation"
        print(f"\n📊 PHASE 2: Data loading and preparation")
        
        # Load indoor data
        indoor_pairs = load_dataset_pairs(Path(indoor_data_path))
        print(f"🏠 Indoor data: {len(indoor_pairs)} pairs")
        
        # Load outdoor data
        outdoor_pairs = load_dataset_pairs(outdoor_data_dir)
        print(f"🌊 Outdoor data: {len(outdoor_pairs)} pairs")
        
        if len(outdoor_pairs) < 50:
            print(f"⚠️  Warning: Only {len(outdoor_pairs)} outdoor pairs found. Consider lowering confidence threshold.")
        
        # Create datasets with domain-specific augmentations
        indoor_train_dataset = OutdoorSplashDataset(
            indoor_pairs[:int(0.8*len(indoor_pairs))], 
            transforms=get_val_transforms(),  # Less aggressive for indoor
            domain_label="indoor"
        )
        indoor_val_dataset = OutdoorSplashDataset(
            indoor_pairs[int(0.8*len(indoor_pairs)):],
            transforms=get_val_transforms(),
            domain_label="indoor"
        )
        
        outdoor_train_dataset = OutdoorSplashDataset(
            outdoor_pairs[:int(0.8*len(outdoor_pairs))],
            transforms=get_outdoor_train_transforms(),  # Aggressive for outdoor
            domain_label="outdoor"
        )
        outdoor_val_dataset = OutdoorSplashDataset(
            outdoor_pairs[int(0.8*len(outdoor_pairs)):],
            transforms=get_val_transforms(),
            domain_label="outdoor"
        )
        
        # Create data loaders
        num_workers = 4 if sys.platform != 'win32' else 0
        pin_memory = DEVICE.type == 'cuda'
        
        indoor_train_loader = DataLoader(
            indoor_train_dataset, batch_size=batch_size//2, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory
        ) if len(indoor_train_dataset) > 0 else None
        
        outdoor_train_loader = DataLoader(
            outdoor_train_dataset, batch_size=batch_size//2, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory
        ) if len(outdoor_train_dataset) > 0 else None
        
        indoor_val_loader = DataLoader(
            indoor_val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        ) if len(indoor_val_dataset) > 0 else None
        
        outdoor_val_loader = DataLoader(
            outdoor_val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        ) if len(outdoor_val_dataset) > 0 else None
        
        print(f"✅ Data loaders created")
        print(f"   🏠 Indoor: {len(indoor_train_dataset)} train, {len(indoor_val_dataset)} val")
        print(f"   🌊 Outdoor: {len(outdoor_train_dataset)} train, {len(outdoor_val_dataset)} val")
        
        # Interactive pause after data preparation
        if not ask_user_continue("Data Loading & Preparation", 
                                f"Prepared {len(indoor_pairs)} indoor + {len(outdoor_pairs)} outdoor training pairs"):
            return
        
        # Phase 3: Model setup and training
        CURRENT_PHASE = "Model Setup"
        print(f"\n🤖 PHASE 3: Model setup and domain-adaptive training")
        
        model = load_model(model_path)
        
        # Conservative optimization for fine-tuning
        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
        scaler = torch.cuda.amp.GradScaler() if USE_AMP and DEVICE.type == 'cuda' else None
        
        print(f"🏋️ Training setup:")
        print(f"   Learning rate: {learning_rate}")
        print(f"   Batch size: {batch_size}")
        print(f"   Epochs: {epochs}")
        print(f"   Weight decay: 1e-5")
        
        # Interactive pause before training
        if not ask_user_continue("Model Setup", 
                                f"Ready to start domain-adaptive training for {epochs} epochs"):
            return
        
        # Training loop
        best_outdoor_dice = 0.0
        best_overall_dice = 0.0
        training_history = []
        stats_file = output_dir / "training_stats.json"
        
        print(f"\n🚀 PHASE 4: Domain-adaptive training")
        
        for epoch in range(epochs):
            if KILL_TRAINING:
                break
                
            print(f"\n📅 Epoch {epoch + 1}/{epochs}")
            print("-" * 50)
            
            # Training
            train_loss, train_dice = train_one_epoch_adaptive(
                model, indoor_train_loader, outdoor_train_loader, 
                optimizer, scaler, DEVICE
            )
            
            if KILL_TRAINING:
                break
            
            # Validation
            val_results = validate_model_domains(
                model, indoor_val_loader, outdoor_val_loader, DEVICE
            )
            
            if KILL_TRAINING:
                break
            
            # Scheduler step (use outdoor loss if available, otherwise combined)
            if 'outdoor' in val_results:
                scheduler_loss = val_results['outdoor']['loss']
            elif 'indoor' in val_results:
                scheduler_loss = val_results['indoor']['loss']
            else:
                scheduler_loss = train_loss
                
            old_lr = optimizer.param_groups[0]['lr']
            scheduler.step(scheduler_loss)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr < old_lr:
                print(f"🔥 Learning rate reduced: {old_lr:.2e} → {new_lr:.2e}")
            
            # Calculate overall performance
            if 'outdoor' in val_results and 'indoor' in val_results:
                overall_dice = (val_results['indoor']['dice'] + val_results['outdoor']['dice']) / 2
            elif 'outdoor' in val_results:
                overall_dice = val_results['outdoor']['dice']
            elif 'indoor' in val_results:
                overall_dice = val_results['indoor']['dice']
            else:
                overall_dice = 0.0
            
            # Save checkpoints
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'train_dice': train_dice,
                'val_results': val_results,
                'overall_dice': overall_dice
            }
            
            # Regular checkpoint
            checkpoint_path = output_dir / f"outdoor_epoch_{epoch + 1:02d}.pt"
            torch.save(checkpoint, checkpoint_path)
            
            # Best outdoor model
            if 'outdoor' in val_results and val_results['outdoor']['dice'] > best_outdoor_dice:
                best_outdoor_dice = val_results['outdoor']['dice']
                best_outdoor_path = output_dir / "best_outdoor_model.pt"
                torch.save(checkpoint, best_outdoor_path)
                print(f"🏆 New best outdoor model! Dice: {best_outdoor_dice:.4f}")
            
            # Best overall model
            if overall_dice > best_overall_dice:
                best_overall_dice = overall_dice
                best_overall_path = output_dir / "best_overall_model.pt"
                torch.save(checkpoint, best_overall_path)
                print(f"🌟 New best overall model! Dice: {best_overall_dice:.4f}")
            
            # Save statistics
            train_metrics = {'loss': train_loss, 'dice': train_dice}
            save_training_stats(stats_file, epoch + 1, train_metrics, val_results, 
                              video_stats, new_lr)
            
            # Print comprehensive analysis
            print_comprehensive_analysis(epoch + 1, train_metrics, val_results, 
                                       video_stats, best_overall_dice)
            
            # Store history
            training_history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_dice': train_dice,
                'val_results': val_results,
                'overall_dice': overall_dice
            })
        
        # Final summary
        if not KILL_TRAINING:
            print(f"\n🎉 OUTDOOR FINE-TUNING COMPLETED!")
            print(f"{'='*60}")
            print(f"🏆 FINAL RESULTS:")
            print(f"   Best outdoor Dice: {best_outdoor_dice:.4f} ({best_outdoor_dice*100:.1f}%)")
            print(f"   Best overall Dice: {best_overall_dice:.4f} ({best_overall_dice*100:.1f}%)")
            print(f"💾 SAVED MODELS:")
            print(f"   Best outdoor: {output_dir / 'best_outdoor_model.pt'}")
            print(f"   Best overall: {output_dir / 'best_overall_model.pt'}")
            print(f"📊 TRAINING STATS: {stats_file}")
            print(f"{'='*60}")
            
            # Final interactive pause to review results
            ask_user_continue("Domain-Adaptive Training", 
                            f"Training completed! Best overall Dice: {best_overall_dice:.1f}%")
        else:
            print(f"\n🛑 Training stopped by user")
            
        return training_history
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        raise
    finally:
        KILL_TRAINING = True

def main():
    parser = argparse.ArgumentParser(description='Outdoor domain adaptation pipeline')
    parser.add_argument('--videos', '-v', required=True, help='Path to outdoor videos or video directory')
    parser.add_argument('--model', '-m', required=True, help='Path to trained model (.pt file)')
    parser.add_argument('--indoor-data', '-id', required=True, help='Path to indoor training data')
    parser.add_argument('--output', '-o', default='outdoor_training', help='Output directory')
    parser.add_argument('--confidence', '-c', type=float, default=0.92, help='Confidence threshold (0.9-0.95)')
    parser.add_argument('--epochs', '-e', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', type=int, default=6, help='Batch size')
    parser.add_argument('--learning-rate', '-lr', type=float, default=2e-6, help='Learning rate')
    parser.add_argument('--frame-interval', '-fi', type=int, default=1, help='Frame extraction interval')
    
    args = parser.parse_args()
    
    print("🌊 Outdoor Splash Detection - Domain Adaptation Pipeline")
    print("=" * 60)
    
    history = outdoor_finetune_pipeline(
        videos_path=args.videos,
        model_path=args.model,
        indoor_data_path=args.indoor_data,
        output_dir=args.output,
        confidence=args.confidence,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )

if __name__ == '__main__':
    main()
