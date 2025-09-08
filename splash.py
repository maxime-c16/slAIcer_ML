import os
import cv2
import torch
import argparse
import torchvision.transforms as T
from torch.nn import functional as F
from pathlib import Path
from tqdm import tqdm
from torchvision.io import read_image
import segmentation_models_pytorch as smp
import numpy as np

# -------- CONFIG --------
INPUT_SIZE = 512  # Model expects 512x512 images
CONFIDENCE_THRESHOLD = 0.5  # Threshold for splash detection mask
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# -------- MODEL LOADING --------
def create_model(encoder_name='resnet34', device=DEVICE):
    """Create U-Net model with specified encoder"""
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights='imagenet',
        in_channels=3,
        classes=1,
        activation=None
    )
    return model.to(device)

def load_model(model_path):
    """Load trained model from checkpoint"""
    model = create_model(device=DEVICE)
    
    if Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # New format from continue_training.py (includes metadata)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Model loaded from checkpoint (epoch {checkpoint.get('epoch', 'unknown')})")
        else:
            # Old format (direct state_dict)
            model.load_state_dict(checkpoint)
            print(f"✅ Model loaded from {model_path}")
        
        model.eval()
        return model
    else:
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

# -------- VIDEO FRAME EXTRACTION --------
def extract_frames(video_path, output_dir):
    cap = cv2.VideoCapture(str(video_path))
    frame_paths = []
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video info: {total_frames} frames at {fps:.2f} FPS")

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Calculate timestamp for this frame
        timestamp = frame_idx / fps if fps > 0 else frame_idx
        
        # Create filename with frame number (padded for proper sorting)
        out_path = output_dir / f"frame_{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_path), frame)
        frame_paths.append({
            'path': out_path,
            'frame_number': frame_idx,
            'timestamp': timestamp
        })
        frame_idx += 1
        
    cap.release()
    
    print(f"✅ Extracted {len(frame_paths)} frames")
    return frame_paths, fps

# -------- PREDICTION --------
def preprocess_image(img_path):
    """Preprocess image for model input (matches training pipeline)"""
    # Load image using OpenCV (BGR) and convert to RGB
    image = cv2.imread(str(img_path))
    if image is None:
        raise ValueError(f"Could not load image: {img_path}")
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize to model input size
    image_resized = cv2.resize(image_rgb, (INPUT_SIZE, INPUT_SIZE))
    
    # Normalize and convert to tensor (matches albumentations normalization)
    image_normalized = image_resized.astype(np.float32) / 255.0
    # ImageNet normalization - ensure float32
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    image_normalized = (image_normalized - mean) / std
    
    # Convert to tensor: HWC -> CHW and add batch dimension
    image_tensor = torch.from_numpy(image_normalized.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    
    return image_tensor

def predict_mask(model, image_tensor):
    with torch.no_grad():
        output = model(image_tensor)  # [1, 1, H, W]
        output = torch.sigmoid(output)
        mask = (output > CONFIDENCE_THRESHOLD).float()
    return mask.squeeze().cpu().numpy().astype(np.float32)

# -------- CVAT EXPORT FUNCTIONS --------
import json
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
    print(f"📄 CVAT XML annotation saved: {output_path}")
    print(f"🎯 Annotations for {len(sorted_images)} frames with proper ordering")

# -------- MAIN INFERENCE LOOP --------
def process_video(model, video_path, output_dir, min_area=100):
    """Process video and generate CVAT annotations"""
    video_name = video_path.stem
    frames_dir = output_dir / video_name / "frames"
    masks_dir = output_dir / video_name / "masks"
    annotations_dir = output_dir / video_name / "annotations"
    
    for dir_path in [frames_dir, masks_dir, annotations_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)

    print(f"🎬 Processing video: {video_name}")
    frame_data_list, fps = extract_frames(video_path, frames_dir)

    image_info_list = []
    
    for frame_data in tqdm(frame_data_list, desc="Predicting masks"):
        try:
            frame_path = frame_data['path']
            frame_number = frame_data['frame_number']
            timestamp = frame_data['timestamp']
            
            input_tensor = preprocess_image(frame_path)
            mask = predict_mask(model, input_tensor)

            # Resize mask back to original frame size - ensure float32
            original = cv2.imread(str(frame_path))
            H, W = original.shape[:2]
            mask_resized = cv2.resize(mask.astype(np.float32), (W, H))
            
            # Apply minimum area threshold
            mask_area = np.sum(mask_resized > 0.5)
            
            if mask_area >= min_area:
                # Save binary mask
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                out_mask_path = masks_dir / frame_path.name.replace(".jpg", ".png")
                cv2.imwrite(str(out_mask_path), mask_binary * 255)
                
                # Convert to polygons for CVAT
                polygons = mask_to_polygon(mask_binary)
                
                if polygons:
                    image_info = {
                        'name': frame_path.name,
                        'width': W,
                        'height': H,
                        'polygons': polygons,
                        'area': int(mask_area),
                        'frame_number': frame_number,
                        'timestamp': timestamp
                    }
                    image_info_list.append(image_info)
                    
        except Exception as e:
            print(f"❌ Error processing {frame_data['path'].name}: {e}")
    
    # Export CVAT annotations
    if image_info_list:
        # Prepare video info for CVAT
        video_info = {
            'video_name': video_name,
            'total_frames': len(frame_data_list),
            'fps': fps
        }
        
        cvat_xml_path = annotations_dir / 'cvat_annotations.xml'
        create_cvat_xml_annotation(image_info_list, cvat_xml_path, video_info=video_info)
        
        # Save summary
        summary = {
            'video_name': video_name,
            'total_frames': len(frame_data_list),
            'frames_with_detections': len(image_info_list),
            'detection_rate': len(image_info_list) / len(frame_data_list) if frame_data_list else 0,
            'fps': fps,
            'min_area_threshold': min_area
        }
        
        summary_path = annotations_dir / 'summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
            
        print(f"✅ Found {len(image_info_list)} frames with splash detections")
        print(f"📊 Detection rate: {summary['detection_rate']:.1%}")
        print(f"🎬 Video: {fps:.2f} FPS, {len(frame_data_list)} total frames")
    else:
        print("⚠️  No detections found with current parameters")

def process_images(model, image_dir, output_dir, min_area=100):
    """Process directory of images and generate CVAT annotations"""
    image_dir = Path(image_dir)
    masks_dir = output_dir / "masks"
    annotations_dir = output_dir / "annotations"
    
    for dir_path in [masks_dir, annotations_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Find image files
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(image_dir.glob(f'*{ext}'))
        image_files.extend(image_dir.glob(f'*{ext.upper()}'))
    
    image_files = sorted(image_files)
    
    if not image_files:
        print(f"❌ No images found in {image_dir}")
        return
    
    print(f"🖼️  Processing {len(image_files)} images")
    
    image_info_list = []
    
    for img_path in tqdm(image_files, desc="Processing images"):
        try:
            input_tensor = preprocess_image(img_path)
            mask = predict_mask(model, input_tensor)
            
            # Load original image to get dimensions
            original = cv2.imread(str(img_path))
            H, W = original.shape[:2]
            mask_resized = cv2.resize(mask.astype(np.float32), (W, H))
            
            # Apply minimum area threshold
            mask_area = np.sum(mask_resized > 0.5)
            
            if mask_area >= min_area:
                # Save binary mask
                mask_binary = (mask_resized > 0.5).astype(np.uint8)
                out_mask_path = masks_dir / f"{img_path.stem}_mask.png"
                cv2.imwrite(str(out_mask_path), mask_binary * 255)
                
                # Convert to polygons for CVAT
                polygons = mask_to_polygon(mask_binary)
                
                if polygons:
                    image_info = {
                        'name': img_path.name,
                        'width': W,
                        'height': H,
                        'polygons': polygons,
                        'area': int(mask_area)
                    }
                    image_info_list.append(image_info)
                    
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")
    
    # Export CVAT annotations
    if image_info_list:
        cvat_xml_path = annotations_dir / 'cvat_annotations.xml'
        create_cvat_xml_annotation(image_info_list, cvat_xml_path)
        
        # Save summary
        summary = {
            'input_directory': str(image_dir),
            'total_images': len(image_files),
            'images_with_detections': len(image_info_list),
            'detection_rate': len(image_info_list) / len(image_files) if image_files else 0,
            'min_area_threshold': min_area
        }
        
        summary_path = annotations_dir / 'summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
            
        print(f"✅ Found {len(image_info_list)} images with splash detections")
    else:
        print("⚠️  No detections found with current parameters")

# -------- CLI ARGUMENTS --------
def parse_args():
    parser = argparse.ArgumentParser(description="Auto-label splash videos/images using trained deep learning model")
    parser.add_argument("input", type=str, help="Path to video file, image file, or directory")
    parser.add_argument("--model", type=str, default="checkpoints/final_finetune_epoch_02.pt", help="Trained PyTorch model path")
    parser.add_argument("--output", type=str, default="auto_labels", help="Output directory")
    parser.add_argument("--confidence", type=float, default=0.95, help="Confidence threshold for detection")
    parser.add_argument("--min_area", type=int, default=100, help="Minimum area for valid detections")
    parser.add_argument("--mode", type=str, choices=['video', 'images', 'auto'], default='auto', 
                       help="Processing mode: video, images, or auto-detect")
    return parser.parse_args()

# -------- ENTRY POINT --------
def main():
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    
    # Update global confidence threshold
    global CONFIDENCE_THRESHOLD
    CONFIDENCE_THRESHOLD = args.confidence
    
    print("🌊 Splash Auto-labeling Tool (Deep Learning)")
    print("="*60)
    print(f"📂 Input: {input_path}")
    print(f"📤 Output: {output_dir}")
    print(f"🤖 Model: {args.model}")
    print(f"🎯 Confidence: {args.confidence}")
    print(f"📏 Min area: {args.min_area}")
    print(f"🚀 Device: {DEVICE}")

    # Load model
    model = load_model(args.model)

    if input_path.is_file():
        # Single file - determine type
        if args.mode == 'auto':
            if input_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
                mode = 'video'
            elif input_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']:
                mode = 'images'
            else:
                raise ValueError(f"Unknown file type: {input_path.suffix}")
        else:
            mode = args.mode
            
        if mode == 'video':
            process_video(model, input_path, output_dir, args.min_area)
        else:
            # Single image - create temp directory
            temp_dir = output_dir / "temp_images"
            temp_dir.mkdir(parents=True, exist_ok=True)
            import shutil
            temp_image = temp_dir / input_path.name
            shutil.copy2(input_path, temp_image)
            process_images(model, temp_dir, output_dir, args.min_area)
            shutil.rmtree(temp_dir)
            
    elif input_path.is_dir():
        # Directory - determine content
        if args.mode == 'auto':
            video_files = list(input_path.glob("*.MP4")) + list(input_path.glob("*.avi")) + list(input_path.glob("*.mov"))
            image_files = list(input_path.glob("*.png")) + list(input_path.glob("*.jpg")) + list(input_path.glob("*.jpeg"))
            
            if video_files and not image_files:
                mode = 'video'
            elif image_files and not video_files:
                mode = 'images'
            elif video_files and image_files:
                print("📁 Mixed content detected - processing both videos and images")
                # Process videos
                for video_file in sorted(video_files):
                    process_video(model, video_file, output_dir, args.min_area)
                # Process images
                process_images(model, input_path, output_dir, args.min_area)
                mode = 'mixed'
            else:
                raise ValueError("No video or image files found in directory")
        else:
            mode = args.mode
            
        if mode == 'video':
            video_files = list(input_path.glob("*.MP4")) + list(input_path.glob("*.avi")) + list(input_path.glob("*.mov"))
            for video_file in sorted(video_files):
                process_video(model, video_file, output_dir, args.min_area)
        elif mode == 'images':
            process_images(model, input_path, output_dir, args.min_area)
    else:
        raise FileNotFoundError("Input path not found.")

    print(f"\n🎉 Auto-labeling complete!")
    print(f"📁 Results saved to: {output_dir}")
    print(f"� Import CVAT XML files into CVAT for validation")
    print("💡 Next steps:")
    print("  1. Review generated masks and annotations")
    print("  2. Import CVAT XML into CVAT annotation tool")
    print("  3. Validate and refine annotations as needed")

if __name__ == "__main__":
    main()
