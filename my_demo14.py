import argparse
import os
import os.path as osp
import numpy as np
import torch
import gc
import sys
sys.path.append("./sam2")  # Ensure the sam2 module path is correct
from sam2.build_sam import build_sam2_video_predictor

def load_mot_gt(gt_txt_path):
    """Load MOT ground truth annotations and filter out invalid bounding boxes"""
    frame_anns = {}
    max_frame_id = 0
    with open(gt_txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = list(map(float, line.split(',')))
            frame_id = int(parts[0])
            track_id = int(parts[1])
            x1, y1, w, h = parts[2], parts[3], parts[4], parts[5]
            
            # Filter out invalid boxes (width/height <= 0 or confidence <= 0)
            if w <= 0 or h <= 0 or parts[6] <= 0:
                continue
            
            if frame_id not in frame_anns:
                frame_anns[frame_id] = {}
            frame_anns[frame_id][track_id] = (x1, y1, w, h)
            
            if frame_id > max_frame_id:
                max_frame_id = frame_id
    return frame_anns, max_frame_id

def get_seq_info(split, seq_name, args):
    """Get image paths, initial prompts, and frame mapping for a single sequence"""
    # 1. Image sequence directory
    img_seq_dir = osp.join(args.image_root, split, seq_name)
    if not osp.isdir(img_seq_dir):
        print(f"❌ Image directory for sequence {seq_name} does not exist: {img_seq_dir}")
        return None, None, None, None
    
    # 2. Filter image files and sort by frame number (assumes filenames are numeric, e.g., "0001.jpg")
    img_extensions = (".jpg", ".jpeg", ".png", ".JPG")
    frame_files = sorted([
        f for f in os.listdir(img_seq_dir) 
        if f.endswith(img_extensions)
    ], key=lambda x: int(osp.splitext(x)[0]))  # Sort by the numeric part of the filename
    
    frame_paths = [osp.join(img_seq_dir, f) for f in frame_files]
    # Mapping from frame ID (1-based) to list index
    frame_id_to_idx = {frame_id: idx for idx, frame_id in enumerate(range(1, len(frame_paths)+1))}
    
    # 3. Load MOT ground truth (used to get initial boxes for the first frame)
    gt_txt_path = osp.join(args.mot_anno_root, "mot", split, seq_name, "gt", "gt.txt")
    if not osp.exists(gt_txt_path):
        print(f"❌ GT annotations for sequence {seq_name} do not exist: {gt_txt_path}")
        return None, None, None, None
    
    frame_anns, max_frame_id = load_mot_gt(gt_txt_path)
    # Check if the first frame has annotations (tracking cannot initialize without them)
    if not frame_anns or 1 not in frame_anns: 
        print(f"❌ No valid annotations for the first frame of sequence {seq_name}")
        return None, None, None, None
    
    # 4. Generate initial prompts for the first frame (starting point for SAM2 tracking)
    init_prompts = []  # Use list to store initial information for multiple objects
    first_frame_anns = frame_anns[1]  
    for obj_id, (x1, y1, w, h) in first_frame_anns.items():
        x2 = x1 + w  # Convert to (x1,y1) (top-left) and (x2,y2) (bottom-right) format
        y2 = y1 + h
        init_prompts.append((0, (x1, y1, x2, y2), obj_id))  # (frame_idx, bbox, obj_id)
    
    return frame_paths, init_prompts, frame_id_to_idx, img_seq_dir

def determine_model_cfg(model_path):
    """Automatically match the SAM2 model configuration file based on the checkpoint path"""
    if "large" in model_path:
        return "configs/samurai/sam2.1_hiera_l.yaml"
    elif "base_plus" in model_path:  # Match Base+ checkpoints
        return "configs/samurai/sam2.1_hiera_b+.yaml"
    elif "small" in model_path:
        return "configs/samurai/sam2.1_hiera_s.yaml"
    elif "tiny" in model_path:
        return "configs/samurai/sam2.1_hiera_t.yaml"
    else:
        raise ValueError(f"❌ Unknown model specification! Checkpoint path: {model_path} (must contain 'large', 'base_plus', 'small', or 'tiny')")

def track_single_object(seq_name, img_seq_dir, frame_idx, bbox, obj_id, predictor, total_frames):
    """Perform single-object tracking for an individual object"""
    try:
        # Initialize tracking state for each object individually
        state = predictor.init_state(img_seq_dir, offload_video_to_cpu=True)
        # Add initial box for current object
        _, _, _ = predictor.add_new_points_or_box(state, box=bbox, frame_idx=frame_idx, obj_id=obj_id)
        print(f"✅ Starting tracking for object: track_id={obj_id}, bbox={bbox}")
        
        obj_results = []
        # Propagate tracking results frame by frame
        for sam_frame_idx, object_ids, masks in predictor.propagate_in_video(state):
            mot_frame_id = sam_frame_idx + 1  # Convert to 1-based frame ID
            
            # Only process the currently tracked object
            if obj_id not in object_ids:
                continue
                
            # Get mask for current object
            mask_idx = object_ids.index(obj_id)
            mask = masks[mask_idx]
            
            # Convert mask to bounding box
            mask_np = mask[0].cpu().numpy() > 0.0
            non_zero = np.argwhere(mask_np)
            
            if len(non_zero) == 0:
                x1, y1, w, h = 0, 0, 0, 0
                conf = 0.0
            else:
                y_min, x_min = non_zero.min(axis=0)
                y_max, x_max = non_zero.max(axis=0)
                x1, y1 = float(x_min), float(y_min)
                w, h = float(x_max - x_min), float(y_max - y_min)
                conf = float(np.mean(mask_np))
            
            # Filter out extremely small boxes
            if w <= 1 or h <= 1:
                continue
                
            obj_results.append({
                "frame_id": mot_frame_id,
                "track_id": obj_id,
                "x1": x1,
                "y1": y1,
                "w": w,
                "h": h,
                "conf": conf
            })
        
        # Release memory occupied by current object's tracking state
        del state
        torch.cuda.empty_cache()
        gc.collect()
        return obj_results
        
    except Exception as e:
        print(f"❌ Failed to track object track_id={obj_id}: {str(e)}")
        return None

def process_single_sequence(split, seq_name, args, predictor):
    """Process a single sequence, perform single-object tracking for each object individually, and merge results"""
    print(f"\n===== Starting sequence processing: {seq_name} =====")
    
    # 1. Get sequence information
    frame_paths, init_prompts, frame_id_to_idx, img_seq_dir = get_seq_info(split, seq_name, args)
    if not frame_paths or not init_prompts:
        print(f"❌ Invalid information for sequence {seq_name}, skipping")
        return None
    
    total_frames = len(frame_paths)
    print(f"✅ Sequence {seq_name} has {total_frames} frames, number of initial objects: {len(init_prompts)}")
    
    # 2. Perform single-object tracking for each object individually
    seq_results = []
    for idx, (frame_idx, bbox, obj_id) in enumerate(init_prompts, 1):
        print(f"\n--- Processing object {idx}/{len(init_prompts)} (track_id={obj_id}) in sequence {seq_name} ---")
        obj_results = track_single_object(
            seq_name, img_seq_dir, frame_idx, bbox, obj_id, 
            predictor, total_frames
        )
        
        if obj_results:
            seq_results.extend(obj_results)
            print(f"✅ Completed tracking for object track_id={obj_id}, obtained {len(obj_results)} records")
    
    # 3. Save all object tracking results for the sequence
    if seq_results:
        # Result file path
        seq_result_path = osp.join(args.result_path, f"{seq_name}.txt")
        os.makedirs(args.result_path, exist_ok=True)
        
        # Sort by frame ID and object ID
        seq_results.sort(key=lambda x: (x["frame_id"], x["track_id"]))
        
        # Write results in MOT format
        with open(seq_result_path, 'w') as f:
            for res in seq_results:
                line = (
                    f"{res['frame_id']},{res['track_id']},"
                    f"{res['x1']:.2f},{res['y1']:.2f},{res['w']:.2f},{res['h']:.2f},"
                    f"{res['conf']:.4f},0,0,0\n"
                )
                f.write(line)
        
        print(f"✅ Sequence {seq_name} processing completed. Results saved to: {seq_result_path} (total {len(seq_results)} records)")
    else:
        print(f"❌ No valid tracking results for sequence {seq_name}")
    
    return seq_results

def main(args):
    """Main function: load model, iterate through all sequences and process them"""
    # 1. Check if required paths exist
    required_paths = [
        (args.image_root, "Image root directory"),
        (osp.join(args.mot_anno_root, "mot", args.split), f"MOT annotation root directory ({args.split} split)")
    ]
    for path, desc in required_paths:
        if not osp.exists(path):
            raise ValueError(f"❌ {desc} does not exist: {path} (please check the --image_root or --mot_anno_root parameters)")
    
    # 2. Get all sequences under the current split
    img_split_dir = osp.join(args.image_root, args.split)
    all_seq_names = [
        d for d in os.listdir(img_split_dir) 
        if osp.isdir(osp.join(img_split_dir, d))
    ]
    if not all_seq_names:
        raise ValueError(f"❌ No sequence folders found under {args.split} split: {img_split_dir}")
    
    # 3. Print configuration information
    print("===== Configuration Information =====")
    print(f"Split: {args.split}")
    print(f"Total number of sequences: {len(all_seq_names)}")
    print(f"Image root directory: {args.image_root}")
    print(f"MOT annotation root directory: {args.mot_anno_root}")
    print(f"SAM2 model path: {args.model_path}")
    print(f"Result save directory: {args.result_path}")
    print(f"Device used: {args.device}")
    print("====================================")
    
    # 4. Load SAM2 model
    print(f"\n📦 Loading SAM2 model...")
    try:
        model_cfg = determine_model_cfg(args.model_path)
        predictor = build_sam2_video_predictor(
            config_file=model_cfg,
            ckpt_path=args.model_path,
            device=args.device
        )
        print(f"✅ SAM2 model loaded successfully (config file: {model_cfg}, device: {args.device})")
    except Exception as e:
        raise RuntimeError(f"❌ Failed to load SAM2 model: {str(e)}") from e
    
    # 5. Iterate through all sequences and process them
    all_seq_count = len(all_seq_names)
    valid_seq_count = 0  # Number of sequences with successfully generated results
    total_result_count = 0  # Total number of tracking records
    
    for seq_idx, seq_name in enumerate(all_seq_names, 1):
        print(f"\n--- Processing sequence {seq_idx}/{all_seq_count}: {seq_name} ---")
        seq_results = process_single_sequence(args.split, seq_name, args, predictor)
        
        if seq_results:
            valid_seq_count += 1
            total_result_count += len(seq_results)
    
    # 6. Release GPU memory occupied by the model
    del predictor
    gc.collect()
    torch.clear_autocast_cache()
    torch.cuda.empty_cache()
    
    # 7. Print final statistics
    print("\n===== All Sequences Processing Completed =====")
    print(f"Total number of sequences: {all_seq_count}")
    print(f"Number of valid sequences (results generated): {valid_seq_count}")
    print(f"Total number of tracking records: {total_result_count}")
    print(f"Results saved to: {args.result_path} (one .txt file per sequence)")

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="SAM2 Single-object Tracking Loop for Multi-object Tracking")
    
    # Required parameters
    parser.add_argument("--split", required=True, help="Dataset split (train/val/test; must match the image directory structure)")
    parser.add_argument("--image_root", required=True, help="Image root directory (format: image_root/split/seq_name/xxx.jpg)")
    parser.add_argument("--mot_anno_root", required=True, help="MOT annotation root directory (format: mot_anno_root/mot/split/seq_name/gt/gt.txt)")
    
    # Model parameters
    parser.add_argument("--model_path", default="sam2/checkpoints/sam2.1_hiera_base_plus.pt", 
                        help="SAM2 checkpoint path (must contain 'large', 'base_plus', 'small', or 'tiny' identifier)")
    parser.add_argument("--device", default="cuda:0", help="Device to use (cuda:0/cuda:1/cpu)")
    
    # Result parameters
    parser.add_argument("--result_path", default="./sam2_mot_results", 
                        help="Result save directory (one [seq_name].txt file per sequence)")
    
    args = parser.parse_args()
    main(args)
