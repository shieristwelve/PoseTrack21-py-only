import json
import os

YOUR_RESULTS_DIR = "/data/ll/zn/PoseTrack21-main/results_fixed/"  
GT_DIR = "/data/ll/zn/PoseTrack21-main/Videos/PoseTrack21/posetrack_data/val/"  
OUTPUT_DIR = "/data/ll/zn/PoseTrack21-main/results_finalv2/"  
# -------------------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

for filename in os.listdir(YOUR_RESULTS_DIR):
    if not filename.endswith(".json"):
        print(f"skip{filename}")
        continue

    seq_name = filename
    your_path = os.path.join(YOUR_RESULTS_DIR, seq_name)
    gt_path = os.path.join(GT_DIR, seq_name)
    output_path = os.path.join(OUTPUT_DIR, seq_name)

    if not os.path.exists(gt_path):
        print(f"{seq_name} skip")
        continue

    with open(gt_path, "r") as f:
        gt_data = json.load(f)
    with open(your_path, "r") as f:
        your_data = json.load(f)

    if "image_ids" not in gt_data:
        gt_data["image_ids"] = [img["image_id"] for img in gt_data["images"]]
        print(f"{seq_name} image_ids")
    
    fixed_images = []
    your_img_map = {img["image_id"]: img for img in your_data["images"]}
    for gt_img in gt_data["images"]:
        correct_img_id = gt_img["image_id"]
        matched_your_img = None
        for your_img_id, your_img in your_img_map.items():
            gt_filename = gt_img["file_name"].split("/")[-1]
            your_filename = your_img["file_name"].split("/")[-1]
            if gt_filename == your_filename:
                matched_your_img = your_img
                break
        fixed_img = gt_img.copy()
        if matched_your_img:
            fixed_img["file_name"] = matched_your_img["file_name"]  
            fixed_img["nframes"] = matched_your_img.get("nframes", gt_img.get("nframes", 0)) 
        fixed_images.append(fixed_img)

    fixed_annotations = []
    img_id_to_frame = {img["image_id"]: idx+1 for idx, img in enumerate(fixed_images)}
    gt_labeled_img_ids = [img["image_id"] for img in gt_data["images"] if img["is_labeled"]]  

    for ann in your_data.get("annotations", []):
        your_img_id = ann["image_id"]
        your_img = your_img_map.get(your_img_id)
        if not your_img:
            continue
        your_filename = your_img["file_name"].split("/")[-1]
        
        matched_correct_id = None
        for gt_img in gt_data["images"]:
            gt_filename = gt_img["file_name"].split("/")[-1]
            if gt_filename == your_filename and gt_img["image_id"] in gt_labeled_img_ids:
                matched_correct_id = gt_img["image_id"]
                break
        if not matched_correct_id:
            continue
        
        fixed_ann = ann.copy()
        fixed_ann["image_id"] = matched_correct_id
        fixed_ann["frame_id"] = img_id_to_frame[matched_correct_id]
        fixed_annotations.append(fixed_ann)

    final_data = {
        "image_ids": gt_data["image_ids"],  
        "images": fixed_images,  
        "annotations": fixed_annotations,
        "categories": your_data.get("categories", [])
    }

    with open(output_path, "w") as f:
        json.dump(final_data, f, indent=2)

    print(f"{filename} | {len(fixed_images)} | {len(fixed_annotations)}")

print(f"\n{OUTPUT_DIR}")
