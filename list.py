import json
import os

gt_annotations_path = "/data/ll/zn/PoseTrack21-main/Videos/PoseTrack21/posetrack_data/val/000342_mpii_test.json"

with open(gt_annotations_path, "r", encoding="utf-8") as f:
    gt_data = json.load(f)

gt_image_ids = [img["image_id"] for img in gt_data["images"]]
print(f"GT :{len(gt_image_ids)}")
print(f"5  GT image_id:{gt_image_ids[:5]}")
