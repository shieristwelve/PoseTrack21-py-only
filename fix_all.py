import json
import os

def fix_all_fields_consistency():
    gt_root = "/data/ll/zn/PoseTrack21-main/Videos/PoseTrack21/posetrack_data/val/000342_mpii_test"
    tracker_root = "/data/ll/zn/PoseTrack21-main/result/000342_mpii_test"
    gt_annot_path = os.path.join(gt_root, "annotations.json")
    tracker_path = os.path.join(tracker_root, "tracker.json")

    with open(gt_annot_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    gt_images = gt_data["images"]
    n_gt_frames = len(gt_images)
    print(f"GT :{n_gt_frames}")

    with open(tracker_path, "r", encoding="utf-8") as f:
        tracker_data = json.load(f)
    tracker_images = tracker_data["images"]
    n_tracker_frames = len(tracker_images)

    if n_tracker_frames > n_gt_frames:
        tracker_images = tracker_images[:n_gt_frames]
        print(f"overflow {n_tracker_frames}{n_gt_frames} ")
    elif n_tracker_frames < n_gt_frames:
        for i in range(n_tracker_frames, n_gt_frames):
            gt_img = gt_images[i]
            empty_frame = {
                "is_labeled": True,
                "nframes": n_gt_frames,
                "image_id": gt_img["image_id"],
                "id": gt_img["image_id"],
                "vid_id": "000342",
                "file_name": gt_img["file_name"],
                "has_labeled_person": False,
                "ignore_regions_y": [],
                "ignore_regions_x": [],
                "annotations": []  
            }
            tracker_images.append(empty_frame)
        print(f"{n_tracker_frames}{n_gt_frames} ")

    required_fields = ["ignore_regions_x", "ignore_regions_y", "annotations"]
    for idx, frame in enumerate(tracker_images):
        for field in required_fields:
            if field not in frame:
                frame[field] = [] 
        if not isinstance(frame["annotations"], list):
            frame["annotations"] = []
        tracker_images[idx] = frame

    tracker_data["images"] = tracker_images
    with open(tracker_path, "w", encoding="utf-8") as f:
        json.dump(tracker_data, f, indent=2)
    print(f"success!{len(tracker_images)}")

    with open(tracker_path, "r") as f:
        tracker_data = json.load(f)
    tracker_image_ids = [img["image_id"] for img in tracker_data["images"]]
    tracker_ignore_regions = [(img["ignore_regions_x"], img["ignore_regions_y"]) for img in tracker_data["images"]]
    tracker_dets = [img["annotations"] for img in tracker_data["images"]]

    print(f"\n lengh：")
    print(f"tracker_image_ids :{len(tracker_image_ids)}")
    print(f"tracker_ignore_regions :{len(tracker_ignore_regions)}")
    print(f"tracker_dets :{len(tracker_dets)}")
    print(f"GT image_ids :{len([img['image_id'] for img in gt_images])}")

if __name__ == "__main__":
    fix_all_fields_consistency()
