import json
import os

def align_image_ids(tracker_json_path, gt_image_ids):
    with open(tracker_json_path, "r", encoding="utf-8") as f:
        tracker_data = json.load(f)

    tracker_images = tracker_data["images"]
    n_tracker_frames = len(tracker_images)
    n_gt_frames = len(gt_image_ids)

    if n_tracker_frames > n_gt_frames:
        tracker_images = tracker_images[:n_gt_frames]
        print(f"{n_tracker_frames} GT（{n_gt_frames}")
    elif n_tracker_frames < n_gt_frames:
        print(f"{n_tracker_frames} GT（{n_gt_frames}")
        return

    for idx, (tracker_img, gt_image_id) in enumerate(zip(tracker_images, gt_image_ids)):
        tracker_img["image_id"] = gt_image_id  
        tracker_img["id"] = gt_image_id 
        tracker_images[idx] = tracker_img

    tracker_data["images"] = tracker_images
    with open(tracker_json_path, "w", encoding="utf-8") as f:
        json.dump(tracker_data, f, indent=2)
    print(f"image_id: {tracker_json_path}")
    print(f"image_id: {[img['image_id'] for img in tracker_images[:5]]}")

if __name__ == "__main__":
    tracker_path = "/data/ll/zn/PoseTrack21-main/result/000342_mpii_test.json"
    gt_annotations_path = "/data/ll/zn/PoseTrack21-main/Videos/PoseTrack21/posetrack_data/val/000342_mpii_test.json"
    with open(gt_annotations_path, "r") as f:
        gt_image_ids = [img["image_id"] for img in json.load(f)["images"]]
    align_image_ids(tracker_path, gt_image_ids)


