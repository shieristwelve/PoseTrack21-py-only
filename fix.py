import json
import os

def fix_annotations_format(tracker_json_path):
    with open(tracker_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for image in data["images"]:
        annotations = image.get("annotations", [])
        fixed_annotations = []

        for ann in annotations:
            track_id = int(ann["track_id"]) if ann["track_id"] >= 0 else 0

            bbox = ann["bbox"]
            fixed_bbox = [max(0.0, float(val)) for val in bbox] 

            keypoints = ann["keypoints"]
            if len(keypoints) < 51:
                keypoints += [0.0] * (51 - len(keypoints))
            elif len(keypoints) > 51:
                keypoints = keypoints[:51]
            fixed_keypoints = []
            for i in range(51):
                val = float(keypoints[i])
                if (i + 1) % 3 == 0: 
                    fixed_v = 2 if val >= 2 else 1 if val >= 1 else 0 
                    fixed_keypoints.append(fixed_v)
                    fixed_keypoints.append(max(0.0, val))

            score = float(ann.get("score", 0.5))
            fixed_score = max(0.0, min(1.0, score))  

            fixed_ann = {
                "track_id": track_id,
                "bbox": fixed_bbox,
                "keypoints": fixed_keypoints,
                "score": fixed_score
            }
            fixed_annotations.append(fixed_ann)

        image["annotations"] = fixed_annotations

    with open(tracker_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"success! {tracker_json_path}")

if __name__ == "__main__":
    tracker_path = "/data/ll/zn/PoseTrack21-main/result/000342_mpii_test.json"
    fix_annotations_format(tracker_path)
