import json
import torch
import os

def fill_annotations(seq_result_dir):
    tracker_json_path = os.path.join(seq_result_dir, "000342_mpii_test.json")
    seq_name = os.path.basename(seq_result_dir)
    bbx_pt_path = os.path.join(seq_result_dir, seq_name, "preprocess", "bbx.pt")
    vitpose_pt_path = os.path.join(seq_result_dir, seq_name, "preprocess", "vitpose.pt")

    for file_path in [tracker_json_path, bbx_pt_path, vitpose_pt_path]:
        if not os.path.exists(file_path):
            print(f"fail:{file_path}")
            return

    bbx_dict = torch.load(bbx_pt_path, map_location="cpu")
    bbx_xyxy = bbx_dict["bbx_xyxy"]  
    num_persons, num_frames_bbx, _ = bbx_xyxy.shape
    bbx_xyxy_transposed = bbx_xyxy.permute(1, 0, 2).numpy()  

    vitpose_tensor = torch.load(vitpose_pt_path, map_location="cpu")  
    print(f"vitpose.pt :{vitpose_tensor.shape}")  
    keypoints_transposed = vitpose_tensor.permute(1, 0, 2, 3).numpy()

    with open(tracker_json_path, "r", encoding="utf-8") as f:
        tracker_data = json.load(f)
    images = tracker_data["images"]
    n_frames_json = len(images)

    if num_frames_bbx != n_frames_json:
        print(f"bbx.pt {num_frames_bbx} tracker.json{n_frames_json}follow bbx.pt ")

    for frame_idx in range(num_frames_bbx):
        if frame_idx >= n_frames_json:
            break 

        frame_bbx_xyxy = bbx_xyxy_transposed[frame_idx] 
        frame_keypoints = keypoints_transposed[frame_idx]  

        annotations = []
        for person_idx in range(num_persons):
            x1, y1, x2, y2 = frame_bbx_xyxy[person_idx]
            w = x2 - x1
            h = y2 - y1
            bbox = [round(float(val), 2) for val in [x1, y1, w, h]]

            keypoints_flat = []
            for kp in frame_keypoints[person_idx]:
                keypoints_flat.extend([round(float(val), 2) for val in kp]) 

            ann = {
                "track_id": person_idx + 1, 
                "bbox": bbox,
                "keypoints": keypoints_flat,  
                "score": round(float(frame_keypoints[person_idx][0][2]), 2)  
            }
            annotations.append(ann)

        images[frame_idx]["annotations"] = annotations

    with open(tracker_json_path, "w", encoding="utf-8") as f:
        json.dump(tracker_data, f, indent=2)
    print(f"success!{seq_name}/tracker.json annotations ")

if __name__ == "__main__":
    seq_dir = "/data/ll/zn/PoseTrack21-main/result/000342_mpii_test"
    fill_annotations(seq_dir)