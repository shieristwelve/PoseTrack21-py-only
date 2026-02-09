import json
import os
from tqdm import tqdm

PRED_DIR = "/data/ll/zn/PoseTrack21-main/poseval/pre/"

KEYPOINT_NAMES = [
    "nose", "head_bottom", "head_top", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]
NUM_KEYPOINTS = len(KEYPOINT_NAMES) 

def process_keypoints(original_keypoints):
    converted_kps = []
    keypoint_scores_list = [] 
    
    for i in range(NUM_KEYPOINTS):
        base_idx = i * 3
        if base_idx + 2 < len(original_keypoints):
            x = original_keypoints[base_idx]
            y = original_keypoints[base_idx + 1]
            v = original_keypoints[base_idx + 2] 
        else:
            x = 0.0
            y = 0.0
            v = 0
        
        if v == 2:
            s = 0.9 
        elif v == 1:
            s = 0.5 
        else:
            s = 0.1 
        
        converted_kps.extend([x, y, s])
        keypoint_scores_list.append(s)
    
    person_score = round(sum(keypoint_scores_list) / NUM_KEYPOINTS, 3)
    
    return converted_kps, keypoint_scores_list, person_score

def process_single_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if "annotations" not in data or not isinstance(data["annotations"], list):
            print(f"{file_path} invaild")
            return False
        
        for ann in data["annotations"]:
            original_kps = ann.get("keypoints", [])
            converted_kps, scores_list, person_score = process_keypoints(original_kps)
            
            ann["keypoints"] = converted_kps  
            ann["scores"] = scores_list     
            
            ann["person_score"] = person_score
            
            if "bbox" not in ann:
                ann["bbox"] = [0.0, 0.0, 0.0, 0.0] 
            if "bbox_head" not in ann:
                ann["bbox_head"] = [0.0, 0.0, 0.0, 0.0] 
            
            if "track_id" not in ann:
                ann["track_id"] = 0 
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        return True
    
    except Exception as e:
        print(f"{file_path} {str(e)}")
        return False

def batch_process():
    json_files = [f for f in os.listdir(PRED_DIR) if f.endswith(".json")]
    if not json_files:
        print(f"{PRED_DIR}notfound")
        return
    
    print(f"{len(json_files)} ")
    success_count = 0
    
    for file_name in tqdm(json_files, desc="file"):
        file_path = os.path.join(PRED_DIR, file_name)
        if process_single_file(file_path):
            success_count += 1
    
    print(f"\n{success_count} {len(json_files) - success_count} ")

if __name__ == "__main__":
    batch_process()