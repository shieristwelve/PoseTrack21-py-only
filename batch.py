import json
import os
from pathlib import Path

YOUR_RESULTS_DIR = "/data/ll/zn/PoseTrack21-main/result/"  
OUTPUT_DIR = "/data/ll/zn/PoseTrack21-main/results_fixed/" 
# -------------------------------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

for filename in os.listdir(YOUR_RESULTS_DIR):
    if not filename.endswith(".json"):
        print(f"skip: {filename}")
        continue

    file_path = os.path.join(YOUR_RESULTS_DIR, filename)
    output_path = os.path.join(OUTPUT_DIR, filename)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        image_ids = [img["image_id"] for img in data["images"]]
        data["image_ids"] = image_ids  

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"success: image_ids：{filename},{len(image_ids)}frame")

    except Exception as e:
        print(f"fail: {filename}fail{str(e)}")
        continue

print("="*50)
print(f"success:{OUTPUT_DIR}")