import os
import shutil

root_dir = "/data/ll/zn/PoseTrack21-main/result/"  

for filename in os.listdir(root_dir):
    if filename.endswith(".json"):
        seq_name = filename.split(".json")[0]
        seq_folder = os.path.join(root_dir, seq_name)
        if not os.path.exists(seq_folder):
            os.makedirs(seq_folder)
        src_path = os.path.join(root_dir, filename)
        dst_path = os.path.join(seq_folder, filename)
        shutil.move(src_path, dst_path)
        print(f"success!{filename} to {seq_folder}")
