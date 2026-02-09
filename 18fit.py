import os
import glob

def convert_mot_to_results_format(txt_dir):
    results_dict = {}
    txt_files = glob.glob(os.path.join(txt_dir, "*.txt"))
    
    for txt_file in txt_files:
        seq_name = os.path.basename(txt_file).replace(".txt", "")
        results = {}
        with open(txt_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                frame = int(parts[0]) - 1  
                track_id = int(parts[1])
                x1 = float(parts[2])
                y1 = float(parts[3])
                width = float(parts[4])
                height = float(parts[5])
                score = float(parts[6])
                x2 = x1 + width
                y2 = y1 + height
                
                if track_id not in results:
                    results[track_id] = {}
                results[track_id][frame] = [x1, y1, x2, y2, score]
        
        results_dict[seq_name] = results
    return results_dict

txt_dir = "/data/ll/zn/TrackEval/posetrack18/"  
results = convert_mot_to_results_format(txt_dir)

