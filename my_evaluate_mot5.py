import sys
sys.path.append("/data/ll/zn/PoseTrack21-main/eval/mot/")

from datasets.pt_warper import PTWrapper
import numpy as np
import motmetrics as mm
mm.lap.default_solver = 'lap'
from shapely.geometry import box, Polygon, MultiPolygon
import argparse
import os
from tqdm import tqdm
import json  # Keep JSON import for potential future functions

def get_mot_accum(seq, results, ignore_iou_thres=0.1, use_ignore_regions=False, mot_accumulator=None):
    """
    Calculate the MOT accumulator for evaluating tracking results
    
    Parameters:
        seq: Sequence object containing ground truth data
        results: Tracking results
        ignore_iou_thres: IOU threshold for ignore regions
        use_ignore_regions: Whether to use ignore regions
        mot_accumulator: Existing MOT accumulator for incremental calculation
    
    Returns:
        Updated MOT accumulator
    """
    if mot_accumulator is None:
        mot_accumulator = mm.MOTAccumulator(auto_id=True)

    # Load ignore regions from the sequence (populated by pt_sequence.py from image_info.json)
    ignore_regions_x = seq.ignore['ignore_x']
    ignore_regions_y = seq.ignore['ignore_y']

    # Get valid frame indices for ignore regions to prevent KeyError
    valid_ignore_frames = set(ignore_regions_x.keys()).intersection(set(ignore_regions_y.keys()))

    for i, data in enumerate(seq):
        current_frame_idx = i + 1  # 1-based index
        
        # Check if current frame has valid ignore region data
        if use_ignore_regions and current_frame_idx not in valid_ignore_frames:
            ignore_regions = []
        elif use_ignore_regions:
            ignore_x = ignore_regions_x.get(current_frame_idx, [])
            ignore_y = ignore_regions_y.get(current_frame_idx, [])

            # Standardize ignore region format (ensure it's a list of lists)
            if len(ignore_x) > 0 and not isinstance(ignore_x[0], list):
                ignore_x = [ignore_x]
            if len(ignore_y) > 0 and not isinstance(ignore_y[0], list):
                ignore_y = [ignore_y]

            ignore_regions = []
            # Ensure we iterate up to the minimum length to avoid index mismatch
            for r_idx in range(min(len(ignore_x), len(ignore_y))):
                region = []
                # Skip empty coordinate lists
                if len(ignore_x[r_idx]) == 0 or len(ignore_y[r_idx]) == 0:
                    print(f"Warning: Empty coordinates for region {r_idx} in frame {current_frame_idx}, skipping")
                    continue

                # Check if x and y coordinates count match
                if len(ignore_x[r_idx]) != len(ignore_y[r_idx]):
                    print(f"Warning: Mismatched x/y coordinates for region {r_idx} in frame {current_frame_idx} (x: {len(ignore_x[r_idx])}, y: {len(ignore_y[r_idx])}), skipping")
                    continue

                # Construct polygon coordinates
                for x, y in zip(ignore_x[r_idx], ignore_y[r_idx]):
                    region.append([x, y])

                # Check minimum points required for polygon (at least 3)
                if len(region) < 3:
                    print(f"Warning: Region {r_idx} in frame {current_frame_idx} has only {len(region)} points, skipping (needs at least 3)")
                    continue

                # Try to create polygon with error handling
                try:
                    ignore_region = Polygon(region)
                    # Additional check for valid polygon geometry
                    if not ignore_region.is_valid:
                        # Attempt to fix invalid geometry
                        ignore_region = ignore_region.buffer(0)
                        if ignore_region.is_empty:
                            print(f"Warning: Invalid polygon (empty after fix) for region {r_idx} in frame {current_frame_idx}, skipping")
                            continue
                    ignore_regions.append(ignore_region)
                except Exception as e:
                    print(f"Warning: Failed to create polygon for region {r_idx} in frame {current_frame_idx}: {str(e)}, skipping")
                    continue
        else:
            ignore_regions = []

        # Process Ground Truth (GT) boxes
        gt = data['gt']
        gt_ids = []
        gt_boxes = []

        if gt:
            for gt_id, box in gt.items():
                gt_ids.append(gt_id)
                gt_boxes.append(box)

            gt_boxes = np.stack(gt_boxes, axis=0)
            # Convert format: x1,y1,x2,y2 → x1,y1,width,height (required by motmetrics)
            gt_boxes = np.stack((gt_boxes[:, 0],
                                 gt_boxes[:, 1],
                                 gt_boxes[:, 2] - gt_boxes[:, 0],
                                 gt_boxes[:, 3] - gt_boxes[:, 1]),
                                axis=1)
        else:
            gt_boxes = np.array([])

        # Process tracking results
        track_ids = []
        track_boxes = []
        det_boxes = []  # For ignore region IOU calculation (polygon format)
        ignore_candidates = []

        for track_id, frames in results.items():
            if i in frames:
                track_ids.append(track_id)
                # Extract [x1, y1, x2, y2] (ignore the score at index 4)
                track_boxes.append(frames[i][:4])
                box = frames[i][:4]

                # Convert detection box to polygon if using ignore regions
                if use_ignore_regions:
                    x1, y1, x2, y2 = box
                    box_poly = Polygon([
                        [x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]  # Close the polygon
                    ])
                    det_boxes.append(box_poly)

        # Calculate IOU between detection boxes and ignore regions
        if use_ignore_regions and len(ignore_regions) > 0 and len(det_boxes) > 0:
            region_ious = np.zeros((len(det_boxes), len(ignore_regions)), dtype=np.float32)
            for i_reg, region in enumerate(ignore_regions):
                for i_det, det in enumerate(det_boxes):
                    if region.is_valid:
                        intersection = region.intersection(det).area
                        union = region.union(det).area
                    else:
                        # Fix invalid polygons by buffering (0 distance to resolve geometry issues)
                        multi_poly = region.buffer(0)
                        intersection = 0
                        union = 0
                        if isinstance(multi_poly, Polygon):
                            intersection = multi_poly.intersection(det).area
                            union = multi_poly.union(det).area
                        else:
                            # Handle MultiPolygon cases (sum areas across sub-polygons)
                            for poly in multi_poly:
                                intersection += poly.intersection(det).area
                                union += poly.union(det).area
                    # Avoid division by zero; set IOU to 0 if union is empty
                    region_ious[i_det, i_reg] = intersection / union if union > 0 else 0

            # Mark detection boxes that overlap with ignore regions (above threshold)
            ignore_candidates = np.where((region_ious > ignore_iou_thres).max(axis=1))[0].tolist()

        # Convert tracking box format to match GT (x1,y1,width,height)
        if track_ids:
            track_boxes = np.stack(track_boxes, axis=0)
            track_boxes = np.stack((track_boxes[:, 0],
                                    track_boxes[:, 1],
                                    track_boxes[:, 2] - track_boxes[:, 0],
                                    track_boxes[:, 3] - track_boxes[:, 1]),
                                   axis=1)
        else:
            track_boxes = np.array([])

        # Calculate IOU distance matrix between GT and tracking boxes (max IOU = 0.5)
        distance = mm.distances.iou_matrix(gt_boxes, track_boxes, max_iou=0.5)

        # Update MOT accumulator with frame-level results
        mot_accumulator.update(
            gt_ids,          # List of GT object IDs
            track_ids,       # List of predicted track IDs
            distance,        # IOU distance matrix
            ignore_candidates=ignore_candidates  # Detection boxes to ignore
        )

    return mot_accumulator


def evaluate_mot_accums(accums, names, generate_overall=False):
    """
    Evaluate MOT accumulators and generate summary
    
    Parameters:
        accums: List of MOT accumulators
        names: List of sequence names
        generate_overall: Whether to generate overall metrics
    
    Returns:
        Evaluation summary string
    """
    mh = mm.metrics.create()
    summary = mh.compute_many(
        accums,
        metrics=mm.metrics.motchallenge_metrics + ['num_matches', 'num_objects'],
        names=names,
        generate_overall=generate_overall, )

    # Render summary in MOTChallenge format (human-readable)
    str_summary = mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap=mm.io.motchallenge_metric_names, )
    print(str_summary)

    return str_summary


def main():
    """Main function: parse command line arguments and run evaluation"""
    parser = argparse.ArgumentParser(description='Evaluate multi-object tracking results')
    parser.add_argument('--mot_path', required=True, help='Path to GT MOT MOT files')
    parser.add_argument('--dataset_path', required=True, help='Path to PoseTrack21 dataset')
    parser.add_argument('--result_path', required=True, help='Path to tracking result files')
    parser.add_argument('--use_ignore_regions', action='store_true', help='Enable ignore region filtering')
    parser.add_argument('--ignore_iou_thres', default=0.1, type=float, help='IOU threshold for ignore regions')
    args = parser.parse_args()

    mot_accums = []
    valid_names = []  # Store valid sequence names corresponding to mot_accums

    # Initialize dataset wrapper (loads GT and sequence metadata)
    dataset = PTWrapper(args.mot_path, args.dataset_path, vis_threshold=0.1)

    # Evaluate each sequence in the dataset
    for seq in tqdm(dataset, desc="Evaluating sequences"):
        # Check if result path exists
        if not os.path.isdir(args.result_path):
            raise FileNotFoundError(f"Result path {args.result_path} does not exist")
        
        # Load tracking results for the current sequence
        results = seq.load_results(args.result_path)
        if len(results) == 0:
            print(f"No results provided for sequence {seq._seq_name}, skipping")
            continue  # Sequences with no results are not added to accums
        
        # Skip sequences without ground truth (not added to accums)
        if seq.no_gt:
            print(f"Skipping sequence {seq._seq_name} (no ground truth)")
            continue
        
        # Calculate MOT accumulator for this sequence and add to the list
        mot_accums.append(get_mot_accum(
            seq,
            results,
            ignore_iou_thres=args.ignore_iou_thres,
            use_ignore_regions=args.use_ignore_regions
        ))
        # Synchronously add the corresponding sequence name
        valid_names.append(str(seq))

    # Generate and print evaluation summary (ensure names and accums have the same length)
    if mot_accums:
        evaluate_mot_accums(
            mot_accums,
            valid_names,  # Use the name list strictly corresponding to accums
            generate_overall=True
        )
    else:
        print("No valid sequences to evaluate (check results and ground truth)")


def eval_ablation_studies():
    """Ablation study evaluation function"""
    # Paths for ablation study experiments (original hardcoded paths)
    study_path = '/media/work2/doering/2020/PoseTrackReID/mot_ablation_studies/fair_MOT/'
    dataset_path = '/media/work2/doering/2020/PoseTrackReID/PoseTrackReID-Dataset/posetrack_data/'

    # List of experiments to evaluate (only 'motion_study2' enabled here)
    exp_names = ['motion_study2']

    for exp_name in exp_names:
        study_exp_path = os.path.join(study_path, exp_name)
        experiments = os.listdir(study_exp_path)

        for exp in experiments:
            print(f"Evaluating experiment {exp}...")
            exp_path = os.path.join(study_exp_path, exp)
            
            # Skip empty experiment directories
            if len(os.listdir(exp_path)) == 0:
                continue

            # Define paths for GT and detection results in the experiment directory
            mot_path = os.path.join(exp_path, 'gt')
            result_path = os.path.join(exp_path, 'dets')
            
            # Load dataset for the experiment
            dataset = PTWrapper(mot_path, dataset_path, vis_threshold=0.1)

            mot_accums = []
            for seq in dataset:
                # Load detection results for the sequence
                results = seq.load_results(result_path)
                # Calculate MOT accumulator (ignore regions enabled by default)
                mot_accums.append(get_mot_accum(
                    seq,
                    results,
                    ignore_iou_thres=0.1,
                    use_ignore_regions=True
                ))
            
            # Save summary to file if accumulators exist
            if mot_accums:
                summary = evaluate_mot_accums(
                    mot_accums,
                    [str(s) for s in dataset if not s.no_gt],
                    generate_overall=True
                )
                with open(os.path.join(exp_path, 'results.txt'), 'w') as f:
                    f.write(summary)


if __name__ == '__main__':
    main()
    # Uncomment the line below to run ablation studies
    # eval_ablation_studies()
