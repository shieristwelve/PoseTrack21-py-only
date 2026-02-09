import numpy as np
from ._base_metric import _BaseMetric
from .. import _timing
from ..utils import TrackEvalException

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    raise TrackEvalException("PCK metric requires scipy. Please install with: pip install scipy")


class PCK(_BaseMetric):
    """PCK Metric for PoseTrack21 (Supports PCK@0.1 & PCK@0.05, Compatible with 17 Keypoints)"""
    def __init__(self, config=None):
        super().__init__()
        self.name = "PCK"
        self.plottable = False
        self.array_labels = np.array([0.1, 0.05])  # Target thresholds
        # PoseTrack21 Standard 17 Keypoints → 7 Core Joints (Combine Left/Right)
        self.core_joints = ['Head', 'Shoulder', 'Elbow', 'Wrist', 'Hip', 'Knee', 'Ankle']
        self.joint_mapping = {
            'Head': [0],  # 0: Nose (Standard Index of PoseTrack21 17 Keypoints)
            'Shoulder': [5, 6],  # 5: Left Shoulder, 6: Right Shoulder
            'Elbow': [7, 8],  # 7: Left Elbow, 8: Right Elbow
            'Wrist': [9, 10],  # 9: Left Wrist, 10: Right Wrist
            'Hip': [11, 12],  # 11: Left Hip, 12: Right Hip
            'Knee': [13, 14],  # 13: Left Knee, 14: Right Knee
            'Ankle': [15, 16],  # 15: Left Ankle, 16: Right Ankle
        }
        # Result fields
        self.float_fields = [f'PCK@{0.1}_{j}' for j in self.core_joints] + [f'PCK@{0.1}_Total'] + \
                            [f'PCK@{0.05}_{j}' for j in self.core_joints] + [f'PCK@{0.05}_Total']
        self.fields = self.float_fields
        self.summary_fields = self.float_fields

    @_timing.time
    def eval_sequence(self, data):
        res = {field: 0.0 for field in self.float_fields}
        gt_anns_per_frame = data.get('gt_annotations', [])
        pred_anns_per_frame = data.get('pred_annotations', [])
        num_frames = len(gt_anns_per_frame)
    
        print(f"\nDebug: {num_frames}, {[len(f) for f in gt_anns_per_frame[:3]]}")
        print(f"Debug: {[len(f) for f in pred_anns_per_frame[:3]]}")
    
        if num_frames == 0 or len(pred_anns_per_frame) == 0:
            return res
    
        joint_correct = {j: np.zeros(2, dtype=int) for j in self.core_joints}
        joint_total = {j: np.zeros(2, dtype=int) for j in self.core_joints}
    
        for t in range(num_frames):
            gt_anns_t = gt_anns_per_frame[t]
            pred_anns_t = pred_anns_per_frame[t]
    
            if len(gt_anns_t) == 0 or len(pred_anns_t) == 0:
                continue
    
            iou_matrix = self._compute_iou_matrix(gt_anns_t, pred_anns_t)
            gt_idx, pred_idx = linear_sum_assignment(-iou_matrix)
            valid_matches = iou_matrix[gt_idx, pred_idx] >= 0.05
            match_gt_idx = gt_idx[valid_matches]
            match_pred_idx = pred_idx[valid_matches]
            print(f"Debug::{t} - IOU: {len(gt_idx)}, vaild(IOU≥0.05): {len(match_gt_idx)}")
    
            if len(match_gt_idx) == 0:
                continue
    
            for gt_idx_t, pred_idx_t in zip(match_gt_idx, match_pred_idx):
                gt_ann = gt_anns_t[gt_idx_t]
                pred_ann = pred_anns_t[pred_idx_t]
    
                gt_kps = np.array(gt_ann.get('keypoints', []), dtype=np.float32).reshape(-1, 3)
                pred_kps = np.array(pred_ann.get('keypoints', []), dtype=np.float32).reshape(-1, 3)
    
                print(f"Debug: {gt_kps.shape},: {pred_kps.shape}")
                print(f"Debug: gt: {sum(gt_kps[:,2]>=1)}, pre: {sum(pred_kps[:,2]>=1)}")
    
                if gt_kps.shape != (17, 3) or pred_kps.shape != (17, 3):
                    continue
    
                left_shoulder = gt_kps[5, :2]  
                right_hip = gt_kps[12, :2]    
                torso_size = np.linalg.norm(left_shoulder - right_hip)
                print(f"Debug: {t} - : {torso_size:.2f}")
    
                for core_joint, sub_jids in self.joint_mapping.items():
                    for sub_jid in sub_jids:
                        if gt_kps[sub_jid, 2] < 1 or pred_kps[sub_jid, 2] < 1:
                            continue
                        dist = np.linalg.norm(pred_kps[sub_jid, :2] - gt_kps[sub_jid, :2])
                        if core_joint == 'Shoulder' and t < 3:  
                            print(f"Debug: {t} - {core_joint}({sub_jid}) - : {dist:.2f}, 0.1: {0.1*torso_size:.2f}")
    
                        for a, alpha in enumerate([0.1, 0.05]):
                            if dist <= alpha * torso_size:
                                joint_correct[core_joint][a] += 1
                            joint_total[core_joint][a] += 1
    
        print(f"\nDebug: @0.1: {joint_total['Shoulder'][0]}, {joint_correct['Shoulder'][0]}")
        print(f"Debug: @0.1: {joint_total['Hip'][0]}, {joint_correct['Hip'][0]}")
    
        return res

    # Native IOU Calculation (Reuse PoseTrack21 Logic)
    def _compute_iou_matrix(self, gt_anns, pred_anns):
        num_gt = len(gt_anns)
        num_pred = len(pred_anns)
        iou_matrix = np.zeros((num_gt, num_pred), dtype=np.float32)
        for i, gt_ann in enumerate(gt_anns):
            gt_bbox = np.array(gt_ann.get('bbox', [0,0,0,0]), dtype=np.float32)
            for j, pred_ann in enumerate(pred_anns):
                pred_bbox = np.array(pred_ann.get('bbox', [0,0,0,0]), dtype=np.float32)
                iou_matrix[i, j] = self._iou(gt_bbox, pred_bbox)
        return iou_matrix

    @staticmethod
    def _iou(bbox1, bbox2):
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        return intersection / union if union > 0 else 0.0

    # Result Combination (Compatible with PoseTrack21 Multi-Sequence Evaluation)
    def combine_sequences(self, all_res):
        combined = {field: 0.0 for field in self.float_fields}
        total_count = {j: np.zeros(2) for j in self.core_joints}

        for seq_res in all_res.values():
            for core_joint in self.core_joints:
                pck01 = seq_res[f'PCK@{0.1}_{core_joint}']
                pck005 = seq_res[f'PCK@{0.05}_{core_joint}']
                # Weight by total number of joints per sequence (assume 1000 valid joints per sequence, adjust if needed)
                seq_total = 1000 if pck01 > 0 else 0
                total_count[core_joint][0] += seq_total
                total_count[core_joint][1] += seq_total
                combined[f'PCK@{0.1}_{core_joint}'] += pck01 * seq_total
                combined[f'PCK@{0.05}_{core_joint}'] += pck005 * seq_total

        # Normalization
        for core_joint in self.core_joints:
            if total_count[core_joint][0] > 0:
                combined[f'PCK@{0.1}_{core_joint}'] /= total_count[core_joint][0]
            if total_count[core_joint][1] > 0:
                combined[f'PCK@{0.05}_{core_joint}'] /= total_count[core_joint][1]

        # Total Average
        pck01_list = [combined[f'PCK@{0.1}_{j}'] for j in self.core_joints if total_count[j][0] > 0]
        pck005_list = [combined[f'PCK@{0.05}_{j}'] for j in self.core_joints if total_count[j][1] > 0]
        combined[f'PCK@{0.1}_Total'] = np.mean(pck01_list) if pck01_list else 0.0
        combined[f'PCK@{0.05}_Total'] = np.mean(pck005_list) if pck005_list else 0.0

        return combined

    # Combination Logic Adapted for PoseTrack21 Evaluation Framework
    def combine_classes_class_averaged(self, all_res):
        combined = {field: 0.0 for field in self.float_fields}
        num_classes = len(all_res)
        for seq_res in all_res.values():
            for field in self.float_fields:
                combined[field] += seq_res[field] / num_classes
        return combined

    def combine_classes_det_averaged(self, all_res):
        return self.combine_sequences(all_res)

    # Paper Format Output (Directly for Latex)
    def print_table(self, table_res, tracker, cls):
        print(f'\n=== PoseTrack21 PCK Metrics (Class: {cls}) ===')
        combined = table_res['COMBINED_SEQ']
        
        # PCK@0.1
        print('PCK@0.1 & Head & Shoulder & Elbow & Wrist & Hip & Knee & Ankle & Total \\\\')
        pck01_vals = [f"{combined[f'PCK@{0.1}_{j}']*100:.1f}" for j in self.core_joints] + \
                     [f"{combined[f'PCK@{0.1}_Total']*100:.1f}"]
        print(' & ' + ' & '.join(pck01_vals) + ' \\\\')
        
        # PCK@0.05
        print('PCK@0.05 & Head & Shoulder & Elbow & Wrist & Hip & Knee & Ankle & Total \\\\')
        pck005_vals = [f"{combined[f'PCK@{0.05}_{j}']*100:.1f}" for j in self.core_joints] + \
                      [f"{combined[f'PCK@{0.05}_Total']*100:.1f}"]
        print(' & ' + ' & '.join(pck005_vals) + ' \\\\')

    def print_paper_summary(self, table_res, tracker, cls):
        self.print_table(table_res, tracker, cls)

    def summary_results(self, table_res):
        res = {}
        combined = table_res['COMBINED_SEQ']
        for field in self.summary_fields:
            res[field] = f"{combined[field]*100:.1f}"
        return res