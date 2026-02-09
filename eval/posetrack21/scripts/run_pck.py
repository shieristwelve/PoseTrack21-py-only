import sys
import os
import argparse
from multiprocessing import freeze_support

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import posetrack21.trackeval as trackeval  # noqa: E402

if __name__ == '__main__':
    freeze_support()
    # 1. Configuration (Only retain PCK metric)
    default_eval_config = trackeval.Evaluator.get_default_eval_config()
    default_dataset_config = trackeval.datasets.PoseTrack.get_default_dataset_config()
    default_dataset_config['SEQ_DIR_FORMAT'] = '{gt_folder}/{seq}'  # Adapt to your ground truth path structure
    default_metrics_config = {'METRICS': ['PCK']}  # Evaluate only PCK

    # Merge configurations
    config = {**default_eval_config, **default_dataset_config, **default_metrics_config}

    # 2. Command line argument parsing
    parser = argparse.ArgumentParser()
    for setting in config.keys():
        if type(config[setting]) == bool:
            parser.add_argument(f"--{setting}", type=str, choices=['True', 'False'], default=str(config[setting]))
        elif type(config[setting]) == list or type(config[setting]) == type(None):
            parser.add_argument(f"--{setting}", nargs='+', default=config[setting])
        else:
            parser.add_argument(f"--{setting}", default=config[setting])
    
    args = parser.parse_args().__dict__
    for setting in args.keys():
        if args[setting] is not None:
            if type(config[setting]) == bool:
                x = args[setting] == 'True'
            elif type(config[setting]) == int:
                x = int(args[setting])
            else:
                x = args[setting]
            config[setting] = x

    # 3. Extract sub-configurations
    eval_config = {k: v for k, v in config.items() if k in default_eval_config.keys()}
    dataset_config = {k: v for k, v in config.items() if k in default_dataset_config.keys()}
    metrics_config = {k: v for k, v in config.items() if k in default_metrics_config.keys()}

    # 4. Force print results (Critical)
    eval_config['PRINT_RESULTS'] = True
    eval_config['PRINT_PAPER_SUMMARY'] = True
    eval_config['VERBOSE'] = False  # Disable redundant logs

    # 5. Initialize evaluator, dataset, and metrics
    evaluator = trackeval.PoseEvaluator(eval_config)
    dataset_list = [trackeval.datasets.PoseTrack(dataset_config)]
    metrics_list = []

    # Load only PCK metric
    if 'PCK' in metrics_config['METRICS'] and hasattr(trackeval.metrics, 'PCK'):
        metrics_list.append(trackeval.metrics.PCK())

    if len(metrics_list) == 0:
        raise Exception('PCK metric not found. Please check if pck.py is in the correct path')

    # 6. Run evaluation
    evaluator.evaluate(dataset_list, metrics_list)
