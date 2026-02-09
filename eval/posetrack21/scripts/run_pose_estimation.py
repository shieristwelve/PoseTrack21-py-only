import sys
import os
import argparse
from multiprocessing import freeze_support

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import posetrack21.trackeval as trackeval  # noqa: E402

if __name__ == '__main__':
    freeze_support()
    # Command line interface:
    default_eval_config = trackeval.Evaluator.get_default_eval_config()
    default_dataset_config = trackeval.datasets.PoseTrack.get_default_dataset_config()
    default_dataset_config['SEQ_DIR_FORMAT'] = '{gt_folder}/{seq}'
    default_metrics_config = {
        'METRICS': ['PosemAP', 'PCK'],
    }
    config = {**default_eval_config, **default_dataset_config, **default_metrics_config}  # Merge default configs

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
                if args[setting] == 'True':
                    x = True
                elif args[setting] == 'False':
                    x = False
                else:
                    raise Exception(f'Command line parameter {setting} must be True or False')
            elif type(config[setting]) == int:
                x = int(args[setting])
            elif type(args[setting]) == type(None):
                x = None
            else:
                x = args[setting]
            config[setting] = x

    # Key Modification 1: Enable result printing (force tool to output tables)
    eval_config = {
        k: v for k, v in config.items() if k in default_eval_config.keys()
    }
    eval_config['PRINT_RESULTS'] = True  # Force print per-sequence results
    eval_config['PRINT_PAPER_SUMMARY'] = True  # Force print paper-format summary
    eval_config['VERBOSE'] = True  # Show detailed logs (facilitates troubleshooting)

    dataset_config = {k: v for k, v in config.items() if k in default_dataset_config.keys()}

    evaluator = trackeval.PoseEvaluator(eval_config)
    dataset_list = [trackeval.datasets.PoseTrack(dataset_config)]
    metrics_list = []
    
    selected_metrics = config['METRICS']
    
    for metric_name in selected_metrics:
        if metric_name == 'PosemAP' and hasattr(trackeval.metrics, 'PosemAP'):
            metrics_list.append(trackeval.metrics.PosemAP())
        elif metric_name == 'PCK' and hasattr(trackeval.metrics, 'PCK'):
            pck_metric = trackeval.metrics.PCK()  
            metrics_list.append(pck_metric)
    
    if len(metrics_list) == 0:
        raise Exception('No metrics selected for evaluation')
    
    # Key Modification 2: Manually trigger result printing (tool only calculates by default without printing)
    results = evaluator.evaluate(dataset_list, metrics_list)
    
    # Key Modification 3: Fix results traversal (handle tuple return type)
    # Extract result dictionary from tool's return value
    if isinstance(results, tuple):
        results_dict = results[0]  # Tool returns (detailed_results, summary_results)
    else:
        results_dict = results

    # Key Modification 4: Iterate through fixed results dict
    for dataset_name, dataset_results in results_dict.items():
        for tracker_name, tracker_results in dataset_results.items():
            for cls_name, cls_results in tracker_results.items():
                print(f"\n==================== Final Evaluation Results ({tracker_name} - {cls_name}) ====================")
                # Print results for each metric
                for metric in metrics_list:
                    metric_name = metric.get_name()
                    metric_results = cls_results[metric_name]
                    # Call metric's print methods (PCK format already adapted, PosemAP has built-in format)
                    metric.print_table(metric_results, tracker_name, cls_name)
                    metric.print_paper_summary(metric_results, tracker_name, cls_name)
                    print(f"Total sequences evaluated: {len(cls_results[metric_name])}")
                    print(f"First sequence PCK results: {cls_results[metric_name][list(cls_results[metric_name].keys())[0]]}")
                    
    