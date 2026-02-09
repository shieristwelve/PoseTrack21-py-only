import json
import os
import sys
import numpy as np
import argparse

from .evaluateAP import evaluateAP
from .evaluateTracking import evaluateTracking

from . import eval_helpers
from .eval_helpers import Joint

def parseArgs():

    parser = argparse.ArgumentParser(description="Evaluation of Pose Estimation and Tracking (PoseTrack)")
    parser.add_argument("-g", "--groundTruth",required=False,type=str,help="Directory containing ground truth annotatations per sequence in json format")
    parser.add_argument("-p", "--predictions",required=False,type=str,help="Directory containing predictions per sequence in json format")
    parser.add_argument("-e", "--evalPoseEstimation",required=False,action="store_true",help="Evaluation of per-frame  multi-person pose estimation using AP metric")
    parser.add_argument("-t", "--evalPoseTracking",required=False,action="store_true",help="Evaluation of video-based  multi-person pose tracking using MOT metrics")
    parser.add_argument("-s","--saveEvalPerSequence",required=False,action="store_true",help="Save evaluation results per sequence",default=False)
    parser.add_argument("-o", "--outputDir",required=False,type=str,help="Output directory to save the results",default="./out")
    return parser.parse_args()


def main():

    args = parseArgs()
    print(args)
    argv = ['',args.groundTruth,args.predictions]

    print("Loading data")
    gtFramesAll,prFramesAll = eval_helpers.load_data_dir(argv)

    print("# gt frames  :", len(gtFramesAll))
    print("# pred frames:", len(prFramesAll))

    if (not os.path.exists(args.outputDir)):
        os.makedirs(args.outputDir)
        
    if (args.evalPoseTracking):
        metricsAll = evaluateTracking(gtFramesAll,prFramesAll,args.outputDir,True,args.saveEvalPerSequence)
    
        joint_count = Joint().count
        metrics = np.zeros([joint_count + 6, 1])  
        for i in range(joint_count + 1):
            metrics[i, 0] = metricsAll['mota'][0, i]          # MOTA
        metrics[joint_count + 1, 0] = metricsAll['motp'][0, joint_count]  # MOTP
        metrics[joint_count + 2, 0] = metricsAll['pre'][0, joint_count]   # Pre
        metrics[joint_count + 3, 0] = metricsAll['rec'][0, joint_count]   # Rec
        metrics[joint_count + 4, 0] = metricsAll['ids'][0, joint_count]   # IDS
        metrics[joint_count + 5, 0] = metricsAll['hota'][0, joint_count]  # HOTA
    
        print("\nIDS + HOTA")
        print("MOTA  MOTP  Precision  Recall  ID Switches  HOTA")
        eval_helpers.printTable(metrics, motHeader=True)
    
        print("\nHOTA ")
        hota_data = np.zeros([joint_count + 2, 2])
        for i in range(joint_count + 1):
            hota_data[i + 1, 0] = i
            hota_data[i + 1, 1] = metricsAll['hota'][0, i]
        eval_helpers.printTable(hota_data, motHeader=False)
        
    '''if (args.evalPoseTracking):
        print("Evaluation of video-based multi-person pose tracking")
        metricsAll = evaluateTracking(gtFramesAll,prFramesAll,args.outputDir,True,args.saveEvalPerSequence)
    
        joint_count = Joint().count
        metrics = np.zeros([joint_count + 5, 1])  
        for i in range(joint_count + 1):
            metrics[i, 0] = metricsAll['mota'][0, i]          # MOTA
        metrics[joint_count + 1, 0] = metricsAll['motp'][0, joint_count]  
        metrics[joint_count + 2, 0] = metricsAll['pre'][0, joint_count]  
        metrics[joint_count + 3, 0] = metricsAll['rec'][0, joint_count]   
        metrics[joint_count + 4, 0] = metricsAll['ids'][0, joint_count]   
    
        print("\n IDS")
        print("MOTA  MOTP  Precision  Recall  ID Switches (IDS)")
        eval_helpers.printTable(metrics, motHeader=True) 
    
        print("\nID Switches, IDS")
        ids_data = np.zeros([joint_count + 2, 2])  
        for i in range(joint_count + 1):
            ids_data[i + 1, 0] = i  
            ids_data[i + 1, 1] = metricsAll['ids'][0, i]  
        eval_helpers.printTable(ids_data, motHeader=False)'''

    '''if (args.evalPoseTracking):
        #####################################################
        # evaluate multi-person pose tracking in video (MOTA)

        # compute MOTA
        print("Evaluation of video-based  multi-person pose tracking")
        metricsAll = evaluateTracking(gtFramesAll,prFramesAll,args.outputDir,True,args.saveEvalPerSequence)
        

        metrics = np.zeros([Joint().count + 4,1])
        for i in range(Joint().count+1):
            metrics[i,0] = metricsAll['mota'][0,i]
        metrics[Joint().count+1,0] = metricsAll['motp'][0,Joint().count]
        metrics[Joint().count+2,0] = metricsAll['pre'][0,Joint().count]
        metrics[Joint().count+3,0] = metricsAll['rec'][0,Joint().count]

        # print AP
        print("Multiple Object Tracking (MOT) metrics:")
        eval_helpers.printTable(metrics,motHeader=True)'''

if __name__ == "__main__":
    main()
