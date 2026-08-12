from sklearn.metrics import roc_auc_score, f1_score
import numpy as np
import os
import json
from tqdm.auto import tqdm
import pandas as pd

folder_name = "window_6_3e-5_400_70000_75"
num_defs = 9

seeds = [40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
eval_seeds = [0, 1, 2 ,3 ,4 ,5, 6, 7, 8, 9]
f1_implementation = [1, 0.06, 0.11, 0.13, 0.18, 0.19, 0.20, 0.26, 0.27, 0.28]
count_sepsis_cases = [705, 451, 713, 403, 391, 464, 662, 572, 715, 755]  


def f1(x, y):
    return f1_score(y, x)

def auroc(x, y):
    return roc_auc_score(y, x)

def permutation_test(x1s, x2s, y, score_func, n_permutations):
    def permute_arrays(x1, x2):
        mask = np.random.random(len(x1)) <= 0.5
        x1_n = np.where(mask, x1, x2)
        x2_n = np.where(mask, x2, x1)
        return x1_n, x2_n
    
    c = 0
    x1_dense = np.array(x1s).ravel()
    x2_dense = np.array(x2s).ravel()
    y_dense = np.tile(y, len(x1s))
    score_delta = np.abs(score_func(x1_dense, y_dense) - score_func(x2_dense, y_dense))
    for _ in range(n_permutations):
        x1_p, x2_p = permute_arrays(x1_dense, x2_dense)
        score_delta_per =  np.abs(score_func(x1_p, y_dense) - score_func(x2_p, y_dense))
        if score_delta_per >= score_delta:
            c += 1
    return (c+1)/(n_permutations+1)




def get_predictions_and_gt(num, data_dir):
    with open(os.path.join(data_dir, f"{num}_0_auroc.json"), 'r') as f:
        data = json.load(f)
    x = [dic["predicted_label"] for dic in data["predictions"]]
    y = data["test_y"]
    return x, y

def do_permutation_test(args):
    folder_name = args.group
    num_defs = 9

    seeds = [40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
    eval_seeds = [0, 1, 2 ,3 ,4 ,5, 6, 7, 8, 9]
    f1_implementation = [1, 0.06, 0.11, 0.13, 0.18, 0.19, 0.20, 0.26, 0.27, 0.28]
    count_sepsis_cases = [705, 451, 713, 403, 391, 464, 662, 572, 715, 755] 
    order_in_experiment = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9]
    gold_def = 0
    p_values_f1 = np.ones((num_defs+1, num_defs+1))
    p_values_auroc = np.ones((num_defs+1, num_defs+1))
    f1_dic = {i:[] for i in range(num_defs+1)}
    auroc_dic = {i:[] for i in range(num_defs+1)}

    for eval_seed in eval_seeds:
        x1s = []
        for seed in seeds:
            data_dir = "prediction_results/" + folder_name + f"_{seed}/predictions_{eval_seed}" 
            x1, y = get_predictions_and_gt(0, data_dir)
            x1s.append(x1)

        for i in tqdm(range(num_defs+1)):
            x2s = []
            for seed in seeds:
                data_dir = "prediction_results/" + folder_name + f"_{seed}/predictions_{eval_seed}" 
                x2, _ = get_predictions_and_gt(i, data_dir)
                x2s.append(x2)
            p_value = permutation_test(x1s, x2s, y, f1, 10000)
            f1_dic[i].append(p_value)
            p_value = permutation_test(x1s, x2s, y, auroc, 10000)
            auroc_dic[i].append(p_value)

    print("f1", f1_dic)
    print("auroc:", auroc_dic)


    pred_f1, pred_auroc, pred_f1_max, pred_auroc_max, pred_f1_std, pred_auroc_std, p_f1, p_auroc = [], [], [], [], [], [], [], []
    for i in order_in_experiment:
        f1_s, auroc_s = [], []
        for eval_seed in eval_seeds:
            for seed in seeds:
                data_dir = "prediction_results/" + folder_name + f"_{seed}/predictions_{eval_seed}"
                with open(os.path.join(data_dir, f"{i}_0_auroc.json"), 'r') as f:
                    data = json.load(f)
                f1_s.append(data["f1"])
                auroc_s.append(data["auroc"])
        pred_f1.append(np.mean(f1_s))
        pred_auroc.append(np.mean(auroc_s))
        pred_f1_std.append(np.std(f1_s))
        pred_auroc_std.append(np.std(auroc_s))
        p_f1.append(f1_dic[i])
        p_auroc.append(auroc_dic[i])
        pred_f1_max.append(np.max(f1_s))
        pred_auroc_max.append(np.max(auroc_s))
        
        
        

    df = pd.DataFrame({"# Sepsis Cases": count_sepsis_cases, "Implementation F1": f1_implementation,
                    "Prediction F1": pred_f1, "Prediction F1 (std)": pred_f1_std,
                    "Prediction AUROC":pred_auroc, "Prediction AUROC (std)": pred_auroc_std,
                    "p-Value (f1)": p_f1, "p-Value (AUROC)": p_auroc,
                    "Prediction F1 (max)": pred_f1_max, "Prediction AUROC (max)": pred_auroc_max})

    df.to_csv("results/experiment_3_table.csv")