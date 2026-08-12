import torch
from train import test, seed_everything, parse_args, clone_args, create_balanced_test_set
import json
from tqdm import tqdm
from label_def import idx2label, label2idx
import os
import pickle

import models.InformerAutoregressivePrediction as autoformer
import importlib
importlib.reload(autoformer)


def load_json(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data

def eval_seed(args, label2idx, test_seed):
    ext = ""
    random_seed = 0
    args = clone_args(args, updates={"predict": True, "seed": random_seed})
    seed_everything(random_seed)
    if args.cross_valid:
        normalizers_path = f"data/dataset-{args.dataset}/preprocessed_cv5/fold_{args.fold}/normalizers.pickle"
        test_pickle = f"data/dataset-{args.dataset}/preprocessed_cv5/fold_{args.fold}/test.pickle"
    else:
        normalizers_path = f"data/dataset-{args.dataset}/preprocessed/normalizers.pickle"
        test_pickle = f"data/dataset-{args.dataset}/preprocessed/test{ext}.pickle"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    with open(normalizers_path, "rb") as f:
        mean_trn, std_trn = pickle.load(f)
        print(f"Loaded normalizers from {normalizers_path}.")
        print(f"Normalizers shape: {mean_trn.shape}, {std_trn.shape}.")
    mean_trn = torch.Tensor(mean_trn).to(dtype=torch.float32).to(device)
    std_trn = torch.Tensor(std_trn).to(dtype=torch.float32).to(device)
    normalize = lambda t: (t.to(mean_trn.device) - mean_trn) / (std_trn + 1e-8)

    metric = "auroc"
    all_labels = list(label2idx.keys())
    test_data_dic = {}
    for label in all_labels:
        current_args = clone_args(args, updates={"label": label})
        seed_everything(test_seed)
        test_data = create_balanced_test_set(test_pickle, current_args, balanced=args.balanced_val)
        test_data_dic[label] = test_data
    seed_everything(args.seed)
    for json_path in tqdm(os.listdir('prediction_results/'+ args.group)):
        if json_path.endswith(".json") and '_' in json_path:
            print(f"Processing {json_path}...")
            results = list(load_json(os.path.join('prediction_results/'+ args.group, json_path)).values())[0]
            train_label_idx = json_path.split('_')[0]
            ckpt_path = results[metric]
            savepath = ckpt_path.split("_best", 1)[0]
            model = autoformer.Model(args)
            model.load_state_dict(torch.load(ckpt_path, weights_only=True))
            model = model.to(device)
            model.eval()
            print(f"Loaded model from {ckpt_path}")

            run = None

            for label in tqdm(all_labels):
                print(f"Testing on label {label} with best {metric} checkpoint.")
                
                test_data = test_data_dic[label]
                current_args = clone_args(args, updates={"label": label})
                ret = test(test_data, f"test_{label2idx[label]}_{metric}", savepath, model, 
                                    current_args, device, run, normalize, 
                                    threshs=[results[f'{metric}_thrsh']])
                predictions = ret[f"test_{label2idx[label]}_{metric}"]['predictions']
                f1 = ret[f"test_{label2idx[label]}_{metric}"]['f1']
                tp = ret[f"test_{label2idx[label]}_{metric}"]['tp']
                fp = ret[f"test_{label2idx[label]}_{metric}"]['fp']
                tn = ret[f"test_{label2idx[label]}_{metric}"]['tn']
                fn = ret[f"test_{label2idx[label]}_{metric}"]['fn']
                auroc = ret[f"test_{label2idx[label]}_{metric}"]['auroc']
                ret = {
                    'tp': tp,
                    'fp': fp,
                    'tn': tn,
                    'fn': fn,
                    'f1': f1,
                    'auroc': auroc,
                    'thresh': results[f'{metric}_thrsh'],
                    'test_y':[float(x) for x in test_data[1]],
                    'predictions': predictions
                }
                os.makedirs('prediction_results/'+ args.group + "/predictions", exist_ok=True)
                with open('prediction_results/'+ args.group + f"/predictions/{train_label_idx}_{label2idx[label]}_{metric}.json", "w") as f:
                    json.dump(ret, f, indent=4)