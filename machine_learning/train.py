import pickle
import numpy as np
import sys
import copy
import gc
from tqdm import tqdm
import random

sys.modules['numpy._core'] = np.core

from time import time
import json
import math

import torch
from torch.optim.lr_scheduler import LambdaLR

from datetime import datetime

import argparse
import neptune

import os

import models.InformerAutoregressivePrediction as autoformer
import importlib


from analyse import shapley, interpret, correlation
from train_val_template import preprocess, validate, train

import wandb

from label_def import label2idx

def init_neptune(args):

    with open(".neptune_tok", "r") as f:
        tok = f.read()

        run = neptune.init_run(
        project="halcyon/collapse",
        api_token=tok,
    )

    # add all args as run parameters

    arguments = [a for a in dir(args) if not a.startswith("_")]

    for a in arguments:
        run[f"parameters/{a}"] = getattr(args,a)

    return run


def init_wandb(args):
    run = wandb.init(
        project="mc",           
        name=getattr(args, "name", None),  
        config=vars(args),           
        tags=[args.tag],  
    )
    return run


def clone_args(args, updates=None):

    args_copy = copy.deepcopy(args)
    if updates:
        for k, v in updates.items():
            setattr(args_copy, k, v)
    return args_copy

def test(test_pickle, part, savepath, model, args, device, run, 
         normalize, threshs=[0.5], balanced=False):

    with open(test_pickle, "rb") as test_pkl:
        test_dct = pickle.load(test_pkl)
        if args.dataset == "umm" and args.task == "class":
            test_x, test_y = preprocess(test_dct, args, normalize=args.normalize)
            print(f"Loaded testing data with shape ({len(test_x)}, length, {test_x[0].shape[-1]}) and {len(test_y)}.")
            if balanced:
                # create balanced test set
                pos_indices = [i for i, y in enumerate(test_y) if y == 1]
                neg_indices = [i for i, y in enumerate(test_y) if y == 0]
                n_pos = len(pos_indices)
                n_neg = len(neg_indices)
                n_samples = min(n_pos, n_neg)
                selected_pos_indices = np.random.choice(pos_indices, n_samples, replace=False)
                selected_neg_indices = np.random.choice(neg_indices, n_samples, replace=False)
                selected_indices = np.concatenate([selected_pos_indices, selected_neg_indices])
                np.random.shuffle(selected_indices)
                test_x = [test_x[i] for i in selected_indices]
                test_y = [test_y[i] for i in selected_indices]
                print(f"Balanced test set to {len(test_y)} samples ({n_samples} pos and {n_samples} neg).")
            
            tst_loss_p, tst_f1, tst_thrsh, tst_auroc, tst_tp, tst_tn, tst_fp, tst_fn = validate(
                test_x,
                test_y,
                savepath,
                model,
                args,
                device,
                run,
                part=part,
                normalize=normalize,
                threshs=threshs,
            )
            print(f"Tested, achieved {tst_loss_p} loss, {tst_auroc} auroc, {tst_f1} f1 at {tst_thrsh} threshold, finishing up!")
    return {part: {'f1': tst_f1, 'auroc': tst_auroc, 'thrsh': tst_thrsh,
            'tp': tst_tp[0], 'tn': tst_tn[0], 'fp': tst_fp[0], 'fn': tst_fn[0],
            'num_samples': len(test_y), 'num_pos': sum(test_y), 'num_neg': len(test_y) - sum(test_y)}}
        
def json_safe(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return str(obj) 


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)




def train_main(args):
    seed_everything(args.seed)
    if args.wandb:
        run = init_wandb(args)
    else:
        run = {}
        
    print(args)
    print(f" *********** Starting run {args.name} ! *********** ")

    print(" =========== Start Preprocessing! ===========")
    ext = ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device {device}.")

    if args.cross_valid:
        print("Cross-validation is enabled.")
        print(f"fold {args.fold}")
        train_pickle = f"data/dataset-{args.dataset}/preprocessed_cv5/fold_{args.fold}/train_3fold.pickle"
        normalizers_path = f"data/dataset-{args.dataset}/preprocessed_cv5/fold_{args.fold}/normalizers.pickle"
        valid_pickle = f"data/dataset-{args.dataset}/preprocessed_cv5/fold_{args.fold}/valid.pickle"
        test_pickle = f"data/dataset-{args.dataset}/preprocessed_cv5/fold_{args.fold}/test.pickle"
    else:
        print("Cross-validation is disabled.")
        train_pickle = f"data/dataset-{args.dataset}/preprocessed/train{ext}.pickle"
        normalizers_path = f"data/dataset-{args.dataset}/preprocessed/normalizers.pickle"
        valid_pickle = f"data/dataset-{args.dataset}/preprocessed/valid{ext}.pickle"
        test_pickle = f"data/dataset-{args.dataset}/preprocessed/test{ext}.pickle"


    with open(train_pickle, "rb") as trn_pkl:
        try:
            trn_dct = pickle.load(trn_pkl)
        except Exception as e:
            print(f"Error loading training data from {train_pickle}: {e}")
            raise e
        train_x, train_y = preprocess(trn_dct, args, normalize=args.normalize)
        num_pos = sum(train_y)
        num_neg = len(train_y) - num_pos
        pos_weight = 0.5 * num_neg / num_pos
        args.pos_weight = pos_weight
        print(f"Using pos_weight of {args.pos_weight} (num_pos: {num_pos}, num_neg: {num_neg}).")
        wandb.config.update({"pos_weight": args.pos_weight}, allow_val_change=True)
        print(f"Loaded training data with shape ({len(train_x)}, length, {train_x[0].shape[-1]}) and {len(train_y)}.")
    # ----- Normalization using train data -----
    if not os.path.isfile(normalizers_path):
        # create mean and std if they dont exist using train data
        d = train_x[0].shape[-1]
        sum_x = np.zeros((1, d), dtype=np.float64)
        sum_x2 = np.zeros((1, d), dtype=np.float64)
        count = 0

        for x in train_x:
            x = x.astype(np.float64)
            sum_x += x.sum(axis=0, keepdims=True)
            sum_x2 += (x ** 2).sum(axis=0, keepdims=True)
            count += x.shape[0]

        mean_trn = sum_x / count
        std_trn = np.sqrt(sum_x2 / count - mean_trn ** 2)
        with open(normalizers_path, "wb") as f:
            pickle.dump((mean_trn, std_trn), f)

            print(f"Saved normalizers at {normalizers_path}.")
    else:
        with open(normalizers_path, "rb") as f:
            mean_trn, std_trn = pickle.load(f)
            print(f"Loaded normalizers from {normalizers_path}.")
    print(f"Normalizers shape: {mean_trn.shape}, {std_trn.shape}.")

    with open(valid_pickle, "rb") as val_pkl:
        val_dct = pickle.load(val_pkl)
        val_x, val_y = preprocess(val_dct, args, normalize=args.normalize)
        print(f"Loaded validation data with shape ({len(val_x)}, length, {val_x[0].shape[-1]}) and {len(val_y)}.")
        if args.balanced_val:
            # create balanced val set
            pos_indices = [i for i, y in enumerate(val_y) if y == 1]
            neg_indices = [i for i, y in enumerate(val_y) if y == 0]
            n_pos = len(pos_indices)
            n_neg = len(neg_indices)
            n_samples = min(n_pos, n_neg)
            selected_pos_indices = np.random.choice(pos_indices, n_samples, replace=False)
            selected_neg_indices = np.random.choice(neg_indices, n_samples, replace=False)
            selected_indices = np.concatenate([selected_pos_indices, selected_neg_indices])
            np.random.shuffle(selected_indices)
            val_x = [val_x[i] for i in selected_indices]
            val_y = [val_y[i] for i in selected_indices]
            print(f"Balanced val set to {len(val_y)} samples ({n_samples} pos and {n_samples} neg).")

    mean_trn = torch.Tensor(mean_trn).to(dtype=torch.float32).to(device)
    std_trn = torch.Tensor(std_trn).to(dtype=torch.float32).to(device)
    normalize = lambda t: (t.to(mean_trn.device) - mean_trn) / (std_trn + 1e-8)
    print(" =========== Preprocessing done! ===========")

    # ---------- MODEL SETUP ----------
    importlib.reload(autoformer)

    model = autoformer.Model(args)

    if args.pretrained_model:
        model.load_state_dict(torch.load(args.pretrained_model, weights_only=True))
    model = model.to(device)
    # ---------- HYPERPARAMETER SETUP ----------

    sample_divisor = 1
    samples_per_epoch = int(len(train_x)/sample_divisor)
    samples_per_epoch = min((samples_per_epoch, len(train_x)))


    # ---------- OPTIMIZER SETUP ---------
    # scheduler = ReduceLROnPlateau(optimizer, 'min', patience=3)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    def lr_lambda(current_step):
        warmup_steps = args.warmup_steps
        total_steps = args.decay_steps

        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))

        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        # fixed: clamp
        progress = min(1.0, max(0.0, progress))

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)
    torch.compile(model)
    # ---------- CHECKPOINT SETUP ----------
    savedir  = os.path.join(args.savedir + args.name + "_FROM_" + (args.pretrained_model.split("/")[-1] if args.pretrained_model else "NONE") + datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    savepath = os.path.join(savedir, args.name+"_FROM_" + (args.pretrained_model.split("/")[-1] if args.pretrained_model else "NONE"))

    print(f"Model Name for this run is {args.name}")
    print(f"Model will be saved at {savedir}")


    if args.correlation:
        correlation(train_x, savepath, args.feats)
        print(f"Did correlation analysis, exiting.")
        if args.neptune:
            run.stop()
        if args.wandb:
            run.finish()
            
        exit()

    # ---------- TESTING -------
    if args.eval_only:

        if args.eval_test:
            with open(test_pickle, "rb") as tst_pkl:
                tst_dct = pickle.load(tst_pkl)
                eval_x, eval_y = preprocess(tst_dct, args, normalize=args.normalize)
                print(f"Loaded testing data with shape ({len(eval_x)}, length, {eval_x[0].shape[-1]}) and {len(eval_y)}.")
           
        else:
            eval_x = val_x
            eval_y = val_y

        tst_loss_p, tst_f1, tst_thrsh, tst_auroc, tst_tp, tst_tn, tst_fp, tst_fn = validate(
            eval_x,
            eval_y,
            savepath,
            model,
            args,
            device,
            run,
            part="test",
            predict=args.predict,
            normalize=normalize,
        )

        print(f"Tested, achieved {tst_loss_p} loss, {tst_auroc} auroc, {tst_f1} f1 at {tst_thrsh} threshold, finishing up!")

        if args.neptune:
            run.stop()
        if args.wandb:
            run.finish()    
        
        exit()

    if args.interpret:

        interpret(val_x, model, args, normalize=normalize)

        print(f"Interpreted model, finishing up!")

        if args.neptune:
            run.stop()
        if args.wandb:
            run.finish()
        exit()

    if args.shap:

        shapley(val_x, model, args, savepath, normalize=normalize)

        print(f"Shapley'd model, finishing up!")

        if args.neptune:
            run.stop()
        if args.wandb:
            run.finish()
        exit()


    # ---------- TRAINING -------

    ckpt_auroc, ckpt_f1, best_f1_thrsh, best_auroc_thrsh, best_f1_epoch, best_auroc_epoch = train(
        train_x,
        train_y,
        savepath,
        model,
        args,
        run,
        samples_per_epoch,
        normalize,
        val_x,
        val_y,
        optimizer,
        scheduler,
        device
    )
    print("Training finished, starting testing!")
    
    
    all_labels = list(label2idx.keys())
    
    ckpts = {'auroc': ckpt_auroc, 'f1': ckpt_f1}
    results = {'f1_thrsh': best_f1_thrsh, 'auroc_thrsh': best_auroc_thrsh, 'f1_epoch': best_f1_epoch, 'auroc_epoch': best_auroc_epoch}
    results.update(ckpts)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    # args_gold = clone_args(args, updates={"label": "gold"})  # use S3 labels for UMM classification task
    # args_sep = clone_args(args, updates={"label": "S3"})  # use S3 labels for UMM classification task
    for metric, ckpt in ckpts.items():
        print(f"Loading best model from {ckpt} for testing.")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        del state
        # unbalanced
        # if not args.balanced_val:
            # results.update(test(test_pickle, f"test_gold_{metric}", savepath, model, args_gold, device, run, normalize, threshs=[results[f'{metric}_thrsh']]))
        for label in tqdm(all_labels):
            print(f"Testing on label {label} with best {metric} checkpoint.")
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            
            current_args = clone_args(args, updates={"label": label})
            results.update(test(test_pickle, f"test_{label2idx[label]}_{metric}", savepath, model, 
                                current_args, device, run, normalize, threshs=[results[f'{metric}_thrsh']], 
                                balanced=args.balanced_val))
            
    results = {f"{label2idx[args.label]}-{args.interval}": results}
    output_dir = os.path.join('prediction_results', f"{args.group}")
    os.makedirs(output_dir, exist_ok=True)
    filename = (
        f"{label2idx[args.label]}_{args.interval}_{args.fold}"
        f"{'_balanced' if args.balanced_val else ''}"
        f"{'_growing' if args.growing else '_sliding'}"
        f"_{args.min_hours}.json"
    )

    save_path = os.path.join(output_dir, filename)

    with open(save_path, "w") as f:
        json.dump(results, f, indent=4, default=json_safe)

    print(f"Saved results to {save_path}")

    if args.neptune:
        run.stop()
    if args.wandb:
        run.finish()