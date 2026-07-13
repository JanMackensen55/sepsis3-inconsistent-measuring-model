import pickle
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, roc_curve, average_precision_score

import torch
import torch.nn.functional as F
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np

from datetime import datetime

from tqdm import tqdm
import wandb
import pandas as pd
from typing import List, Tuple

import os

from sepsis_3 import sepsis3


class AverageMeter:
    """
    Computes and stores the running average of some metric.
    Useful for things like batch-wise AUROC, loss, etc.
    """
    def __init__(self, name="meter", fmt=":.4f"):
        self.name = name
        self.fmt  = fmt
        self.reset()

    def reset(self):
        self.val   = 0.0   # most recent
        self.avg   = 0.0   # running avg
        self.sum   = 0.0   # running sum
        self.count = 0.0   # running denominator

    def update(self, val: float, n: int=1):
        self.val = float(val)
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"

def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H:%M:%S")


def get_growing_windows(x, y, min_hours=24, interval=6, stride=6):
    """
    x: (n, d) array of input data
    y: (n,)   array of labels
    returns:
        X: list of (m, d) arrays, where m ranges from min_hours to n
        Y: list of scalar labels, corresponding to the last label in each window
    """
    X = []
    Y = []
    n = x.shape[0]
    assert n == y.shape[0], (x.shape, y.shape)
    if y.sum() > 0:
        first_positive = np.argmax(y > 0) + 1
        x = x[min_hours:first_positive]
        y = y[min_hours:first_positive]
    else:
        x = x[min_hours:]
        y = y[min_hours:]
        
    for i in range(len(y)):
        if i + 1 < interval:
            continue
        
        if y[i] > 0:
            X = X[:-1]
            Y = Y[:-1]
            
        if (i % stride) == 0 or y[i] > 0:
            X.append(x[:i+1-interval])
            Y.append(y[i])

    return X, Y


def get_sliding_windows(x, y, min_hours=0, interval=6, stride=6, window_size=48):
    """
    x: (n, d) array of input data
    y: (n,)   array of labels
    returns:
        X: list of (m, d) arrays, where m ranges from min_hours to n
        Y: list of scalar labels, corresponding to the last label in each window
    """
    X = []
    Y = []
    n = x.shape[0]
    assert n == y.shape[0], (x.shape, y.shape)
    if y.sum() > 0:
        first_positive = np.argmax(y > 0) + 1
        x = x[min_hours:first_positive]
        y = y[min_hours:first_positive]
    else:
        x = x[min_hours:]
        y = y[min_hours:]
    
    if len(y) < window_size + interval:
        return X, Y  
    
    for i in range(window_size + interval - 1, len(y)):
        
        if y[i] > 0:
            X = X[:-1]
            Y = Y[:-1]
            
        if (i % stride) == 0 or y[i] > 0:
            X.append(x[i+1-interval-window_size : i+1-interval])
            Y.append(y[i])
            assert X[-1].shape[0] == window_size, X[-1].shape

    return X, Y





def padding_windows(X, Y, max_len=1024):
    """
    X: list of np.arrays, shape (len, d)
    Y: list/array of labels, shape (len,)
    """

    lengths_pos = [x.shape[0] for x, y in zip(X, Y) if y == 1]
    if lengths_pos and max_len > max(lengths_pos):
        max_len = max(lengths_pos)
    else:
        max_len = min(max_len, max([x.shape[0] for x in X]))
    print("Max length (from positive samples):", max_len)
    min_len = 3
    if max_len < min_len:
        max_len = min_len
    d = X[0].shape[1]
    X_pad = np.zeros((len(X), max_len, d), dtype=np.float32)
    lengths = np.zeros((len(X),), dtype=np.int32)

    for i, x in enumerate(X):
        l = x.shape[0]
        lengths[i] = min(l, max_len)
        if l > max_len:
            X_pad[i] = x[-max_len:]
        else:
            X_pad[i, :l] = x

    return X_pad, lengths


class SepsisDataset(Dataset):
    def __init__(self, X_list, Y_list):
        self.X_list = X_list
        self.Y_list = Y_list  

    def __len__(self):
        return len(self.X_list)

    def __getitem__(self, idx):
        x = torch.tensor(self.X_list[idx], dtype=torch.float32)
        y = torch.tensor(self.Y_list[idx], dtype=torch.float32)
        return x, y

def collate_fn(batch):
    """batch: list of (x,y) where x is (seq_len, d)"""
    xs, ys = zip(*batch)
    X_pad, lengths = padding_windows(xs, ys)
    X_pad = torch.tensor(X_pad, dtype=torch.float32)
    Y = torch.tensor(ys, dtype=torch.float32)
    return X_pad, Y, torch.tensor(lengths)

def get_sepsis_variant(label):
    si_type = label.split("__")[-1]
    sepsis_def = sepsis3(clinical_sofa=None, si_window=None, od_definition=None, od_func=None, t_sepsis=None, si_typ=si_type, max_sofa=None, backtrack=False, onset=48)
    return sepsis_def



def get_atb_max(atb_dict, max_cnt = 16):
    return sorted(atb_dict.values(), key=lambda x: sum(x), reverse=True)[:max_cnt]

def get_atb_feature(atb_dict):
    atb_kept = [
        "Piperacillin/Tazobactam",
        "Meropenem",
        "Piperacillin/Tazobactam Kabi®",
        "Flucloxacillin",
        "Vancomycin",
        "Meropenem Eberth®",
        "Vancomycin Kabi®",
        "Linezolid",
        "Caspofungin",
        "Metronidazol",
    ]

    # infer sequence length T
    T = len(next(iter(atb_dict.values())))
    features = []
    for atb_key in atb_kept:
        atb_v = atb_dict.get(atb_key)
        atb_v = np.asarray(atb_v, dtype=np.float32)

        features.append(atb_v)

    # residual / other antibiotics
    atb_residual = np.zeros(T, dtype=np.float32)

    for k, v in atb_dict.items():
        if k not in atb_kept:
            atb_residual += np.asarray(v, dtype=np.float32)

    # binary: any residual antibiotic at this time point -> 1
    atb_residual = (atb_residual >= 1).astype(np.float32)

    features.append(atb_residual)

    # shape: (T, 11)
    atb_feature = np.stack(features, axis=1)

    return atb_feature


def preprocess(data_dict, args, normalize=False):
    X = []
    Y = []

    print("task:", args.task)

    for idx in data_dict:
        patient = data_dict[idx]

        x = patient["data_imput"] # (n, 36)
        atb = patient.get("antibiotics", None) # (n,)
        atb = get_atb_feature(atb) # (n, 11)
        bc = patient.get("blood_cultures", None) # (n,)
        fc = patient.get("fluid_cultures", None) # (n,)
        sofa = patient.get("supplementary_sofa", None) # (n, 4)
        x = np.concatenate([x, atb, bc[:, None], fc[:, None], sofa], axis=1) # (n, 36+11+2+4=53)
        assert isinstance(x, np.ndarray), type(x)
        assert len(x.shape) == 2
        assert x.shape[1] == 53, x.shape
        # if hours < 30 => discard
        if x.shape[0] <= 30:
            continue

        if "reg" in args.task.lower():
            try:
                y = patient["sofa"]["liver"]
            except KeyError as KE:
                print("KeyError:", KE)
                print(f"At index: {idx}")
                continue
        else:
            if args.dataset == "mimic":
                y = patient["sofa"]["sepsis3" + args.sepsis_type]
                if args.sepsis_type == "diff":
                    # discard last day
                    # x = x[:-1]
                    assert x.shape[0] == y.shape[0], (x.shape, y.shape)
            else:
                if args.label == "gold":
                    y = patient["sepsis_gold"]
                elif args.label == "S3":
                    y = patient["sepsis3_min_max_clinical"]
                else:
                    first_pos = patient[args.label]
                    if not isinstance(first_pos, np.ndarray):
                        y = np.zeros((x.shape[0],), dtype=np.float32)
                        if first_pos > 0:
                            y[first_pos] = 1
        assert isinstance(y, np.ndarray), type(y)
        assert len(y.shape) == 1, y.shape
        labeled_hours = len(y)

        x = x[:labeled_hours]
        y = y[:labeled_hours]
        assert len(x) == len(y), (len(x), len(y))
        if args.growing:
            x, y = get_growing_windows(x, y, min_hours=args.min_hours, interval=args.interval, stride=args.stride)
        else:
            x, y = get_sliding_windows(x, y, min_hours=args.min_hours, interval=args.interval, stride=args.stride, window_size=args.window_size)
        if len(x) == 0:
            continue
        
        X.extend(x)
        Y.extend(y)
    print("Number of samples after growing windows:", len(X))
    return X, Y # lists of unpadded arrays





def do_auroc(true, scores, save_loc, part="test"):
    # ---- Compute AUROC ----
    auroc = roc_auc_score(true, scores)
    print(f"Auroc: {auroc:.4f}")

    fpr, tpr, _ = roc_curve(true, scores)
    roc_auc = auc(fpr, tpr)

    # ---- Matplotlib Plot ----
    plt.figure(figsize=(4, 4))
    plt.plot(fpr, tpr, lw=2, label=f"ROC (AUROC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", lw=1, color="gray", label="Chance")
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.xlabel("False-Positive Rate")
    plt.ylabel("True-Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(save_loc, dpi=300)
    plt.close()
    print(f"Saved AUROC Curve at {save_loc}.")

    # log as interactive ROC
    wandb_plot = wandb.plot.roc_curve(
        y_true=true,
        y_probas=np.stack([1 - scores, scores], axis=1),  # (N, 2)
        labels=["negative", "positive"]
    )
    try:
        wandb.log({
            f"{part}/auroc": auroc,
            # f"{part}/roc_curve": wandb_plot,
            # f"{part}/roc_image": wandb.Image(save_loc)
        })
    except Exception as e:
        print("Error logging AUROC to wandb:", e)

    return auroc




def do_pr_auc(true, scores, save_loc, part="test"):
    # ---- Compute PR-AUC ----
    precision, recall, _ = precision_recall_curve(true, scores)
    pr_auc = average_precision_score(true, scores)
    print(f"PR AUC (average precision): {pr_auc:.4f}")

    # ---- Matplotlib Plot ----
    plt.figure(figsize=(4, 4))
    plt.plot(recall, precision, lw=2, label=f"PR (AUC = {pr_auc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend(loc="lower left")
    plt.tight_layout()

    plt.savefig(save_loc, dpi=300)
    plt.close()
    print(f"Saved PR Curve at {save_loc}.")


    # Interactive PR curve
    wandb_plot = wandb.plot.pr_curve(
    y_true=true,
    y_probas=np.stack([1 - scores, scores], axis=1),  # (N, 2)
    labels=["negative", "positive"]
    )
    try:
        wandb.log({
                f"{part}/pr_auroc": pr_auc,
                # f"{part}/pr_curve": wandb_plot,
                # f"{part}/pr_image": wandb.Image(save_loc)
            })
    except Exception as e:
        print("Error logging PR AUC to wandb:", e)

    return pr_auc

def validate(
        valid_x,
        valid_y,
        fore_savepath,
        model,
        args,
        device,
        run,
        part="val",
        epoch: int =0,
        normalize = lambda t: t,
        threshs: List[float]=None,
    ) -> Tuple[float]:

    valid_dataset = SepsisDataset(valid_x, valid_y)

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=False
    )

    val_loss = 0
    threshs = np.arange(args.thresh_min, args.thresh_max, args.thresh_step) if threshs is None else threshs
    print("Validation thresholds:", threshs)
    correct = [0 for _ in threshs]
    tp = [0 for _ in threshs]
    tn = [0 for _ in threshs]
    fp = [0 for _ in threshs]
    fn = [0 for _ in threshs]
    N = 0
    pos_weight = args.pos_weight
    outputs = []
    model.eval()

    if args.predict:
        predictions = []
        print("Predicting on validation ...")

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device, dtype=torch.float32))
    
    with torch.no_grad():
        for ind, (batch_x, batch_y, length) in tqdm(enumerate(valid_loader)):
            N += len(batch_x)
            if args.predict:
                predict_inp = batch_x.clone()

            if args.normalize:
                batch_x = normalize(batch_x)
            batch_x = batch_x.to(device)
            labels = batch_y.to(device)
            output = model(batch_x, mode="Classification" if args.task == "class" else "Prediction")
            
            probs = torch.sigmoid(output.detach())

            if args.predict:
                for inp, out, y in zip(predict_inp, probs, labels):
                    predictions.append({
                        "x": inp.cpu().tolist(),
                        "y": y.cpu().item(),
                        "prediction": out.item()
                    })

            if args.task == "class":
                loss = criterion(output, labels)
                with torch.no_grad():
                    lbls = labels.int()
                    for i, thresh in enumerate(threshs):
                        preds = (probs > thresh).int()

                        correct[i] += (preds == lbls).sum().item()
                        tp[i] += (preds * lbls).sum().item()
                        tn[i] += ((1-preds) * (1-lbls)).sum().item()
                        fp[i] += (preds * (1-lbls)).sum().item()
                        fn[i] += ((1-preds) * lbls).sum().item()

                    for j in range(len(lbls)):
                        if lbls[j].item() == 1:
                            pass
                            # print("Positive label prediction:", output[j].item())
                outputs.append(probs.detach().cpu().numpy().ravel())
            else:
                loss = F.mse_loss(output, labels)
            
            val_loss += loss.item()
        
        val_loss_p = val_loss / N
        
        print("logits:", output.detach().min(), output.detach().max(), output.detach().mean())
        print("probs:", probs.min(), probs.max(), probs.mean())

        valid_y = np.array(valid_y)

        if args.task == "class":
            P = valid_y.sum().item()          # number of positives
            N_neg = (1 - valid_y).sum().item() # number of negatives
            eps = 1e-8

            acc = [c / N for c in correct]  # accuracy per threshold
            sens = [tpi / (P + eps) for tpi in tp]  # sensitivity (recall, TPR)
            spec = [tni / (N_neg + eps) for tni in tn]  # specificity (TNR)

            precision = [tpi / (tpi + fpi + eps) for tpi, fpi in zip(tp, fp)]
            recall    = [tpi / (tpi + fni + eps) for tpi, fni in zip(tp, fn)]
            spec      = [tni / (tni + fpi + eps) for tni, fpi in zip(tn, fp)]
            f1        = [2 * (pi * ri) / (pi + ri + eps) for pi, ri in zip(precision, recall)]

            scores = np.hstack(outputs)
            assert scores.shape[0] == valid_y.shape[0], (scores.shape, valid_y.shape)
            auroc = do_auroc(
                valid_y,
                scores,
                fore_savepath + f"_auroc_{epoch}_{part}.png",
                part=part
            )
            
            pr_auroc = do_pr_auc(
                valid_y,
                scores,
                fore_savepath + f"_pr_auroc_{epoch}_{part}.png",
                part=part
            )

        if args.wandb:

            log_dict = { "epoch": epoch, f"{part}/loss": val_loss_p}

            for i, th in enumerate(threshs):
                log_dict = {
                        "threshold": float(th),
                        f"{part}/acc": float(acc[i]),
                        f"{part}/tp": float(tp[i]),
                        f"{part}/tn": float(tn[i]),
                        f"{part}/fp": float(fp[i]),
                        f"{part}/fn": float(fn[i]),
                        f"{part}/sens": float(sens[i]),
                        f"{part}/spec": float(spec[i]),
                        f"{part}/f1": float(f1[i]),
                        f"{part}/precision": float(precision[i]),
                        f"{part}/recall": float(recall[i]),
                    }

                run.log(log_dict)
 

            print(f"Logged {part} metrics to wandb.")
                
 
            
            if args.predict:
                pass
                df = pd.DataFrame(predictions)
                df.drop(columns=["x"], inplace=True)  # drop input data
                table = wandb.Table(dataframe=df)
                run.log({f"{part}-predictions": table})
                print(f"Logged {part} predictions to wandb.")
    return val_loss_p, np.max(f1), threshs[np.argmax(f1)], auroc, tp, tn, fp, fn  # return best F1's threshold index and value



def make_balanced_batches(labels, batch_size, num_batches, indices=None, oversample=True, seed=None):
    # stochastic mini-batch
    """
    Build `num_batches` batches with strict 1:1 class balance (0/1).
    Returns: list of np.array index batches (length == num_batches)
    - labels: np.array of shape [N], values in {0,1}
    - batch_size: even number
    - num_batches: how many batches to yield this epoch
    - indices: optional subset of candidate indices to sample from; if None, use all [0..N)
    - oversample: if True, sample with replacement from minority when needed
    """
    assert batch_size % 2 == 0, "batch_size must be even for 1:1 batches"

    rng = np.random.default_rng(seed)
    if indices is None:
        indices = np.arange(len(labels))
    else:
        indices = np.asarray(indices)

    idx0 = indices[labels[indices] == 0]
    idx1 = indices[labels[indices] == 1]
    if len(idx0) == 0 or len(idx1) == 0:
        raise ValueError("Both classes must be present to form 1:1 batches.")

    half = batch_size // 2
    # Shuffle per epoch
    rng.shuffle(idx0)
    rng.shuffle(idx1)

    batches = []
    p0 = p1 = 0  # cursors into shuffled class lists

    for _ in range(num_batches):
        # If we run out, either wrap (oversample) or reshuffle and continue
        if p0 + half > len(idx0):
            if oversample:
                # top up by random picks with replacement
                need = p0 + half - len(idx0)
                extra = rng.choice(idx0, size=need, replace=True)
                take0 = np.concatenate([idx0[p0:], extra])
                # reset for next time
                p0 = 0
            else:
                # reshuffle and reset cursor (no replacement)
                rng.shuffle(idx0)
                p0 = 0
                take0 = idx0[p0:p0+half]
                p0 += half
        else:
            take0 = idx0[p0:p0+half]
            p0 += half

        if p1 + half > len(idx1):
            if oversample:
                need = p1 + half - len(idx1)
                extra = rng.choice(idx1, size=need, replace=True)
                take1 = np.concatenate([idx1[p1:], extra])
                p1 = 0
            else:
                rng.shuffle(idx1)
                p1 = 0
                take1 = idx1[p1:p1+half]
                p1 += half
        else:
            take1 = idx1[p1:p1+half]
            p1 += half

        batch = np.concatenate([take0, take1])
        rng.shuffle(batch)  # mix within batch
        batches.append(batch)

    return batches


class BalancedBatchSampler(Sampler):
    def __init__(self, labels, batch_size, num_batches, oversample=True, seed=None):
        assert batch_size % 2 == 0, "batch_size must be even for 1:1 batches"
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.oversample = oversample
        self.seed = seed

    def __iter__(self):
        batches = make_balanced_batches(
            labels=self.labels,
            batch_size=self.batch_size,
            num_batches=self.num_batches,
            oversample=self.oversample,
            seed=self.seed
        )
        for batch in batches:
            yield batch.tolist()   # DataLoader expects list of indices

    def __len__(self):
        return self.num_batches

def train(
        train_x,
        train_y,
        savepath,
        model,
        args,
        run,
        samples_per_epoch,
        normalize,
        valid_x,
        valid_y,
        optimizer,
        scheduler,
        device,
    ):
    
    train_dataset = SepsisDataset(train_x, train_y)
    if args.balanced:
        sampler = BalancedBatchSampler(
            labels=train_y, 
            batch_size=args.batch_size, 
            num_batches=len(train_y) // args.batch_size + 1,
            oversample=True
        )

        train_loader = DataLoader(
            train_dataset,
            batch_sampler=sampler,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True
        )
        args.pos_weight = 1
        wandb.config.update({"pos_weight": args.pos_weight}, allow_val_change=True)
        print("Using balanced batches with pos_weight=1.")
        
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True
        )
    
    best_val_loss = np.inf
    best_f1 = -np.inf
    best_auroc = -np.inf
    best_f1_thrsh = -1
    best_auroc_thrsh = -1
    global_step = 0
    best_epoch = 0
    best_auroc_epoch = 0
    best_f1_epoch = 0
    ckpt_auroc, ckpt_f1 = '', ''
    pos_weight = torch.tensor(args.pos_weight, device=device, dtype=torch.float32)
    model.to(device)

    for e in tqdm(range(args.epochs)):

        model.train()
        
        train_loss = 0.0
        N = 0
        # correct = 0
        # tp, tn = 0., 0.
        # fp, fn = 0., 0.
        threshs = np.arange(args.thresh_min, args.thresh_max, args.thresh_step)
        correct = [0 for _ in threshs]
        tp = [0 for _ in threshs]
        tn = [0 for _ in threshs]
        fp = [0 for _ in threshs]
        fn = [0 for _ in threshs]

        for ind, (batch_x, batch_y, lengths) in tqdm(enumerate(train_loader)):
            N += len(batch_x)
            global_step += 1
            if args.normalize:
                batch_x = normalize(batch_x)
            batch_x = batch_x.to(device)
            labels = batch_y.to(device)
            print(f"Batch {ind}: batch_x shape {batch_x.shape}, labels shape {labels.shape}")
            output = model(batch_x, mode="Classification" if args.task == "class" else "Prediction")
            if args.task == "class":
                criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
                loss = criterion(output, labels)  # -log(sigmoid(1.5))
            else:
                loss = F.mse_loss(output, labels)

            train_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            if args.wandb:
                log_dict = {
                    "train/lr": optimizer.param_groups[0]['lr'],
                    "epoch": e,
                    "step": global_step,
                    "train/batch_loss": loss.item(),
                    "train/loss": train_loss / N
                }

                run.log(log_dict)
        # -------------- VALIDATION ---------------
        part = "val"
        print(f"Validating on {part} ...")
        val_loss_p, opt_f1, opt_thrsh, auroc, tp, tn, fp, fn = validate(
            valid_x,
            valid_y,
            # fore_train_op, # NOTE: OVERFIT
            # fore_train_y, # NOTE: OVERFIT
            savepath,
            model,
            args,
            device,
            run,
            part=part,
            epoch=e,
            normalize=normalize
        )
        print(f"Epoch {e}: achieved {val_loss_p} loss, {auroc} auroc, {opt_f1} f1 at {opt_thrsh} threshold on {part}!")
        ckpt_e = savepath + f"_{e}.model"
        torch.save(model.state_dict(), ckpt_e)
        print(f"Saved model at {ckpt_e}")
        if opt_f1 > best_f1:
            try:
                os.remove(ckpt_f1)
            except:
                pass
            best_f1 = opt_f1
            best_f1_thrsh = opt_thrsh
            best_f1_epoch = e
            print(f"New best F1 {best_f1:.4f} at epoch {e} with threshold {best_f1_thrsh} on {part}.")
            ckpt_f1 = savepath + f"_bestf1_{best_f1_thrsh}_" + str(e) +".model"
            torch.save(model.state_dict(), ckpt_f1)
            print(f"Saved model at {ckpt_f1}")
            best_epoch = e
            try:
                wandb.log({part: {"best_f1": best_f1, "best_f1_epoch": e, 
                                  "best_f1_threshold": best_f1_thrsh, "best_f1_model_path": ckpt_f1,
                                  "step": global_step}})
            except Exception as e:
                print("Error logging best F1 to wandb:", e)
        if auroc > best_auroc:
            try:
                os.remove(ckpt_auroc)
            except:
                pass
            best_auroc = auroc
            best_auroc_thrsh = opt_thrsh
            best_auroc_epoch = e
            print(f"New best AUROC {best_auroc:.4f} at epoch {e} on {part}.")
            ckpt_auroc = savepath + f"_bestauroc_{best_auroc_thrsh}_" + str(e) +".model"
            torch.save(model.state_dict(), ckpt_auroc)
            print(f"Saved model at {ckpt_auroc}")
            # best_epoch = e
            try:
                wandb.log({part: {"best_auroc": best_auroc, "best_auroc_epoch": e,
                                    "best_auroc_threshold": best_auroc_thrsh, "best_auroc_model_path": ckpt_auroc, 
                                    "step": global_step}})
            except Exception as e:
                print("Error logging best AUROC to wandb:", e)
    print('Training has ended.')
    return ckpt_auroc, ckpt_f1, best_f1_thrsh, best_auroc_thrsh, best_f1_epoch, best_auroc_epoch
