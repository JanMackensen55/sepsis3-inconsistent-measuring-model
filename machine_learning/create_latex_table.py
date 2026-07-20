import re
import os
from pathlib import Path
import json
import numpy as np

def fmt_float(x, ndigits=2, bold=False):
    s = f"{x:.{ndigits}f}"
    return f"\\bf{{{s}}}" if bold else s


def fmt_mean_std(d, ndigits=2, bold=False):
    # s = f"{d['mean']:.{ndigits}f}"
    s = f"{d['mean']:.{ndigits}f} $\\pm$ {d['std']:.{ndigits}f}"
    return f"\\bf{{{s}}}" if bold else s


def get_train_ids(results, balanced=True):
    pattern = r"^(\d+)_balanced$" if balanced else r"^(\d+)$"
    train_ids = []

    for key in results.keys():
        m = re.match(pattern, key)
        if m:
            train_ids.append(int(m.group(1)))

    return sorted(train_ids)


def get_test_ids(train_block):
    test_ids = []

    for key in train_block.keys():
        m = re.match(r"^test_(\d+)_(auroc|f1)$", key)
        if m:
            test_ids.append(int(m.group(1)))

    return sorted(set(test_ids))

def mean_std_dict(dict_list):
    """
    Input: list of dicts, all with identical numeric keys.
    Output: dict where each key = "mean ± std"
    """
    out = {}
    keys = dict_list[0].keys()

    for k in keys:
        arr = np.array([d[k] for d in dict_list], dtype=float)
        if k in ["tp", "tn", "fp", "fn"]:
            # sum
            total = arr.sum()
            out[k] = int(total)
            continue
        mean, std = arr.mean(), arr.std()
        out[k] = {
            "mean": float(mean),
            "std": float(std)
        }
    # compute overall f1
    out['f1'] = float(2 * out['tp'] / (2 * out['tp'] + out['fp'] + out['fn'])) if (2 * out['tp'] + out['fp'] + out['fn']) > 0 else 0.0

    return out

def extract_metrics(d, prefix):
    """prefix = test_{label_index}_balanced / test_{label_index}_unbalanced"""
    return {
        "f1_per_fold": d[prefix]["f1"],
        "auroc": d[prefix]["auroc"],
        "thrsh": d[prefix]["thrsh"],
        "tp": d[prefix]["tp"],
        "tn": d[prefix]["tn"],
        "fp": d[prefix]["fp"],
        "fn": d[prefix]["fn"],
        'f1_epoch': d['f1_epoch'],
        'auroc_epoch': d['auroc_epoch']
    }

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def process_group(file_list):
    if len(file_list) == 0:
        return {}

    results_auroc = {}
    results_f1 = {}

    for path in file_list:
        d = load_json(path)
        d = d[list(d.keys())[0]]  # 取第一个 key 对应的内容
        for k, v in d.items():
            if isinstance(v, dict):
                if k not in results_f1:
                    results_f1[k] = []
                if k not in results_auroc:
                    results_auroc[k] = []
                g = extract_metrics(d, k)
                if "f1" in k:
                    results_f1[k].append(g)
                elif 'auroc' in k:
                    results_auroc[k].append(g)
    
    ret = {}
    for k, v in d.items():
        if isinstance(v, dict):
            ret[k] = mean_std_dict(results_f1[k]) if "f1" in k else mean_std_dict(results_auroc[k])
    
    return ret

def compute_summary_file(args):
    data_groups = {}
    MODE = "growing" if args.growing else "sliding"
    DATA_DIR = "prediction_results/"+args.group
    pattern = re.compile(
        r'^(?P<label>\d+)_'          # label_index
        r'(?P<interval>\d+)_'              # interval (e.g. 6)
        r'(?P<fold>\d+)_'                # fold  (e.g. 0)
        r'(?:(?P<balanced>balanced)_)?'  # optional "balanced_"
        r'(?P<mode>growing|sliding)_'    # mode
        r'(?P<start>\d+)\.json$'          # start hour
    )
    for fname in os.listdir(DATA_DIR):
        match = pattern.match(fname)
        if not match:
            continue
        train_label, interval, fold, balanced_flag, mode, start_hour = match.groups()
        if int(interval) != int(args.interval):
            continue
        fold = int(fold)
        balanced = (balanced_flag == "balanced")

        key = f"{train_label.lower()}_{'balanced' if balanced else 'unbalanced'}"
        if key not in data_groups:
            data_groups[key] = []
        data_groups[key].append(os.path.join(DATA_DIR, fname))
    summary_output = {}

    for key, files in data_groups.items():
        label, bal = key.split("_")
        balanced = bal == "balanced"

        summary_output[key] = process_group(files)
    out_path = f"{DATA_DIR}/summary.json"
    with open(out_path, "w") as f:
        json.dump(summary_output, f, indent=4)
    print("Saved:", out_path)

def make_big_latex_table(
    results,
    balanced=True,
    interval=6,
    stride=6,
    cv=False,
    output_path="big_table_balanced.tex",
):  
    with open(results, 'r') as f:
        results = json.load(f)
    lines = []

    bal_text = "Balanced" if balanced else "Unbalanced"

    lines.append("\\begin{longtable}{l|l|l|c|c|c|c|c|c|c|c}")
    lines.append(
        "\\caption{"
        f"[Interval={interval}; Stride={stride}. {bal_text}.] "
        f"{bal_text} test set performance for all train labels evaluated on all test labels. "
        # "AUROC and macro F1 are reported as the mean $\\pm$ standard deviation across "
        # "cross-validation folds, while micro F1 is computed from aggregated TP, FP, and FN over all folds."
        "}"
        f"\\label{{tab:{bal_text.lower()}_metrics_all_train_stride{stride}}}\\\\"
    )
    lines.append("\\hline")
    lines.append("Test & Train & Ckpt(Epoch) & F1 & AUROC & Thrst & TP & TN & FP & FN \\\\")
    lines.append("\\hline")
    lines.append("\\endfirsthead")

    lines.append("\\hline")
    lines.append("Test & Train & Ckpt(Epoch) & F1 & AUROC & Thrst & TP & TN & FP & FN \\\\")
    lines.append("\\hline")
    lines.append("\\endhead")

    lines.append("\\hline")
    lines.append("\\endfoot")

    lines.append("\\hline")
    lines.append("\\endlastfoot")

    train_ids = get_train_ids(results, balanced=balanced)

    # collect all possible test ids globally
    all_test_ids = set()

    for train_id in train_ids:
        train_key = f"{train_id}_balanced" if balanced else str(train_id)
        train_block = results[train_key]
        all_test_ids.update(get_test_ids(train_block))

    all_test_ids = sorted(all_test_ids)

    # ===== sort by test label first =====
    for test_id in all_test_ids:

        for train_id in train_ids:
            if train_id != 0 and test_id != 0 and test_id != train_id:
                    continue
            train_key = f"{train_id}_balanced" if balanced else str(train_id)
            train_block = results[train_key]

            auroc_key = f"test_{test_id}_auroc"
            f1_key = f"test_{test_id}_f1"

            if auroc_key not in train_block or f1_key not in train_block:
                continue

            rows = {
                "AUROC": train_block[auroc_key],
                "F1": train_block[f1_key],
            }

            best_macro = max(
                rows.values(),
                key=lambda r: r["f1_per_fold"]["mean"]
            )["f1_per_fold"]["mean"]

            best_micro = max(
                rows.values(),
                key=lambda r: r["f1"]
            )["f1"]

            best_auroc = max(
                rows.values(),
                key=lambda r: r["auroc"]["mean"]
            )["auroc"]["mean"]

            for ckpt in ["AUROC", "F1"]:
                r = rows[ckpt]
                epoch = int(r[f'{ckpt.lower()}_epoch']['mean']) if f'{ckpt.lower()}_epoch' in r else "-1"
                if cv:
                    
                    macro = fmt_mean_std(
                        r["f1_per_fold"],
                        bold=(r["f1_per_fold"]["mean"] == best_macro),
                    )
                    
                    auroc = fmt_mean_std(
                        r["auroc"],
                        bold=(r["auroc"]["mean"] == best_auroc),
                    )

                    micro = fmt_float(
                        r["f1"],
                        bold=(r["f1"] == best_micro),
                    )
                    thrsh = fmt_mean_std(
                        r["thrsh"],
                    )
                    lines.append(
                        f"{test_id} & {train_id} & {ckpt}({epoch}) & "
                        f"{macro} & {auroc} & {thrsh} & "
                        f"{r['tp']} & {r['tn']} & {r['fp']} & {r['fn']} \\\\"
                    )
                else:
                    macro = fmt_float(
                        r["f1_per_fold"]["mean"],
                        bold=(r["f1_per_fold"]["mean"] == best_macro),
                    )
                    micro = fmt_float(
                        r["f1"],
                        bold=(r["f1"] == best_micro),
                    )
                    auroc = fmt_float(
                        r["auroc"]["mean"],
                        bold=(r["auroc"]["mean"] == best_auroc),
                    )
                    thrsh = fmt_float(
                        r["thrsh"]["mean"],
                    )

                    lines.append(
                        f"{test_id} & {train_id} & {ckpt}({epoch}) & "
                        f"{micro}  & {auroc} & {thrsh} & "
                        f"{r['tp']} & {r['tn']} & {r['fp']} & {r['fn']} \\\\"
                    )

            lines.append("\\hline")

        lines.append("\\hline")

    lines.append("\\end{longtable}")

    latex = "\n".join(lines)
    Path(output_path).write_text(latex)
    return latex