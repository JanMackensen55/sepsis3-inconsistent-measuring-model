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

def make_big_latex_table(
    results,
    balanced=True,
    interval=6,
    stride=6,
    cv=False,
    output_path="big_table_balanced.tex",
):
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