from experiment_utils import init_vars, sepsis_vars_to_combs, create_dataset
import numpy as np
import pandas as pd
from pymer4.models import Lmer
from tqdm import tqdm
from multiprocessing import Pool, set_start_method
from functools import partial
import os
import sys
import gc
import joblib
from scipy.ndimage import gaussian_filter1d
import argparse

import rpy2.robjects as ro
from rpy2.robjects import default_converter
import rpy2.robjects.numpy2ri as numpy2ri

sys.path.append('../')
from utils import get_comb_from_dic
import evaluation_functions


sys.path.append('../sepsis_def/')
from sepsis_3 import sepsis3

_WORKER_DATA = None

def init_worker1(dataset, data_setup):
    global DATASET, DATA_SETUP
    DATASET = dataset
    DATA_SETUP = data_setup

def init_worker2(data):
    global _WORKER_DATA
    _WORKER_DATA = data

def mirror_results(upper_results):
    mirrored = []
    for r in upper_results:
        mirrored.append(r)
        mirrored.append((r[1], r[0], r[3], r[2], r[4]))
    return mirrored

def main_cosine(setup_file, file_name, n_cpus):
    constant_vars, vars = init_vars(setup_file)
    data_name = constant_vars["data_type"]
    datset_vars = vars["dataset"]
    sepsis_vars = vars["sepsis"]
    sepsis_combs = sepsis_vars_to_combs(sepsis_vars)
    dataset_combs = get_comb_from_dic(datset_vars)
    set_start_method("fork", force=True)
    all_data = []
    for data_setup in dataset_combs:
        dataset = create_dataset(constant_vars, data_setup)
        print("Compute Sepsis Times")
        with Pool(n_cpus, initializer=init_worker1, initargs=(dataset, data_setup)) as p:
            data = list(tqdm(p.imap(compute_sepsis_times, sepsis_combs), total=len(sepsis_combs)))
        all_data.extend(data)
        del dataset
        gc.collect()
    len_data = len(all_data)
    
    print("Pre-computing smoothed timeseries...")
    all_data_s = [compute_gaussian_smothing(item) for item in tqdm(all_data)]
    del all_data
    gc.collect()
    
    global _WORKER_DATA
    _WORKER_DATA = all_data_s
    del all_data_s
    
    n_combinations = len_data * (len_data - 1) // 2
    combinations   = ((i, j) for i in range(len_data) for j in range(i + 1, len_data))

    upper_results = []
    with Pool(n_cpus) as p:
        chunksize = max(1, n_combinations // (n_cpus * 10))
        for result in tqdm(p.imap_unordered(compute_mean_cosine, combinations, chunksize=chunksize), total=n_combinations):
            upper_results.append(result)
    df_dics = []
    _WORKER_DATA = None
    gc.collect()
    sim_results = mirror_results(upper_results)
    for i in tqdm(range(len_data)):
        df, current_gold = create_df_for_lmem(i, sim_results)
        results_dic_def = compute_lmem_definition_level(df, "gaussian", data_name)
        current_gold.update(results_dic_def)
        df_dics.append(current_gold)
    output_file = f"results/inter_def/{file_name}_gaussian_sep.csv"
    pd.DataFrame(data=df_dics).to_csv(output_file)


def compute_gaussian_smothing(comb):
    def gausssian_smothing(ts, sigma=5):
        return gaussian_filter1d(np.array(ts, dtype=float), sigma=sigma)
    smothed_time = [gausssian_smothing(ts) for ts in comb[2]]
    return (comb[0], comb[1], smothed_time)

def create_df_for_lmem(idx, sim_results):
    pd_list = []
    for r in sim_results:
        if r[0] == idx:
            result_dic = r[3].copy()
            result_dic["siWindow"] = str(result_dic["siWindow"])
            result_dic["tp_window"] = str(result_dic["tp_window"])
            result_dic.update({"gaussian": r[4]})
            pd_list.append(result_dic)
            gold_comb = r[2]
    return pd.DataFrame(data=pd_list), gold_comb 


def compute_mean_cosine(task):
    def_1 = _WORKER_DATA[task[0]]
    def_2 = _WORKER_DATA[task[1]]
    sims = [evaluation_functions.gaussian_cosine_similarity_batch(sepsis_timeseries, sepsis_gold_timeseries, pre_smothed=True)
            for sepsis_gold_timeseries, sepsis_timeseries in zip(def_1[2], def_2[2])]
    mean_sim = np.mean(sims)
    return (task[0], task[1], def_1[0], def_2[0], mean_sim)



def main(setup_file, file_name, n_cpus, key_metrics):
    constant_vars, vars = init_vars(setup_file)
    data_name = constant_vars["data_type"]
    datset_vars = vars["dataset"]
    sepsis_vars = vars["sepsis"]
    sepsis_combs = sepsis_vars_to_combs(sepsis_vars)
    dataset_combs = get_comb_from_dic(datset_vars)
    set_start_method("fork", force=True)
    all_data = []
    for data_setup in dataset_combs:
        dataset = create_dataset(constant_vars, data_setup)
        print("Compute Sepsis Times")
        with Pool(n_cpus, initializer=init_worker1, initargs=(dataset, data_setup)) as p:
            data = list(tqdm(p.imap(compute_sepsis_times, sepsis_combs), total=len(sepsis_combs)))
        all_data.extend(data)
        del dataset
        gc.collect()
    len_data = len(all_data)
    n_cpus = min(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), 4)
    with Pool(n_cpus, initializer=init_worker2, initargs=(all_data,)) as p:
        del all_data
        gc.collect()
        for key_metric in key_metrics:
            print(f"Compute Pairwise Lmem: {key_metric}")
            print("Num Combinations:", len_data)
            tasks = [(i, key_metric, data_name) for i in range(len_data)]
            chunksize = max(1, len_data // (n_cpus * 4))
            output_file = f"results/inter_def/{file_name}_{key_metric}.csv"
            with open(output_file, "w") as f_out:
                for result in tqdm(p.imap_unordered(compute_lmem_wrapper, tasks, chunksize=chunksize), total=len_data):
                    pd.DataFrame([result]).to_csv(
                        f_out,
                        header=f_out.tell() == 0,
                        index=False
                    )


def compute_lmem_wrapper(args):
    idx, key_metric, data_name = args
    item = _WORKER_DATA[idx]
    return compute_lmem(i=idx, t1=item, key_metric=key_metric, data_name=data_name)

def compute_sepsis_times(comb):
    current_comb = DATA_SETUP.copy()
    current_comb.update(comb)
    sepsis_func = sepsis3(comb["clinicalSofa"], comb["siWindow"], comb["od_definition"], comb["odFunc"], comb["t_sepsis"], comb["si_typ"], comb["max_sofa"])
    sepsis_ts, sepsis_timeseries_l = get_sepsis_times(DATASET, sepsis_func)
    return (current_comb, sepsis_ts, sepsis_timeseries_l)

def compute_lmem(i, t1, key_metric, data_name):
    one_gold_results = []
    for j, t2 in enumerate(_WORKER_DATA):
        if i != j:
            confusion_matrix = {"tn":1e-10, "tp":1e-10, "fn":1e-10, "fp":1e-10}
            result_dic = t2[0].copy()
            result_dic["siWindow"] = str(result_dic["siWindow"])
            result_dic["tp_window"] = str(result_dic["tp_window"])
            ["f1", "utility_norm", "utility_adapted_norm", "perecent_agreement", "cohen_kappa", "gaussian", "window"]
            for sepsis_gold, sepsis_gold_timeseries, sepsis_def, sepsis_timeseries in zip(t1[1], t1[2], t2[1], t2[2]):
                annotation, _ , _ = evaluation_functions.annotation_criteria_lindner_et_al(sepsis_def, sepsis_gold, t2[0]["tp_window"])
                confusion_matrix[annotation] += 1

            if key_metric == "f1":
                result_dic.update({"f1": evaluation_functions.f1_score(confusion_matrix)})
            if key_metric == "mcc":
                result_dic.update({"mcc": evaluation_functions.phi_coefficient(confusion_matrix)})
            if key_metric == "sensitivity":
                result_dic.update({"sensitivity": evaluation_functions.sensitivity(confusion_matrix)})
            if key_metric == "specificity":
                result_dic.update({"specificity": evaluation_functions.specificity(confusion_matrix)})

            result_dic.update({"id_comb": j})
            one_gold_results.append(result_dic)
    df = pd.DataFrame(data=one_gold_results)
    save_dic = {}
    save_dic.update(t1[0])
    save_dic["siWindow"] = str(save_dic["siWindow"])
    save_dic["tp_window"] = str(save_dic["tp_window"])
    save_dic.update({"id_comb": i})
    results_dic_def = compute_lmem_definition_level(df, key_metric, data_name)
    save_dic.update(results_dic_def)
    save_dic.update({f"id_comb_l":df["id_comb"].tolist()})
    save_dic.update({f"{key_metric}_l":df[key_metric].tolist()})
    return save_dic


def compute_lmem_definition_level(df, metric, data_name):
    df['clinicalSofa'] = df['clinicalSofa'].apply(lambda x: "Yes" if x else "No").copy()
    df["tp_window"] = df["tp_window"].astype(str)
    #df = df[df["tp_window"] == '[12, 12]']
    if data_name == "eicu":
        var_components = ['sofa_typ', "missing_value", 'siWindow', 'odFunc', 't_sepsis']
    else:
        var_components = ['sofa_typ', "missing_value", 'siWindow', 'odFunc', 't_sepsis', "si_typ"]
    results = compute_mixed_effects_model(df, metric, var_components)
    result_dic = {f"def_{index}_{col}": row[col] for index, row in results.iterrows() for col in results.columns}
    return result_dic


def get_sepsis_times(data, sepsis_agent):
    sepsis_times = []
    sepsis_timeseries_l = []
    for patient in data.get_patient_keys():
        patient_data = data.get_data_by_id(patient)
        t_sepsis_timeseries = sepsis_agent.get_sepsis_label_timeserises(patient_data["antibiotics"], patient_data['blood_cultures'],
                                                                        patient_data['fluid_cultures'], patient_data["sofa"])
        t_sepsis = list(t_sepsis_timeseries).index(1) if 1 in list(t_sepsis_timeseries) else -1
        sepsis_timeseries_l.append(t_sepsis_timeseries)
        sepsis_times.append(t_sepsis)
    return sepsis_times, sepsis_timeseries_l


def compute_mixed_effects_model(df, metric, var_components):
    df = df.copy()
    for c in var_components:
        df[c] = df[c].apply(lambda x: str(x) if isinstance(x, list) else x)
        df[c] = df[c].astype('category')
    var_components = [comp for comp in var_components if df[comp].nunique() > 1]
    formula_var_decomposition_model = f"{metric}" + " ~ " + " + ".join([f"(1|{c})" for c in var_components])
    var_decomposition_model = Lmer(formula_var_decomposition_model, data=df)
    var_decomposition_model.fit(summarize=False, silent=False)
    result = var_decomposition_model.ranef_var.drop(columns = ["Name","Std"])
    result["Percent"] = result["Var"] * 100 / sum(result["Var"])
    return result





if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="Experiment 1: Inter-Definition Comparison",
                                     description="This programme executes the LMEMs for all implementation variants.")
    parser.add_argument("--dataset", type=str, default="umm", help="Choose between ‘umm’, ‘mimic’ or ‘eicu’ as the dataset.")
    parser.add_argument("--n_cpu", type=int, default=1 , help="The number of CPUs to be used for multiprocessing.")
    parser.add_argument("--eval_type", type=str, default="crosstab", help="Choose between ‘crosstab’ (f1, mcc, sensitivity, specificity) or ‘cosine’ (smoothed cosine similarity).")
    args = parser.parse_args()
    n_cpus = args.n_cpu

    if args.dataset == "umm":
        setup_file = "experiment_setups/umm_sepsis3_setup_inter.json"
    elif args.dataset == "eicu":
        setup_file = "experiment_setups/eicu_sepsis3_setup_inter.json"
    elif args.dataset == "mimic":
        setup_file = "experiment_setups/mimic_sepsis3_setup_inter.json"
    else:
        raise ValueError
    
    if args.eval_type == "crosstab":
        main(setup_file, args.dataset, args.n_cpu, ["f1", "mcc", "sensitivity", "specificity"])
    elif args.eval_type == "cosine":
        main_cosine(setup_file, args.dataset, args.n_cpus)
    else:
        raise ValueError
