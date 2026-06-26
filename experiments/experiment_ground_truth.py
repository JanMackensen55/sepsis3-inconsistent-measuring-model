import pandas as pd
import numpy as np
from tqdm import tqdm
import json
import sys
import pickle
import os
from multiprocessing import Pool, set_start_method
import warnings
import copy
import argparse
from experiment_utils import init_vars, sepsis_vars_to_combs, create_dataset
warnings.filterwarnings("ignore")


sys.path.append('../')
from utils import get_comb_from_dic
from evaluation_functions import annotation_criteria_lindner_et_al, score_func_physionet, acc, phi_coefficient, f1_score, annotation_criteria_patient_level


sys.path.append('../sepsis_def/')
from sepsis_3 import sepsis3


def init_worker1(dataset, data_setup, ablation):
    global DATASET, DATA_SETUP, ABLATION
    DATASET = dataset
    DATA_SETUP = data_setup
    ABLATION = ablation


def experiment(file_name, setup_file, n_cpus):
    output_path = f"results/{file_name}.csv"
    if os.path.exists(output_path):
        os.remove(output_path)
    set_start_method("fork", force=True)
    constant_vars, vars = init_vars(setup_file)
    datset_vars = vars["dataset"]
    sepsis_vars = vars["sepsis"]
    sepsis_combs = sepsis_vars_to_combs(sepsis_vars)
    dataset_combs = get_comb_from_dic(datset_vars)
    print(len(dataset_combs))
    for data_comb in dataset_combs:
        print(data_comb)
        dataset = create_dataset(constant_vars, data_comb)
        chunksize = max(1, len(sepsis_combs) // (n_cpus * 4))
        with Pool(n_cpus, initializer=init_worker1, initargs=(dataset, data_comb, "both")) as p:
            data = list(tqdm(p.imap_unordered(experiment_routine, sepsis_combs, chunksize=chunksize), total=len(sepsis_combs)))
        file_exists = os.path.exists(output_path)
        pd.DataFrame(data=data).to_csv(
            output_path,
            mode='a',
            header=not file_exists, 
            index=False
        )


def experiment_routine(comb):
    data_comb = DATA_SETUP.copy()
    dataset = DATASET
    ablation = ABLATION
    sepsis_func = sepsis3(comb["clinicalSofa"], comb["siWindow"], comb["od_definition"], comb["odFunc"], comb["t_sepsis"], comb["si_typ"], comb["max_sofa"])
    metric_name="sofa"
    comb_result = data_comb.copy() 
    comb_result.update(comb.copy())
    confusion_matrix = {"tn":0, "tp":0, "fn":0, "fp":0}
    confusion_matrix_patient = {"tn":0, "tp":0, "fn":0, "fp":0}
    t_sepsis_list = []
    t_gold_list = []
    fp_absent, fn_absent = 0, 0
    for patient in dataset.get_patient_keys():
        patient_data = dataset.get_data_by_id(patient)
        if comb["max_sofa"] != "24":
            t_sepsis_timeseries = sepsis_func.get_sepsis_label_timeserises(patient_data["antibiotics"], patient_data['blood_cultures'],
                                                                           patient_data["fluid_cultures"], patient_data[metric_name],
                                                                           day_data=patient_data["days"], ablation=ablation)
        else:
            t_sepsis_timeseries = sepsis_func.get_sepsis_label_timeserises(patient_data["antibiotics"], patient_data['blood_cultures'],
                                                                           patient_data["fluid_cultures"], patient_data[metric_name],
                                                                           ablation=ablation)
        if comb["sepsis_timing"] == "first":
            t_sepsis = list(t_sepsis_timeseries).index(1) if 1 in list(t_sepsis_timeseries) else -1
        elif comb["sepsis_timing"] == "last":
            t_sepsis = len(t_sepsis_timeseries) - 1 - list(t_sepsis_timeseries)[::-1].index(1) if 1 in list(t_sepsis_timeseries) else -1
        t_sepsis_timeseries_only_first = np.zeros(len(t_sepsis_timeseries))
        t_sepsis_timeseries_only_first[t_sepsis] = 1
        t_gold = list(patient_data["sepsis_gold"]).index(1) if 1 in list(patient_data["sepsis_gold"]) else -1
        annotation, fp_absent_n, fn_absent_n = annotation_criteria_lindner_et_al(t_sepsis, t_gold, comb["tp_window"])
        annotation_patient_level = annotation_criteria_patient_level(t_sepsis, t_gold)
        fp_absent += fp_absent_n
        fn_absent += fn_absent_n
        t_sepsis_list.append(t_sepsis)
        t_gold_list.append(t_gold)
        confusion_matrix[annotation] += 1
        confusion_matrix_patient[annotation_patient_level] += 1
    #print(comb_result)
    comb_result.update(confusion_matrix)
    comb_result.update({f"{key}_p": confusion_matrix_patient[key] for key in confusion_matrix_patient})
    comb_result.update({"fp_absent": fp_absent})
    comb_result.update({"fp_early": confusion_matrix["fp"]-fp_absent})
    comb_result.update({"fn_absent": fn_absent})
    comb_result.update({"fn_late": confusion_matrix["fn"]-fn_absent})
    comb_result.update({"f1": f1_score(confusion_matrix)})
    comb_result.update({"f1_patient": f1_score(confusion_matrix_patient)})
    comb_result.update({"phi": phi_coefficient(confusion_matrix)})
    comb_result.update({"t_gold_mean": np.mean(t_gold_list)})
    comb_result.update({"t_sepsis_mean": np.mean(t_sepsis_list)})
    return comb_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Experiment 2: Sepsis-3 Compared to Ground Truth',
                                     description="Here, the various metrics are calculated to compare the implementation variants against the gold standard.")

    parser.add_argument("--dataset", type=str, default="umm", help="Choose between ‘umm’ or ‘eicu’ as the dataset.")
    parser.add_argument("--n_cpu", type=int, default=1 , help="The number of CPUs to be used for multiprocessing.")
    args = parser.parse_args()
    n_cpus = args.n_cpu

    if args.dataset == "umm":
        experiment("corr_gold/umm", "experiment_setups/umm_sepsis3_setup.json", n_cpus)
    elif args.dataset == "eicu":
        experiment("corr_gold/eicu", "experiment_setups/eicu_sepsis3_setup.json", n_cpus)
    else:
        raise ValueError
    

    