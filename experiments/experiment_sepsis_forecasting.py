import argparse
from experiment_utils import init_vars
import sys
import copy
from tqdm import tqdm
import json
import gc
import torch

sys.path.append('../')
from evaluation_functions import annotation_criteria_lindner_et_al

sys.path.append('../data_preprocessing/')
from umm_datahandler import umm_data_agent

sys.path.append('../sepsis_def/')
from sepsis_3 import sepsis3

sys.path.append('../machine_learning/')
from preprocessing import make_train_val_test_split, make_cv5_splits
from train import train_main
from create_latex_table import compute_summary_file
from inference import eval_seed
from permutation_test import do_permutation_test




def parse_args():
    # --------- Data location argparser setup ----------
    parser = argparse.ArgumentParser(description='Autoformer & Transformer family for Time Series Forecasting')
    parser.add_argument('--pretrained_model', type=str, default="", help='load a pretrained model from this path?')
    parser.add_argument('--savedir', type=str, default="checkpoints/", help='Save directory. Must end in slash')
    parser.add_argument("--group", type=str, default="debug", help="Name for training run")
    parser.add_argument("--next_day", help="Predict next day?", default=True) # TODO: False just for test; if True, boundary error with current data
    parser.add_argument("--eval_only", action="store_true", help="Don't train, just evaluate?")
    parser.add_argument("--eval_test", action="store_true", help="If --eval_only, evaluate on test set? Else valid set.")
    parser.add_argument("--interpret", action="store_true")
    parser.add_argument("--neptune", default=False, help="Log to Neptune?")
    parser.add_argument("--normalize", default=True, action="store_true", help="Normalize input features?")
    parser.add_argument("--cross_valid", default=False, action="store_true", help="Enable cross-validation?")
    parser.add_argument("--fold", default=1, type=int, help="Cross-validation fold number")
    parser.add_argument("--seed", default=[40, 41, 42, 43, 44, 45, 46, 47, 48, 49], type=list, help="Random seeds for reproducibility")
    parser.add_argument("--correlation", action="store_true", help="Do correlation analysis?")
    parser.add_argument("--feats", nargs="+", help="List of feature Names of interest.")
    parser.add_argument("--predict", default=True, help="Save (x,y,prediction) triples on test data instead of training (i.e. similar to --test_only")
    parser.add_argument("--shap", action="store_true", help="Do Shapley Value Analysis and exit. Only really makes sense in combination with --pretrained_model")
    parser.add_argument("--shap_n_bg", default=32, type=int, help="Number of background samples for shap explainer")
    parser.add_argument("--shap_n_test", default=32, type=int, help="Number of test samples for shap explainer")
    parser.add_argument("--task", default="class", choices=["reg","class"], help="Task Type (reg=regression, class=classification")
    parser.add_argument("--sepsis_type", default="diff", choices=["abs","diff"], help="Sepsis3 Label Type (abs or diff)")
    parser.add_argument("--dataset", default="umm", choices=["mimic", "umm"], help="Which dataset to work with.")
    parser.add_argument("--epochs", default=1, type=int, help="Number of epochs")


    # ------------ HYPERPARAMETERS -----------
    parser.add_argument('--freq', type=str, default='h', help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=24, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=0, help='start token length')
    parser.add_argument('--pred_len', type=int, default=24, help='prediction sequence length')


    # Hyperparameters
    parser.add_argument('--individual', action='store_true', default=False, help='DLinear: a linear layer for each variate(channel) individually')
    # Formers 
    parser.add_argument('--embed_type', type=int, default=3, help='0: default 1: value embedding + temporal embedding + positional embedding 2: value embedding + temporal embedding 3: value embedding + positional embedding 4: value embedding')
    parser.add_argument('--enc_in', type=int, default=53, help='encoder input size') # DLinear with --individual, use this hyperparameter as the number of channels
    parser.add_argument('--dec_in', type=int, default=53, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=53, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    # optimization
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    parser.add_argument('--warmup_steps', type=int, default=3000, help='warmup steps')
    parser.add_argument('--decay_steps', type=int, default=150000, help='decay steps')
    parser.add_argument('--stride', type=int, default=6, help='window step size')
    parser.add_argument('--window_size', type=int, default=48, help='window size')
    parser.add_argument('--growing', action='store_true', help='use growing windows')
    parser.add_argument('--min_hours', type=int, default=24, help='minimum hours for growing windows')
    parser.add_argument('--itr', type=int, default=2, help='experiments times')
    # parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=20, help='early stopping patience')
    parser.add_argument('--interval', type=int, default=6, help='growing window interval')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--thresh_min', type=float, default=0.1, help='minimum threshold for classification')
    parser.add_argument('--thresh_max', type=float, default=1.0, help='maximum threshold for classification')
    parser.add_argument('--thresh_step', type=float, default=0.1, help='step size for threshold')
    parser.add_argument('--pos_weight', type=float, default=1, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--balanced', action='store_true', help='use balanced sampling')
    parser.add_argument('--balanced_val', action='store_true', help='use balanced sampling for validation')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    parser.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')

    args = parser.parse_args()

    return args

def create_dataset(setup_file, setups, missing_values):
    constant_vars, _ = init_vars(setup_file)
    new_dic = {}
    names = []
    for key in setups:
        print(setups[key])
        if not(isinstance(setups[key], dict)):
            continue
        data = umm_data_agent(
            var_file=constant_vars["var_file"],
            data_file=constant_vars["dataset_file"],
            demo_file=constant_vars["demo_file"],
            icd_file=constant_vars["icd_file"],
            mibi_file=constant_vars["blood_file"],
            antibio_file=constant_vars["abx_file"],
            gold_file=constant_vars["gold_file"],
            vent_file=constant_vars["vent_file"],
            rrt_file=constant_vars["rrt_file"],
            ecmo_file=constant_vars["ecmo_file"],
            add_sofa_vars=constant_vars["add_sofa_vars"],
            fio2_var=constant_vars["fio2_var"],
            urine_var=constant_vars["urine_var"],
            default_file=constant_vars["default_file"],
            binning="worst_sofa",
            sofa_typ=setups[key]["sofa_typ"],
            missing_value=missing_values,
            onset_filter=True
        )
        sepsis_func = sepsis3(True, setups[key]["si_window"], setups[key]["od_definition"], setups[key]["sepsis_odFunc"], setups[key]["t_sepsis"], setups[key]["si_typ"], "24")
        setup_name = "&".join(f"{k}__{v}" for k, v in setups[key].items())
        names.append(setup_name)
        confusion_matrix = {"tn":0, "tp":0, "fn":0, "fp":0}
        for pa_id in data.get_patient_keys():
            patient_data = copy.deepcopy(data.get_data_by_id(pa_id))
            t_sepsis_timeseries = sepsis_func.get_sepsis_label_timeserises(patient_data["antibiotics"], patient_data['blood_cultures'],
                                                                           patient_data["fluid_cultures"], patient_data["sofa"])
            t_sepsis = list(t_sepsis_timeseries).index(1) if 1 in list(t_sepsis_timeseries) else -1
            t_gold = list(patient_data["sepsis_gold"]).index(1) if 1 in list(patient_data["sepsis_gold"]) else -1
            annotation, fp_absent_n, fn_absent_n = annotation_criteria_lindner_et_al(t_sepsis, t_gold, [24, 0])
            confusion_matrix[annotation] += 1
            if not(pa_id in new_dic):
                new_dic[pa_id] = patient_data
            new_dic[pa_id].update({setup_name: t_sepsis})
    idx2labels = {0:"gold"}
    idx2labels.update({i+1:name for i, name in enumerate(names)})
    return new_dic, idx2labels

def main(data_setup, sepsis_setup_file, args, test_seeds, missing_values="lcvf"):
    with open(sepsis_setup_file, "r", encoding="utf-8") as f:
        sepsis_setups = json.load(f)
    data_dic , idx2label = create_dataset(data_setup, sepsis_setups, missing_values)
    if args.cross_valid:
        make_cv5_splits(data_dic,dataset_name="umm", seed=17, val_strategy="nested", val_frac=0.2, fold_num=args.fold)
    else:
        make_train_val_test_split(data_dic, dataset_name="umm", seed=17, train_frac=0.7, val_frac=0.1, test_frac=0.2,)
    label2idx = {v: k for k, v in idx2label.items()}
    for seed in tqdm(args.seed):
        args.group = f"window_${args.interval}_${args.learning_rate}_${args.warmup_steps}_${args.decay_steps}_${args.epochs}_${seed}"
        for key in tqdm(idx2label):
            args.name = f"UMM_${key}_lr${args.learning_rate}_interval${args.interval}_fold${args.fold}"
            args.label = idx2label[key]
            train_main(args, label2idx, seed)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        compute_summary_file(args)
        for test_seed in test_seeds:
            eval_seed(args, label2idx, test_seed)
    do_permutation_test(args)
    



if __name__=="__main__":
    args = parse_args()
    main("experiment_setups/umm_sepsis3_setup.json", "experiment_setups/forecasting_setup.json", args, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])


