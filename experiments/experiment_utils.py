import json
import sys

sys.path.append('../data_preprocessing/')
from umm_datahandler import umm_data_agent
from mimic_datahandler import mimic_data_agent
from eicu_datahandler import eicu_data_agent

sys.path.append('../')
from utils import get_comb_from_dic

def init_vars(setup_vars):
    with open(setup_vars) as f:
        d = json.load(f)
    return d["constant_vars"], d["vars"]


def create_dataset(constant_vars, data_comb, onset_filter=True):
    if constant_vars["data_type"] == "umm":
        return umm_data_agent(
                var_file=constant_vars["var_file"],
                data_file=constant_vars["dataset_file"],
                demo_file=constant_vars["demo_file"],
                icd_file=constant_vars["icd_file"],
                text_file=constant_vars["text_file"],
                mibi_file=constant_vars["blood_file"],
                antibio_file=constant_vars["abx_file"],
                gold_file=constant_vars["gold_file"],
                vent_file=constant_vars["vent_file"],
                rrt_file=constant_vars["rrt_file"],
                ecmo_file=constant_vars["ecmo_file"],
                full_questionnaire=constant_vars["full_questionnaire"],
                add_sofa_vars=constant_vars["add_sofa_vars"],
                fio2_var=constant_vars["fio2_var"],
                urine_var=constant_vars["urine_var"],
                default_file=constant_vars["default_file"],
                binning=data_comb["binning"],
                sofa_typ=data_comb["sofa_typ"],
                missing_value=data_comb["missing_value"],
                organ_rule_out=data_comb["organ_rule_out"],
                onset_filter=onset_filter
            )
    if constant_vars["data_type"] == "mimic":
        return mimic_data_agent(
                var_file=constant_vars["var_file"],
                data_file=constant_vars["dataset_file"],
                fio2_var=constant_vars["fio2_var"],
                urine_var=constant_vars["urine_var"],
                add_sofa_vars=constant_vars["add_sofa_vars"],
                default_file=constant_vars["default_file"],
                start_end_data=constant_vars["start_end_data"],
                binning=data_comb["binning"],
                sofa_typ=data_comb["sofa_typ"],
                missing_value=data_comb["missing_value"],
                onset_filter=onset_filter
            )
    if constant_vars["data_type"] == "eicu":
        return eicu_data_agent(
            var_file=constant_vars["var_file"],
            data_file=constant_vars["dataset_file"],
            add_sofa_vars=constant_vars["add_sofa_vars"],
            fio2_var=constant_vars["fio2_var"],
            urine_var=constant_vars["urine_var"],
            icd_code_file=constant_vars["icd_template"],
            default_file=constant_vars["default_file"],
            sofa_typ=data_comb["sofa_typ"],
            missing_value=data_comb["missing_value"],
            onset_filter=onset_filter
        )


def sepsis_vars_to_combs(vars):
    combs = []
    for key, od_def in vars["od_definition"].items():
        curr_vars = vars.copy()
        curr_vars["od_definition"] = [key]
        inner_key, inner_val = next(iter(od_def.items()))
        curr_vars[inner_key] = inner_val
        combs.extend(get_comb_from_dic(curr_vars))
    return combs