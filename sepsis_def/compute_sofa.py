import numpy as np
import sys

sys.path.append('../')
import utils

organ_systems = ['Knochenmark', 'Herz', 'Leber', 'Niere', 'Gastrointestinal', 'Lunge', 'Gehirn', 'Gerinnungssystem']

name_dic = {
    "mbp": {"umm": "v_mbp", "mimic":"MBP", "eicu": "MBP"},
    "dobutamine": {"umm": 'd_dobutamine', "mimic":'Dobutamine', "eicu": "d Dobutamine ratio"},
    "dopamine": {"umm": "d_dopamine", "mimic":'Dopamine', "eicu": "d Dopamine ratio"},
    'adrenaline': {"umm": 'd_adrenaline', "mimic":'Epinephrine', "eicu": "d Epinephrine ratio"},
    "noradrenaline": {"umm": "d_noradrenaline", "mimic":'Norepinephrine', "eicu": "d Norepinephrine ratio"},
    'Vasopressin': {"umm":"", "mimic":"Vasopressin", "eicu": "d Vasopressin"},
    'Milirnone': {'umm':"", "mimic": "Milrinone", "eicu": "d Milrinone"},
    'pao2': {"umm": 'l_pao2', "mimic":'PO2', "eicu": "PaO2"},
    "fio2": {"umm": "v_fio2", "mimic":'FiO2', "eicu": "FiO2"},
    "thrombo": {"umm": "l_thrombo", "mimic":'Platelet Count', "eicu": "Platelets"},
    "bilirubin": {"umm": "l_bilirubin", "mimic":'Bilirubin (Total)', "eicu": "Bilirubin (Total)"},
    'creatinine': {"umm": 'l_creatinine', "mimic":'Creatinine Blood', "eicu": "Creatinine (Blood)"},
    'urine': {"umm": 'b_urine', "mimic":'Urine', "eicu": "Urine"}
}

def sofa(pat_data, v2i_map, sofa_v2i_map, dataset="mimic", organ_ro="no"):
    """
    Computes hourly SOFA scores for a patient
    """
    ts_data = pat_data['data_imput']  # shape: [n_hours, 1, n_vars]
    mask = pat_data['mask']                         # same shape
    supp_sofa = pat_data['supplementary_sofa']     # shape: [n_hours, n_drugs]
    ventilation = pat_data['ventilation'] if 'ventilation' in pat_data else np.zeros(len(pat_data['data_imput']))
    if organ_ro == "no":
        organ_dic = {name: np.zeros(ts_data.shape[0]) for name in organ_systems}
    else:
        organ_dic = pat_data["organ_dysfunction"]
    if "GCS_eye" in v2i_map:
        gcs = ts_data[:, v2i_map['GCS_eye']] + ts_data[:, v2i_map['GCS_motor']] + ts_data[:, v2i_map['GCS_verbal']]
    elif "GCS eye" in v2i_map:
        gcs = ts_data[:, v2i_map['GCS eye']] + ts_data[:, v2i_map['GCS motor']] + ts_data[:, v2i_map['GCS verbal']]
    else:
        gcs = np.zeros(len(pat_data['data_imput']))
    # --- Central nervous system ---
    cns_score = (1 * (gcs < 15) + 1 * (gcs < 13) + 1 * (gcs < 10) + 1 * (gcs < 6)) * (1 * (gcs > 2)) * (1 * (organ_dic["Gehirn"] < 1))

    # --- Cardiovascular ---
    crd_map = ts_data[:, v2i_map[name_dic["mbp"][dataset]]]
    ["d_dopamine", "d_dobutamine", "d_adrenaline", "d_noradrenaline"]
    crd_dobu = supp_sofa[:, sofa_v2i_map[name_dic["dobutamine"][dataset]]]
    crd_dopa = supp_sofa[:, sofa_v2i_map[name_dic["dopamine"][dataset]]]
    crd_epi  = supp_sofa[:, sofa_v2i_map[name_dic['adrenaline'][dataset]]]
    crd_nepi = supp_sofa[:, sofa_v2i_map[name_dic["noradrenaline"][dataset]]]

    scr_map  = ((crd_map < 70) * (crd_map > 0)) * (1 * (organ_dic["Herz"] < 1))
    scr_dobu = (2 * (crd_dobu > 0)) * (1 * (organ_dic["Herz"] < 1))
    scr_dopa = (1 * (crd_dopa > 15) + 1 * (crd_dopa > 5) + 2 * (crd_dopa > 0)) * (1 * (organ_dic["Herz"] < 1))
    scr_epi  = (1 * (crd_epi > 0.1) + 3 * (crd_epi > 0)) * (1 * (organ_dic["Herz"] < 1))
    scr_nepi = (1 * (crd_nepi > 0.1) + 3 * (crd_nepi > 0)) * (1 * (organ_dic["Herz"] < 1))
    crd_score = np.max(np.column_stack([scr_map, scr_dobu, scr_dopa, scr_epi, scr_nepi]), axis=1)

    # --- Respiratory ---
    paO2 = ts_data[:, v2i_map[name_dic["pao2"][dataset]]]
    fiO2 = ts_data[:, v2i_map[name_dic["fio2"][dataset]]]
    with np.errstate(divide='ignore', invalid='ignore'):
        horovitz = paO2 / fiO2
    
    rsp_score = ((1 * ((horovitz < 100) * (ventilation > 0))  + 1 * ((horovitz < 200) * (ventilation > 0)) + 1 * (horovitz < 300) + 1 * (horovitz < 400)) * (1 * (horovitz > 0))) * (1 * (organ_dic["Lunge"] < 1))

    # --- Coagulation ---
    plt = ts_data[:, v2i_map[name_dic["thrombo"][dataset]]]
    cgltn_score = ((1 * (plt < 20) + 1 * (plt < 50) + 1 * (plt < 100) + 1 * (plt < 150)) * ((plt > 0)*1)) * (1 * (organ_dic['Gerinnungssystem'] < 1))

    # --- Liver ---
    bili = ts_data[:, v2i_map[name_dic["bilirubin"][dataset]]]
    lvr_score = (1 * (bili > 12) + 1 * (bili >= 6) + 1 * (bili >= 2) + 1 * (bili >= 1.2)) * (1 * (organ_dic['Leber'] < 1))

    # --- Renal ---
    crea = ts_data[:, v2i_map[name_dic["creatinine"][dataset]]]
    scr_crea = (1 * (crea > 5) + 1* (crea >= 3.5) + 1*(crea >= 2) + 1* (crea >= 1.2)) * (1 * (organ_dic['Niere'] < 1))

    # Urine output: rolling 24-hour sum (assuming 1-hour time steps)
    urin = ts_data[:, v2i_map[name_dic["urine"][dataset]]] * mask[:, v2i_map[name_dic["urine"][dataset]]]
    rnl_urin_24h = np.convolve(urin, np.ones(24), mode='full')[:len(urin)]  # rolling sum over 24h

    scr_urin = (1 * (rnl_urin_24h < 200) + 3 * (rnl_urin_24h < 500)) * (1*(rnl_urin_24h > 0)) * (1 * (organ_dic['Niere'] < 1))
    rnl_score = np.max(np.column_stack([scr_crea, scr_urin]), axis=1)

    # --- Total Score ---
    total = crd_score + rsp_score + cgltn_score + lvr_score + rnl_score + cns_score

    return {
        'cardio': crd_score,
        'respiratory': rsp_score,
        'coagulation': cgltn_score,
        'liver': lvr_score,
        'renal': rnl_score,
        'cns':  cns_score,
        'total': total
    }

def sofa2(pat_data, v2i_map, sofa_v2i_map, dataset="mimic", organ_ro="no"):
    """
    Computes hourly SOFA scores for a patient
    """
    ts_data = pat_data['data_imput']  # shape: [n_hours, 1, n_vars]
    mask = pat_data['mask']                         # same shape
    supp_sofa = pat_data['supplementary_sofa']      # shape: [n_hours, n_drugs]
    weight = pat_data['demographics']['weight']

    rrt = pat_data['dialysis'] if 'dialysis' in pat_data else np.zeros(len(pat_data['data_imput']))
    ventilation = pat_data['ventilation'] if 'ventilation' in pat_data else np.zeros(len(pat_data['data_imput']))
    ecmo = pat_data['ecmo'] if 'ecmo' in pat_data else np.zeros(len(pat_data['data_imput']))
    if organ_ro == "no":
        organ_dic = {name: np.zeros(ts_data.shape[0]) for name in organ_systems}
    else:
        organ_dic = pat_data["organ_dysfunction"]
    if "GCS_eye" in v2i_map:
        gcs = ts_data[:, v2i_map['GCS_eye']] + ts_data[:, v2i_map['GCS_motor']] + ts_data[:, v2i_map['GCS_verbal']]
    elif "GCS eye" in v2i_map:
        gcs = ts_data[:, v2i_map['GCS eye']] + ts_data[:, v2i_map['GCS motor']] + ts_data[:, v2i_map['GCS verbal']]
    else:
        gcs = np.zeros(len(pat_data['data_imput']))

    # --- Central nervous system ---
    cns_score = (1 * (gcs < 15) + 1 * (gcs < 13) + 1 * (gcs < 9) + 1 * (gcs < 6)) * (1 * (gcs > 2)) * (1 * (organ_dic["Gehirn"] < 1))

    # --- Cardiovascular ---
    crd_map = ts_data[:, v2i_map[name_dic["mbp"][dataset]]]
    crd_dobu = supp_sofa[:, sofa_v2i_map[name_dic["dobutamine"][dataset]]]
    crd_dopa = supp_sofa[:, sofa_v2i_map[name_dic["dopamine"][dataset]]]
    crd_epi  = supp_sofa[:, sofa_v2i_map[name_dic['adrenaline'][dataset]]]
    crd_nepi = supp_sofa[:, sofa_v2i_map[name_dic["noradrenaline"][dataset]]]
    try:
        crd_vaso = supp_sofa[:, sofa_v2i_map[name_dic["Vasopressin"][dataset]]]
    except KeyError:
        crd_vaso = np.zeros(len(crd_nepi))
    try:
        crd_mili = supp_sofa[:, sofa_v2i_map[name_dic['Milirnone'][dataset]]]
    except KeyError:
        crd_mili = np.zeros(len(crd_nepi))

    crd_main= crd_epi + crd_nepi
    crd_other = crd_dobu + crd_dopa + crd_vaso + crd_mili

    scr_map  = ((crd_map < 70) * (crd_map > 0) * 1 ) * (1 * (organ_dic["Herz"] < 1))
    scr_main = (2 * (crd_main > 0) + 1 * (crd_main >= 0.2) + 1 * (crd_main > 0.4)) * (1 * (organ_dic["Herz"] < 1))
    scr_other = (2 * (crd_other > 0) + 1  * (crd_other > 0) * (crd_main > 0) + 1 * (crd_other > 0) * (crd_main > 0.2)) * (1 * (organ_dic["Herz"] < 1))
    scr_ecmo = 4 * (ecmo > 1)
    crd_score = np.max(np.column_stack([scr_map, scr_main, scr_other, scr_ecmo]), axis=1)

    # --- Respiratory ---
    paO2 = ts_data[:, v2i_map[name_dic["pao2"][dataset]]]
    fiO2 = ts_data[:, v2i_map[name_dic["fio2"][dataset]]]
    with np.errstate(divide='ignore', invalid='ignore'):
        horovitz = paO2 / fiO2
    
    rsp_score = (1 * ((horovitz <= 75) * (ventilation > 0))  + 1 * ((horovitz <= 150) * (ventilation > 0)) + 1 * (horovitz <= 225) + 1 * (horovitz <= 300)) * (1 * (horovitz > 0)) * (1 * (organ_dic["Lunge"] < 1))
    rsp_score_ecmo = 4 * (ecmo > 0)
    rsp_score = np.max(np.column_stack([rsp_score, rsp_score_ecmo]), axis=1)
    # --- Coagulation ---
    plt = ts_data[:, v2i_map[name_dic["thrombo"][dataset]]]
    cgltn_score = (1 * (plt <= 50) + 1 * (plt <= 80) + 1 * (plt <= 100) + 1 * (plt <= 150)) * ((plt > 0)*1) * (1 * (organ_dic['Gerinnungssystem'] < 1))

    # --- Liver ---
    bili = ts_data[:, v2i_map[name_dic["bilirubin"][dataset]]]
    lvr_score = (1 * (bili > 12) + 1 * (bili >= 6.0) + 1 * (bili >= 3.0) + 1 * (bili >= 1.2)) * (1 * (organ_dic['Leber'] < 1))

    # --- Renal ---
    crea = ts_data[:, v2i_map[name_dic["creatinine"][dataset]]]
    scr_crea = (1* (crea >= 3.5) + 1*(crea >= 2.0) + 1* (crea >= 1.2)) * (1 * (organ_dic['Niere'] < 1))

    # Urine output: rolling 24-hour sum (assuming 1-hour time steps)
    urin = ts_data[:, v2i_map[name_dic["urine"][dataset]]] * mask[:, v2i_map[name_dic["urine"][dataset]]]
    rnl_urin = urin / weight
    scr_urin = np.zeros(len(rnl_urin))
    rnl_averages = utils.backward_moving_averages(rnl_urin, 6)
    for i in range(len(scr_urin)):
        mean_values_i = np.array([rnl_averages[key][i] for key in rnl_averages])
        if organ_dic['Niere'][i] == 0:
            scr_urin[i] = 0
        elif np.any(mean_values_i[24-6:] < 0.3) or np.any(mean_values_i[12-6:] == 0):
            scr_urin[i] = 3
        elif np.any(mean_values_i[12-6:] < 0.5):
            scr_urin[i] = 2
        elif np.any(mean_values_i[0:13] < 0.5):
            scr_urin[i] = 1
    scr_rrt = (4*(rrt > 0 )) * (1 * (organ_dic['Niere'] < 1))
    rnl_score = np.max(np.column_stack([scr_crea, scr_urin, scr_rrt]), axis=1)

    # --- Total Score ---
    total = crd_score + rsp_score + cgltn_score + lvr_score + rnl_score + cns_score

    return {
        'cardio': crd_score,
        'respiratory': rsp_score,
        'coagulation': cgltn_score,
        'liver': lvr_score,
        'renal': rnl_score,
        'cns':  cns_score,
        'total': total
    }



    