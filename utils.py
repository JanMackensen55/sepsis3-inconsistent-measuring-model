import pickle
import numpy as np
from itertools import product
import pandas as pd




def load_file(file_name):
    with open(file_name, 'r') as file:
        data = file.readlines()
    return data

def names2indices(list_of_names, add_mask=True):  
    '''
    Create: var_name:ind mappings
    '''
    d = {}
    L = len(list_of_names)
    for i in range(len(list_of_names)):
        d[list_of_names[i]] = i
        if add_mask: d[list_of_names[i] + '_mask'] = d[list_of_names[i]] + L
    return d


def remove_default_values(df, var_column="variable", value_column="value", tol=1e-6):
    """
    Remove rows where a variable has a known clinical default value, matching ints and floats.

    Args:
        df: pandas DataFrame with columns for variable names and values.
        var_column: name of column containing variable names.
        value_column: name of column containing numeric values.
        tol: tolerance for float comparison (default: 1e-6).

    Returns:
        Filtered DataFrame with default-value rows removed.
    """
    DEFAULTS = {
        "heart_rate": 75,
        "leukocytes": 8.0,
        "temperature": 37.0,
        "partial_co2": 40.0,
        "respiratory_rate": 12.0,
        "diastolic_bp": 60.0,
        "fraction_of_inspired_o2": 0.3,
        "mean_bp": 80.0,
        "systolic_bp": 120.0,
        "partial_pressure_art._o2": 100.0,
        "oxygen_saturation": 99.0,
        "thrombocytes": 200.0,
        "lactate": 1.0,
        "bicarbonate": 23.0,
        "c-reactive_protein": 5.0,
        "hemoglobin": 12.0,
        "lymphocytes": 2.0,
        "sodium": 140.0,
        "urine_output": 50.0,
        "stroke_volume": 88.0,
        "svri": 2068.0,
        "blood_urea_nitrogen": 40.0,
        "creatinine": 1.0,
        "bilirubin": 0.8,
        "blood_glucose": 100.0,
        "base_excess": 0.0,
        "chloride": 105.0,
        "calcium": 1.25,
        "potassium": 4.0,
        "alanine_transaminase": 40.0,
        "aspartate_transaminase": 40.0,
        "pancreatic_lipase": 80.0,
        "quick_score": 1.0,
        "mixed_venous_oxygen_saturation": 70.0,
        "heart_time_volume": 5.0 
    }

    df_filtered = df.copy()
    for var, default_val in DEFAULTS.items():
        mask_var = df_filtered[var_column] == var
        mask_val = np.isclose(df_filtered[value_column], default_val, atol=tol)
        df_filtered = df_filtered[~(mask_var & mask_val)]

    return df_filtered


def df2array(df, urine_var="", val_var='value', first_index='hour',
             second_index='variable_id', v2i_map=None, max_len=None,
             placeholder=None):
    N_var = len(v2i_map)
    if max_len is None:
        N_hour = int(df[first_index].max()) + 1 # + 1 because we need an index place for 0
    else:
        N_hour = int(max_len + 1)
    
    #this step is important to obtain an array with a time dimension that is a multiple of 24

    if placeholder is None:
        arr_data = np.zeros(shape=(N_hour, N_var))
    else:
        arr_data = np.ones(shape=(N_hour, N_var)) * placeholder
    arr_data[df[first_index], df[second_index]] = df[val_var] 
    #change all urine measurement indicators to observed
    try:
        arr_data[:, v2i_map[urine_var + '_mask']] = 1
    except:
        #print('No urine mask variable in data!')
        pass
    return arr_data

def lcvf_imput(data_with_mask, v2i_map=None, defaults=None, wrap=True, back=True):
    def lvcf_indices(mask_series, add_first=False, back=True):
        #print(mask_series)
        if add_first: mask_series[0] = 1
        obs_indices = np.where(mask_series)[0]
        #if there is no observed value imput first value for all time steps 
        if len(obs_indices) == 0:  obs_indices = np.array([0])
        #add length to indices to get repetitions for last observation
        obs_indices_app = np.append(obs_indices, mask_series.shape[0])
        repetitions = np.diff(obs_indices_app)
        #backward imputation of first observed value to previous time steps
        if back: repetitions[0] = repetitions[0] + obs_indices[0]
        return np.repeat(obs_indices, repetitions)

    norm_imp_dic = {v2i_map[key]:defaults[key] for key in defaults}
    n_var = len(v2i_map ) // 2
    data_mask = data_with_mask[:,n_var:]
    data_obs = data_with_mask[:,:n_var]
    for i in range(n_var):
        if data_mask[0, i] == 0:
            data_obs[0, i] == norm_imp_dic[i]
    #index array for first axis (time) 
    time_ind = np.apply_along_axis(lvcf_indices, axis=0, arr=data_mask, add_first=False, back=back)
    #index array for second axis (variable)
    var_ind = np.arange(data_obs.shape[1])
    #index observation array to get lvcf imputed array
    imputed_data = data_obs[time_ind, var_ind]
    return {'data_zero': data_obs , 'data_imput': imputed_data, 'mask': data_mask}

"""
def interpolation_imput(data_with_mask, v2i_map=None):
    def compute_mean_imput(data_obs, data_mask, j, n):
        back_value, front_value = None, None
        for i in range(1, data_obs.shape[0]):
            back = j-i
            front = j+i
            if back > -1 and data_mask[back,n] == 1:
                back_value = data_obs[back,n]
            if front < data_obs.shape[0] and data_mask[front,n] == 1:
                front_value = data_obs[front,n]
            if (not(back_value is None) or back < 0) and (not(front_value is None) or front >= data_obs.shape[0]):
                break
        if (back_value is None) and (front_value is None):
            return 0
        elif (back_value is None):
            return front_value
        elif (front_value is None):
            return back_value
        else:
            return np.average([back_value, front_value], weights=[1/abs(j-back), 1/abs(front-j)])
    n_var = len(v2i_map ) // 2
    data_mask = data_with_mask[:,n_var:]
    data_obs = data_with_mask[:,:n_var]
    data_mean_imput = data_obs.copy()
    for n in range(n_var):
        for j, value in enumerate(data_mask[:,n]):
            if value == 0:
                data_mean_imput[j,n] = compute_mean_imput(data_obs, data_mask, j, n)
    return {'data_zero': data_obs , 'data_interpolation': data_mean_imput, 'mask': data_mask}
"""

def interpolation_imput(data_with_mask, v2i_map=None, defaults=None):
    norm_imp_dic = {v2i_map[key]:defaults[key] for key in defaults}
    n_var = data_with_mask.shape[1] // 2
    data_obs = data_with_mask[:, :n_var].astype(float)
    data_mask = data_with_mask[:, n_var:]
    data_interp = data_obs.copy()
    data_for_interp = data_interp.copy()
    data_for_interp[data_mask == 0] = np.nan
    df = pd.DataFrame(data_for_interp)
    df_interpolated = df.interpolate(method='linear', limit_direction='both')
    df_interpolated = df_interpolated.fillna(norm_imp_dic)
    data_interp[:, :] = df_interpolated.to_numpy()
    return {
        'data_zero': data_obs,
        'data_imput': data_interp,
        'mask': data_mask
    }

def default_value_imput(data_with_mask, v2i_map=None, defaults=None):
    n_var = data_with_mask.shape[1] // 2
    data_obs = data_with_mask[:, :n_var].astype(float)
    data_mask = data_with_mask[:, n_var:]
    data_imput = data_obs.copy()
    for key in v2i_map:
        if not("_mask" in key):
            for j in range(data_with_mask.shape[0]):
                if data_mask[j, v2i_map[key]] == 0:
                    data_imput[j, v2i_map[key]] = defaults[key]
    return {
        'data_zero': data_obs,
        'data_imput': data_imput,
        'mask': data_mask
    }
                    
                    
def get_comb_from_dic(dic):
    keys = list(dic.keys())
    values = [dic[k] for k in keys]
    combs = [dict(zip(keys, combo)) for combo in product(*values)]
    return combs


def keep_only_first_ones(lst):
    result = []
    previous = 0  # Merkt sich das vorherige Element
    for x in lst:
        if x == 1:
            if previous == 1:
                result.append(0)  # Folge-1 → zu 0 machen
            else:
                result.append(1)  # Erste 1 einer Reihe bleibt
        else:
            result.append(0)
        previous = x
    return np.array(result)


def convert_zeros_in_range(arr, n):
    result = arr.copy()
    last_one_index = None

    for i in range(len(arr)):
        if arr[i] == 1:
            last_one_index = i
        elif arr[i] == 0 and last_one_index is not None:
            if i - last_one_index <= n:
                result[i] = 1

    return result

def lvcf_fill(matrix):
    def fill_one_dim(arr):
        none_fill = 0
        result = []
        last_valid = None
        for val in arr:
            if val != -1:
                last_valid = val
                result.append(val)
            else:
                result.append(last_valid if last_valid is not None else none_fill)
        result = np.array(result, dtype=float)
        return result
    r_m = np.apply_along_axis(fill_one_dim, axis=0, arr=matrix)
    return r_m


def remove_short_flags(seq, min_length):
    result = seq[:]
    start = None
    for i, val in enumerate(seq + [0]):
        if val == 1 and start is None:
            start = i
        elif val == 0 and start is not None:
            length = i - start
            if length < min_length:
                for j in range(start, i):
                    result[j] = 0
            start = None
    return result

def check_double_dose(flags, max_distance):
    flags = flags.copy()
    final_flags = np.zeros(len(flags))
    for i in range(len(flags)):
        if flags[i] == 1:
            end = min(len(flags), i+max_distance)
            if sum(flags[i:end]) >= 2:
                final_flags[i] = 1
                dose_distance = 0
                for j in range(1, len(flags)-i):
                    dose_distance += 1
                    if flags[i+j] == 1:
                        flags[i+j] = 0
                        dose_distance = 0
                    if dose_distance >= max_distance:
                        break
    return final_flags


def hourly_binning(data, binning):
    data = data.rename(columns={'hour':'time'})
    data['hour'] = np.floor(np.abs(data['time']))
    data = data.sort_values(['ts_ind', 'variable', 'hour', 'time'], ascending=True)
    if binning == "first_value":
        data = data.groupby(['ts_ind', 'variable', 'hour'], as_index=False, sort=False).head(1)
    if binning == "worst_sofa":
        min_sofa_vars = ['l_pao2', 'l_thrombo', "v_mbp", "b_urine"]
        max_sofa_vars = ["v_fio2", "l_bilirubin", "l_creatinine"]
        
        no_sofa_data = data[[False if (name in min_sofa_vars) or (name in max_sofa_vars)  else True for name in data["variable"]]]
        no_sofa_data = no_sofa_data.groupby(['ts_ind', 'variable', 'hour'], as_index=False).head(1)
        
        max_sofa_data = data[[True if name in max_sofa_vars else False for name in data["variable"]]]
        max_sofa_data["value"] = pd.to_numeric(max_sofa_data["value"], errors="coerce")
        max_sofa_data = max_sofa_data.loc[max_sofa_data.groupby(['ts_ind', 'variable', 'hour'])["value"].idxmax()]

        min_sofa_data = data[[True if name in min_sofa_vars else False for name in data["variable"]]]
        min_sofa_data["value"] = pd.to_numeric(min_sofa_data["value"], errors="coerce")
        min_sofa_data = min_sofa_data.loc[min_sofa_data.groupby(['ts_ind', 'variable', 'hour'])["value"].idxmin()]
        data = pd.concat([no_sofa_data, max_sofa_data, min_sofa_data])
    data = data.drop(columns=['time']).reset_index(drop=True)
    data['hour'] = data['hour'].astype(int)
    return data


def backward_moving_averages(arr, n_min=6):
    arr = np.asarray(arr, dtype=float)
    N = len(arr)
    csum = np.zeros(N + 1)
    csum[1:] = np.cumsum(arr)
    result = {}
    for n in range(n_min, N + 1):
        means = (csum[n:] - csum[:-n]) / n
        padded = np.concatenate([np.full(n-1, np.inf), means])
        result[n] = padded
    return result


def fill_between_ones(arr, interval):
    arr = arr.copy()
    ones_idx = np.flatnonzero(arr == 1)
    if len(ones_idx) < 2:
        return arr
    start = ones_idx[:-1]
    end   = ones_idx[1:]
    valid = (end - start) <= interval
    for s, e in zip(start[valid], end[valid]):
        arr[s:e+1] = 1
    return arr

