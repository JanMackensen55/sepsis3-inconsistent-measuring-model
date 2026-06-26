from collections import defaultdict
import pandas as pd
import numpy as np
import sys
import os
import pickle
import json

sys.path.append('../')
import utils

sys.path.append('../sepsis_def/')
from compute_sofa import sofa, sofa2

class mimic_data_agent:
    def __init__(self, var_file, data_file, fio2_var, urine_var, add_sofa_vars, default_file,
                 start_end_data, binning="first_value", sofa_typ="sofa", missing_value="lcvf", onset_filter=True):
        self.name = "mimic"
        self.fio2_var = fio2_var
        self.urine_var = urine_var
        self.binning = binning
        self.add_sofa_vars = add_sofa_vars
        self.sofa_typ = sofa_typ
        self.missing_value = missing_value
        self.onset_filter = onset_filter
        start_dict = {int(row["ts_id"]):  pd.to_datetime(row["INTIME"], errors="coerce")for i, row in pd.read_csv(start_end_data, index_col=0).iterrows()}
        with open(default_file) as f:
            self.default_values = json.load(f)
        data, de_data , train_ind, valid_ind, test_ind = pd.read_pickle(open(data_file, 'rb'))
        del de_data
        self.var_names = [var_name.strip() for var_name in utils.load_file(var_file)]
        self.var_names.extend(['GCS_eye', 'GCS_motor', 'GCS_verbal'])

        data['ts_ind'] = data['ts_ind'].astype(int)
        data = data.loc[data.ts_ind.isin(np.concatenate((train_ind, valid_ind, test_ind), axis=-1))]
        data.loc[(data.variable == 'Age') & (pd.to_numeric(data.value, errors='coerce') > 200), 'value'] = 91.4

        text_dict = self.compute_text_dict(data)
        icd_dict = self.compute_icd_dict(data)

        demo_dict = self.compute_demo_dict(data)

        data_antibiotics = data.query('variable == "Antibiotics"').copy()
        data_blood_cultures = data.query('variable == "Culture"').copy()
        data_ventilation = data.query('variable == "Mechanically ventilated"').copy()
        data_dialysis = data.query('variable == "rrt"').copy()


        data_dict, sofa_data, max_record_time, var2ind_map = self.preprocess_data(data, fio2_var)

        anti_dict = self.compute_anibotiotics_data(data_antibiotics, data_dict, max_record_time)
        blood_dict, fluid_dict = self.compute_blood_and_fluid_data(data_blood_cultures, data_dict, max_record_time)
        ventilation_dict = self.compute_vent_data(data_ventilation, data_dict, max_record_time)
        dialysis_dict = self.compute_dialysis_data(data_dialysis, data_dict, max_record_time)

        suplementary_sofa, sofa_var_names, sofa_v2i_map = self.compute_sup_sofa(data_dict, sofa_data, max_record_time, demo_dict)
        complete_data = self.compute_complete_data(data_dict, demo_dict, text_dict, icd_dict, anti_dict,
                                                        blood_dict, fluid_dict, suplementary_sofa, sofa_var_names, var2ind_map, sofa_v2i_map,
                                                        ventilation_dict, dialysis_dict, start_dict)
        self.complete_data = self.apply_data_filter(complete_data)
        
    
    def get_data(self):
        return self.complete_data

    def get_data_by_id(self, key):
        return self.complete_data[key]
    
    def get_patient_keys(self):
        return self.complete_data.keys()

    def compute_text_dict(self, data):
        texts = data.query("TABLE=='TEXT'").copy()
        text_dict = defaultdict(list)
        texts = texts.dropna(subset=["hour"])
        for row in texts.itertuples():
            text_dict[row.ts_ind].append((int(row.hour), row.variable, row.textvalue))
        return text_dict

    def compute_icd_dict(self, data):
        icds  = data.query("TABLE=='Diagnoses'").copy()
        icd_dict = defaultdict(list)
        for row in icds.itertuples():
            icd_dict[row.ts_ind].append((row.value))
        return icd_dict
    
    
    def compute_demo_dict(self, data):
        data_demo = data.query('variable == "Age" or variable == "Gender" or variable == "Weight"').copy()
        data_demo['mean'] = np.where(data_demo['variable'].isin(["Weight"]), data_demo['mean'], 0)
        data_demo['std'] = np.where(data_demo['variable'].isin(["Weight"]), data_demo['std'], 1)
        data_demo['value'] = data_demo['value'] * data_demo['std'] + data_demo['mean']
        data_demo = data_demo.sort_values(by = ['ts_ind','variable', 'hour'])
        data_demo = data_demo.groupby(['ts_ind','variable']).head(1)
        data_demo = data_demo.drop(columns=['TABLE', 'mean', 'std', 'hour']).drop_duplicates()
        data_demo = data_demo.pivot(index = 'ts_ind', columns = 'variable', values='value')
        data_demo['Weight'] = np.where(data_demo['Weight'].isna(), 80, data_demo['Weight'])
        data_demo = data_demo.rename(columns={'Age': 'age', 'Gender': 'sex', 'Weight': 'weight'})
        data_demo['weight'] = data_demo['weight'].astype(int)
        data_demo = data_demo.query('weight > 0')
        data_demo = data_demo.to_dict(orient='index')
        return data_demo
    
    def preprocess_data(self, data, fio2_var):
        data['value'] = data['value'] * data['std'] + data['mean']
        sofa_data = data.loc[data.variable.isin(self.add_sofa_vars)].copy()
        data = data.loc[data.variable.isin(self.var_names)]
        data = data.drop(columns=['TABLE', 'mean', 'std'])
        data = data.drop_duplicates()
        max_record_time = data.groupby('ts_ind').agg({'hour':'max'}) - data.groupby('ts_ind').agg({'hour':'max'}).mod(24)
        max_record_time = max_record_time.rename(columns={'hour': 'max_hour'})
        max_record_time = max_record_time.query('max_hour >= 24.0')
        data = data.join(max_record_time, on = 'ts_ind', how = 'inner')
        data = data.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_fio2 = pd.DataFrame() 
        data_fio2['ts_ind'] = data['ts_ind'].drop_duplicates()
        data_fio2['hour'] = .9999
        data_fio2['variable'] = fio2_var
        data_fio2['value'] = .2
        data = pd.concat([data, data_fio2])
        data = utils.hourly_binning(data, self.binning)
        var2ind_map = utils.names2indices(self.var_names)
        data_mask = data.copy()
        data_mask['variable'] = data_mask['variable'] + '_mask'
        data_mask['value'] = 1
        data = pd.concat([data, data_mask])
        data['variable_id'] = data.variable.map(var2ind_map)
        data = {ts_id: utils.df2array(ts_df, v2i_map=var2ind_map) for ts_id, ts_df in data.groupby('ts_ind')}
        if self.missing_value ==  "lcvf":
            data = {ts_ind: utils.lcvf_imput(arr_data, v2i_map=var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        elif self.missing_value ==  "interpolation":
            data = {ts_ind: utils.interpolation_imput(arr_data, v2i_map=var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        elif self.missing_value == "default_value":
            data = {ts_ind: utils.default_value_imput(arr_data, v2i_map=var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        else:
            raise ValueError
        return data, sofa_data, max_record_time, var2ind_map

    def compute_anibotiotics_data(self, data_antibiotics, data_dict, max_record_time):
        data_antibiotics = data_antibiotics.join(max_record_time, on = 'ts_ind', how = 'inner')
        data_antibiotics = data_antibiotics.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_antibiotics['hours'] = data_antibiotics['hour'].astype(int)
        data_antibiotics['value'] = pd.to_numeric(data_antibiotics['value'], errors='coerce')
        data_antibiotics['std']   = pd.to_numeric(data_antibiotics['std'],   errors='coerce')
        data_antibiotics['mean']  = pd.to_numeric(data_antibiotics['mean'],  errors='coerce')
        data_antibiotics['value'] = round(data_antibiotics['value'] * data_antibiotics['std'] + data_antibiotics['mean'])
        data_antibiotics = data_antibiotics.drop(columns=['hour', 'variable', 'TABLE', 'mean', 'std']).drop_duplicates()
        final_anti_dict = {key:{} for key in data_dict}
        for anti_name in data_antibiotics["value"].unique():
            anti_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
            one_anti_data = data_antibiotics[data_antibiotics["value"] == anti_name]
            for _, row in one_anti_data.iterrows():
                try:
                    anti_dict[row['ts_ind']][row['hours']] = 1
                except Exception as e:
                    pass
            for key in final_anti_dict:
                final_anti_dict[key][anti_name] = anti_dict[key]
        return final_anti_dict
    
    def compute_blood_and_fluid_data(self, data_blood_culture, data_dict, max_record_time):
        data_blood_culture = data_blood_culture.join(max_record_time, on='ts_ind', how='inner')
        data_blood_culture = data_blood_culture.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_blood_culture['value'] = pd.to_numeric(data_blood_culture['value'], errors='coerce')
        data_blood_culture['std']   = pd.to_numeric(data_blood_culture['std'],   errors='coerce')
        data_blood_culture['mean']  = pd.to_numeric(data_blood_culture['mean'],  errors='coerce')
        data_blood_culture['value'] = round(data_blood_culture['value'] * data_blood_culture['std'] + data_blood_culture['mean'])
        data_blood = data_blood_culture[data_blood_culture["value"] == 1]
        data_blood['hours'] = data_blood['hour'].astype(int)
        data_blood = data_blood.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        blood_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        # mark presence
        for index, row in data_blood.iterrows():
            try:
                blood_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        
        data_fluid_culture = data_blood_culture[data_blood_culture["value"] != 1]
        data_fluid_culture['hours'] = data_fluid_culture['hour'].astype(int)
        data_fluid_culture = data_fluid_culture.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        fluid_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        # mark presence
        for index, row in data_fluid_culture.iterrows():
            try:
                fluid_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        
        return blood_dict, fluid_dict
    
    def compute_vent_data(self, data_ventilation, data_dict, max_record_time):
        data_ventilation = data_ventilation.join(max_record_time, on='ts_ind', how='inner')
        data_ventilation = data_ventilation.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_ventilation['hours'] = data_ventilation['hour'].astype(int)
        data_ventilation = data_ventilation.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        vent_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for index, row in data_ventilation.iterrows():
            try:
                vent_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        return vent_dict
    
    def compute_dialysis_data(self, data_dialysis, data_dict, max_record_time):
        data_dialysis = data_dialysis.join(max_record_time, on='ts_ind', how='inner')
        data_dialysis = data_dialysis.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_dialysis['hours'] = data_dialysis['hour'].astype(int)
        data_dialysis = data_dialysis.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        dialysis_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for index, row in data_dialysis.iterrows():
            try:
                dialysis_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        for key in dialysis_dict:
            dialysis_dict[key] = utils.fill_between_ones(dialysis_dict[key], 48)
        return dialysis_dict
    
    def compute_sup_sofa(self, data, sofa_data, max_record_time, demo_dict):
        def normalize_row(row):
            drug_conversion = {
                'Dobutamine': 1000 / 60,
                'Dopamine': 1000 / 60,
                'Epinephrine': 1000 / 60,
                'Norepinephrine': 1000 / 60,
                "Vasopressin": 1000 / 60, 
                "Milrinone": 1000 / 60
            }
            ts_id = row['ts_ind']
            if ts_id in demo_dict:
                weight = demo_dict[ts_id]["weight"]
            else:
                weight = 80
            factor = drug_conversion.get(row['variable'], 1.0)
            return row['value'] * factor / weight
        
        sofa_data = sofa_data[sofa_data['ts_ind'].isin(data.keys())]
        sofa_data = sofa_data.join(max_record_time, on = 'ts_ind', how = 'inner')
        sofa_data = sofa_data.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        sofa_data['hour'] = np.floor(np.abs(sofa_data['hour'])).astype("int")
        sofa_data = sofa_data.drop(columns=['TABLE', 'mean', 'std']).drop_duplicates()
        sofa_data = sofa_data.groupby(['ts_ind', 'hour', 'variable']).agg({'value': ['min', 'max', 'sum']}, as_index=False, sort=False).reset_index()
        sofa_data['worst_value'] = np.where(sofa_data['variable'].str.startswith('GCS_') , sofa_data['value']['min'], sofa_data['value']['max'])
        sofa_data = sofa_data.drop(columns=['value'])
        sofa_data = sofa_data.pivot(index=['ts_ind', 'hour'], columns = 'variable', values='worst_value').fillna(0)
        sofa_var_names = self.add_sofa_vars
        sofa_var2ind_map = utils.names2indices(sofa_var_names, add_mask=False)
        sofa_data = sofa_data.reset_index()
        sofa_data = pd.melt(sofa_data,  id_vars=['ts_ind', 'hour'], value_vars=sofa_var_names)
        sofa_data['value'] = sofa_data.apply(normalize_row, axis=1)
        sofa_data['variable_id'] = sofa_data.variable.map(sofa_var2ind_map)
        supplementary_sofa_data = {ts_id: utils.df2array(ts_df, first_index = 'hour', v2i_map = sofa_var2ind_map) for ts_id, ts_df in sofa_data.groupby('ts_ind')}
        return supplementary_sofa_data, sofa_var_names, sofa_var2ind_map
    

    def compute_complete_data(self, data_dict, demo_dict, text_dict, icd_dict,
                              anti_dict, blood_dict, fluid_dict, suplementary_sofa,
                              sofa_var_names, v2i_map, sofa_v2i_map,
                              ventilation_dict, dialysis_dict, start_dict):
        
        def create_day_change(start, max_hours):
            if np.isnan(max_hours):
                return []
            current = start.hour
            return [1 if ((i+current) % 24) == 0 else 0 for i in range(max_hours)]

        new_data = dict()
        for ts_ind in data_dict.keys():
            try:
                data_dict[ts_ind].update({'demographics': demo_dict[ts_ind]})
            except:
                continue
            new_data[ts_ind]=data_dict[ts_ind]
        data_dict = new_data
        for ts_id in data_dict.keys():
            data_dict[ts_id].update({'demographics': demo_dict[ts_id]})
            data_dict[ts_id].update({'blood_cultures': blood_dict[ts_id]})
            data_dict[ts_id].update({'fluid_cultures': fluid_dict[ts_id]})
            data_dict[ts_id].update({'antibiotics': anti_dict[ts_id]})
            data_dict[ts_id].update({'ventilation': ventilation_dict[ts_id]})
            data_dict[ts_id].update({'dialysis': dialysis_dict[ts_id]})
            data_dict[ts_id].update({"icd_codes": icd_dict[ts_id]})
            data_dict[ts_id].update({"texts": text_dict[ts_id]})
        for ts_id in data_dict.keys():
            #print(ts_id)
            n_hours = data_dict[ts_id]["data_zero"].shape[0]  # total length of time series

            data_dict[ts_id].update({"days": create_day_change(start_dict[ts_id], n_hours)})

            if ts_id in suplementary_sofa:
                supp = suplementary_sofa[ts_id]  # shape: (some_hours, 4)
                full_supp = np.zeros((n_hours, supp.shape[1]))
                supp_hours = supp.shape[0]
                hours_to_copy = min(n_hours, supp_hours)
                full_supp[:hours_to_copy, :] = supp[:hours_to_copy, :]
                data_dict[ts_id]["supplementary_sofa"] = full_supp
            else:
                data_dict[ts_id]["supplementary_sofa"] = np.zeros((n_hours, len(sofa_var_names)))
        complete_ts = data_dict
        complete_data = {}
        for ts_ind in complete_ts:
            if data_dict[ts_ind]["data_imput"].shape[0] < 2: continue
            complete_data[ts_ind] = data_dict[ts_ind]
            try:
                if self.sofa_typ == "sofa":
                    complete_data[ts_ind].update({'sofa': sofa(data_dict[ts_ind], v2i_map, sofa_v2i_map, dataset="mimic")})
                elif self.sofa_typ == "sofa2":
                    complete_data[ts_ind].update({'sofa': sofa2(data_dict[ts_ind], v2i_map, sofa_v2i_map, dataset="mimic")})
            except Exception as e:
                del complete_data[ts_ind]
        return complete_data
    

    def apply_data_filter(self, complete_data):
        to_remove = set()
        print("Mimic Before Filter", len(complete_data.keys()))
        for key in complete_data.keys():
            if complete_data[key]["data_imput"].shape[0] < 48:
                to_remove.add(key)
            if complete_data[key]["demographics"]["age"] < 18:
                to_remove.add(key)
            if self.onset_filter:
                if any(complete_data[key]["sepsis_gold"][:48]):
                    to_remove.add(key)
        complete_data = {x:y for x,y in complete_data.items() if x not in to_remove}
        return complete_data

if __name__ == "__main__":
    data = mimic_data_agent(var_file="../data/mimic_data/vars_left_after_matching.txt",
                     data_file="../data/mimic_data/mimic_iii_preprocessed_extended_notes_icds.pkl",
                     fio2_var='FiO2',
                     urine_var='Urine',
                     add_sofa_vars=["Dobutamine", "Dopamine", "Epinephrine", "Norepinephrine", "Vasopressin", "Milrinone"],
                     default_file="../data/mimic_data/defaults.json",
                     start_end_data="../data/mimic_data/mimic_iii_icu_extended.csv",
                     binning="first_value",
                     sofa_typ="sofa",
                     missing_value="default_value")
    print("MIMIC:", len(data.get_patient_keys()))
    

        
        
        