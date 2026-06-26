import pandas as pd
import math
from collections import defaultdict
import numpy as np
import sys
import joblib
import json

sys.path.append('../')
import utils

sys.path.append('../sepsis_def/')
from compute_sofa import sofa, sofa2


class eicu_data_agent:
    def __init__(self, var_file, data_file, add_sofa_vars, fio2_var, urine_var, icd_code_file, default_file,
                 sofa_typ="sofa", missing_value="lcvf", label_method="both",
                 window=[48, 24], t_sepsis="min", onset_filter=True):
        data = self.filter_data(data_file)
        self.urine_var = urine_var
        with open(default_file) as f:
            self.default_values = json.load(f)
        self.name = "eicu"
        gcs_names = ['GCS eye', 'GCS motor', 'GCS verbal']
        self.add_sofa_vars = add_sofa_vars
        var_names = [var_name.strip() for var_name in utils.load_file(var_file)]
        var_names.extend(gcs_names)
        self.missing_value = missing_value
        self.sofa_typ = sofa_typ
        self.label_method = label_method
        self.onset_filter = onset_filter
        
        self.icd_lookup = self.create_icd_lookup_dic(pd.read_csv(icd_code_file, delimiter=";"))

        icds = self.init_icds(data)
        texts = self.init_text(data)

        data_antibiotics = data.query('variable == "Antibiotics"').copy()
        data_blood_cultures = data.query('variable == "Blood Culture"').copy()
        data_rrt = data.query('variable == "Dialysis"').copy()
        data_vent = data.query('variable == "Ventilation"').copy()


        demo_dict = self.init_demo_data(data)
                
        data, max_record_time, sofa_data = self.init_data(data, var_names)
        data_dict, var2ind_map = self.compute_clinical_data_array(data, fio2_var, var_names, gcs_names, max_record_time)
        self.var2ind_map = var2ind_map

        rrt_dict = self.compute_dialysis_data(data_rrt, data_dict, max_record_time)
        anti_dict = self.compute_anibotiotics_data(data_antibiotics, data_dict, max_record_time)
        blood_dict, fluid_dict = self.compute_blood_and_fluid_data(data_blood_cultures, data_dict, max_record_time)
        vent_dict = self.compute_vent_data(data_vent, data_dict, max_record_time)

        supplementary_sofa, sofa_var2ind_map = self.compute_supplementary_sofa(sofa_data, add_sofa_vars, data_dict, demo_dict, max_record_time)

        data_dict = self.compute_final_dataset(data_dict, anti_dict, blood_dict, fluid_dict, demo_dict, rrt_dict, vent_dict,
                                               icds, texts, supplementary_sofa, add_sofa_vars, var2ind_map, sofa_var2ind_map)
        for key in data_dict:
            data_dict[key].update({"sepsis_gold": self.compute_gold_labels(data_dict[key], self.icd_lookup,window, t_sepsis)})
        self.data_dict = data_dict
        self.complete_data = self.apply_data_filter(data_dict)


    def get_data_by_id(self, key):
        return self.complete_data[key]
    
    def get_patient_keys(self):
        return self.complete_data.keys()

    def create_icd_lookup_dic(self, icds):
        def extend_icd_code(codes):
            all_codes = []
            for code in codes:
                code = str(code)
                all_codes.append(code)
                if len(code) == 3:
                    all_codes.extend([code + f".{i}{j}" for i in range(10) for j in range(10)])
                if len(code) == 5:
                    all_codes.extend([code + f"{i}" for i in range(10)])
            return all_codes
        final_dic = {}
        for key in icds["categorie"].unique():
            icds_list = icds[icds["categorie"] == key]["ICD-Code"].tolist()
            extended_icd_codes = extend_icd_code(icds_list)
            final_dic[key] = extended_icd_codes
        return final_dic



    def compute_gold_labels(self, data, icd_template, window, t_sepsis):
        icds = data["icd_codes"]
        max_len = len(data["data_imput"])
        timepoints = []
        if self.label_method in ["explicit", "both"]:
            timepoints = [icd[0] for icd in icds if icd[1] in icd_template["sepsis"]]
        if self.label_method in ["implicit", "both"]:
            infection = [icd[0] for icd in icds if (icd[1] in icd_template["infection"]) and (icd[0] >=0)]
            od = [icd[0] for icd in icds if icd[1] in icd_template["od"]]
            for t_si in infection:
                t_min = max([0, t_si-window[0]])
                t_max = min([max_len, t_si+window[1]])
                for t_od in od:
                    if t_min <= t_od <= t_max:
                        if t_sepsis == "min":
                            timepoints.append(min([t_od, t_si]))
                        elif t_sepsis == "t_sofa":
                            timepoints.append(t_od)
                        elif t_sepsis == "t_si":
                            timepoints.append(t_si)
                        elif t_sepsis == "max":
                            timepoints.append(max([t_od, t_si]))
        timepoints = [point for point in timepoints if point >=0 and point<max_len]
        if timepoints:
            sepsis_onset = np.min(timepoints)
            gold_label = np.zeros(int(sepsis_onset)+1)
            gold_label[-1] = 1
        else:
            gold_label = np.zeros(max_len)
        return gold_label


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
    
    def compute_vent_data(self, data_vent, data_dict, max_record_time):
        data_vent = data_vent.join(max_record_time, on='ts_ind', how='inner')
        data_vent = data_vent.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_vent['hours'] = data_vent['hour'].astype(int)
        data_vent = data_vent.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        vent_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for index, row in data_vent.iterrows():
            try:
                vent_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        for key in vent_dict:
            vent_dict[key] = utils.fill_between_ones(vent_dict[key], 12)
        return vent_dict

        
    def filter_data(self, data_file):
        data, train_ind, valid_ind, test_ind = joblib.load(data_file)
        data = data[data['ts_ind'].notna()]
        data['ts_ind'] = data['ts_ind'].astype(int)
        data = data.loc[data.ts_ind.isin(np.concatenate((train_ind, valid_ind, test_ind), axis=-1))]
        data.loc[(data.variable == 'Age') & (pd.to_numeric(data.value, errors='coerce') > 200), 'value'] = 91.4
        return data
    
    def init_text(self, data):
        texts = data.query("TABLE=='TEXT'").copy()
        text_dict = defaultdict(list)
        for row in texts.itertuples():
            text_dict[row.ts_ind].append((row.hour, row.variable, row.textvalue))
        return text_dict
    
    def init_icds(self, data):
        icds  = data.query("TABLE=='Diagnoses'").copy()
        icds_dict = defaultdict(list)
        for row in icds.itertuples():
            icds_dict[row.ts_ind].append((row.hour, str(row.value).split(",")[0]))
        return icds_dict
    
    
    def init_demo_data(self, data):
        data_demo = data.query('variable == "s Age" or variable == "s Gender" or variable == "s Admissionweight"').copy()
        #change means, std for age and gender to render destandardization uneffective for them
        data_demo['mean'] = np.where(data_demo['variable'].isin(["s Admissionweight", "s Age", "s Gender"]), data_demo['mean'], 0)
        data_demo['std'] = np.where(data_demo['variable'].isin(["s Admissionweight", "s Age", "s Gender"]), data_demo['std'], 1)
        data_demo['value'] = data_demo['value'] * data_demo['std'] + data_demo['mean']
        #in case of serverl records pick only the first 
        data_demo = data_demo.sort_values(by = ['ts_ind','variable', 'hour'])
        data_demo = data_demo.groupby(['ts_ind','variable']).head(1)
        data_demo = data_demo.drop(columns=['TABLE', 'mean', 'std', 'hour']).drop_duplicates()
        data_demo = data_demo.pivot(index = 'ts_ind', columns = 'variable', values='value')
        #impute 80kg in case there is no weight record for a time series
        data_demo['Weight'] = np.where(data_demo['s Admissionweight'].isna(), 80, data_demo['s Admissionweight'])
        data_demo = data_demo.rename(columns={'s Age': 'age', 's Gender': 'sex', 's Admissionweight': 'weight'})
        data_demo['weight'] = data_demo['Weight'].astype(int)
        data_demo = data_demo.query('weight > 0')
        data_demo = data_demo.to_dict(orient='index')
        return data_demo

    def init_data(self, data, var_names):
        cols = ['value']
        data[cols] = data[cols].apply(pd.to_numeric, errors='coerce')
        data = data.dropna(subset=cols)
        data['value'] = data['value'] * data['std'] + data['mean']
        sofa_data = data.loc[data.variable.isin(self.add_sofa_vars)].copy()
        data = data.loc[data.variable.isin(var_names)]
        data = data.drop(columns=['TABLE', 'mean', 'std'])
        data = data.drop_duplicates()
        #rm records from the last incomplete day and records with a negative hour value 
        max_record_time = data.groupby('ts_ind').agg({'hour':'max'}) - data.groupby('ts_ind').agg({'hour':'max'}).mod(24)
        max_record_time = max_record_time.rename(columns={'hour': 'max_hour'})
        max_record_time = max_record_time.query('max_hour >= 24.0')
        data = data.join(max_record_time, on = 'ts_ind', how = 'inner')
        #allow slightly negative times, which could be attributed to loose admission time charting
        data = data.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        return data, max_record_time, sofa_data


    def compute_anibotiotics_data(self, data_antibiotics, data_dict, max_record_time):
        data_antibiotics = data_antibiotics.join(max_record_time, on = 'ts_ind', how = 'inner')
        data_antibiotics = data_antibiotics.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_antibiotics['hours'] = data_antibiotics['hour'].astype(int)
        data_antibiotics = data_antibiotics.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std']).drop_duplicates()
        final_anti_dict = {key:{} for key in data_dict}
        for anti_name in data_antibiotics["textvalue"].unique():
            anti_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
            one_anti_data = data_antibiotics[data_antibiotics["textvalue"] == anti_name]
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
        data_blood_culture['hours'] = data_blood_culture['hour'].astype(int)
        data_blood_culture = data_blood_culture.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        data_blood_culture = data_blood_culture[data_blood_culture["textvalue"].str.contains("Blood", case=False)]
        blood_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for _, row in data_blood_culture.iterrows():
            try:
                blood_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        
        data_fluid_culture = data_blood_culture[~data_blood_culture["textvalue"].str.contains("Blood", case=False)]
        fluid_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for _, row in data_fluid_culture.iterrows():
            try:
                fluid_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        
        return blood_dict, fluid_dict
    

    def compute_clinical_data_array(self, data, fio2_name, var_names, gcs_names, max_record_time):
        max_record_time_dic = max_record_time.to_dict()["max_hour"]
        data_fio2 = pd.DataFrame() 
        data_fio2['ts_ind'] = data['ts_ind'].drop_duplicates()
        data_fio2['hour'] = .9999
        data_fio2['variable'] = fio2_name
        data_fio2['value'] = .2
        data = pd.concat([data, data_fio2])
        data = data.rename(columns={'hour':'time'})
        data['hour'] = np.floor(np.abs(data['time']))
        data = data.sort_values(by = ['ts_ind', 'variable', 'hour', 'time'])
        data = data.groupby(['ts_ind', 'variable', 'hour'], as_index=False, sort=False).head(1)
        data = data.drop(columns=['time']).reset_index(drop=True)
        data['hour'] = data['hour'].astype(int)

        #generate variable_name to variable_id map
        var2ind_map = utils.names2indices(var_names)
        
        data_mask = data.copy()
        data_mask['variable'] = data_mask['variable'] + '_mask'
        data_mask['value'] = 1
        data = pd.concat([data, data_mask])
        data['variable_id'] = data.variable.map(var2ind_map)
        data = {ts_id: utils.df2array(ts_df, urine_var=self.urine_var, v2i_map=var2ind_map, max_len=max_record_time_dic[ts_id]) for ts_id, ts_df in data.groupby('ts_ind')}
        if self.missing_value ==  "lcvf":
            data = {ts_ind: utils.lcvf_imput(arr_data, v2i_map=var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        elif self.missing_value ==  "interpolation":
            data = {ts_ind: utils.interpolation_imput(arr_data, v2i_map=var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        elif self.missing_value == "default_value":
            data = {ts_ind: utils.default_value_imput(arr_data, v2i_map=var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        else:
            raise ValueError
        return data, var2ind_map


    def compute_supplementary_sofa(self, sofa_data, add_sofa_vars, data_dict, demo_dict, max_record_time):
        #create supplementary sofa data frame
        sofa_data = sofa_data[sofa_data['ts_ind'].isin(data_dict.keys())]
        sofa_data = sofa_data.join(max_record_time, on = 'ts_ind', how = 'inner')
        max_record_time_dic = max_record_time.to_dict()["max_hour"]
        sofa_data = sofa_data.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        sofa_data['hour'] = np.floor(np.abs(sofa_data['hour'])).astype("int")
        sofa_data = sofa_data.drop(columns=['TABLE', 'mean', 'std']).drop_duplicates()
        #calculate worst value within a day
        sofa_data = sofa_data.groupby(['ts_ind', 'hour', 'variable']).agg({'value': ['min', 'max', 'sum']}, as_index=False, sort=False).reset_index()
        sofa_data['worst_value'] = np.where(sofa_data['variable'].str.startswith('GCS') , sofa_data['value']['min'], sofa_data['value']['max'])
        sofa_data = sofa_data.drop(columns=['value'])
        #impute missing values with 0 (zero imputation)
        sofa_data = sofa_data.pivot(index=['ts_ind', 'hour'], columns = 'variable', values='worst_value').fillna(-1)

        sofa_var2ind_map = utils.names2indices(add_sofa_vars, add_mask=False)
        sofa_data = sofa_data.reset_index()
        sofa_data = pd.melt(sofa_data,  id_vars=['ts_ind', 'hour'], value_vars=add_sofa_vars)
        sofa_data['variable_id'] = sofa_data.variable.map(sofa_var2ind_map)
        supplementary_sofa_data = {ts_id: utils.df2array(ts_df, first_index = 'hour', v2i_map = sofa_var2ind_map, max_len=max_record_time_dic[ts_id], placeholder=-1) for ts_id, ts_df in sofa_data.groupby('ts_ind')}
        supplementary_sofa_data = {ts_id: utils.lvcf_fill(supplementary_sofa_data[ts_id]) for ts_id in supplementary_sofa_data}
        return supplementary_sofa_data, sofa_var2ind_map


    def compute_final_dataset(self, data_dict, anti_dict, blood_dict, fluid_dict, demo_dict, rrt_dict, vent_dict,
                              icds, texts, supplementary_sofa, sofa_var_names, v2i_map, sofa_v2i_map):
        def create_day_change(start, max_hours):
            return [1 if ((i+start) % 24) == 0 else 0 for i in range(max_hours)]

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
            data_dict[ts_id].update({'dialysis': rrt_dict[ts_id]})
            data_dict[ts_id].update({'ventilation': vent_dict[ts_id]})
            #if ts_id in icds:
            data_dict[ts_id].update({"icd_codes": icds[ts_id]})
            if ts_id in texts:
                data_dict[ts_id].update({"texts": texts[ts_id]})
        for ts_id in data_dict.keys():
            n_hours = data_dict[ts_id]["data_zero"].shape[0]

            data_dict[ts_id].update({"days": create_day_change(12, n_hours)})

            if ts_id in supplementary_sofa:
                supp = supplementary_sofa[ts_id]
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
                    complete_data[ts_ind].update({'sofa': sofa(data_dict[ts_ind], v2i_map, sofa_v2i_map, dataset=self.name)})
                elif self.sofa_typ == "sofa2":
                    complete_data[ts_ind].update({'sofa': sofa2(data_dict[ts_ind], v2i_map, sofa_v2i_map, dataset=self.name)})
            except Exception as e:
                del complete_data[ts_ind]
        return complete_data
    
    def apply_data_filter(self, complete_data):
        to_remove = set()
        print("eicu Before Filter", len(complete_data.keys()))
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
    data_agent = eicu_data_agent("../data/eICU/vars_left_after_matching.txt",
                    "../data/eICU/eicu_preprocessed_n.pkl",
                    ["d Dobutamine ratio", "d Dopamine ratio", "d Epinephrine ratio", "d Norepinephrine ratio",
                     "d Milrinone", 'd Vasopressin'],
                    'FiO2',
                    'Urine',
                    "../data/icd_codes.csv",
                    "../data/eICU/defaults.json",
                    sofa_typ="sofa",
                    missing_value="lcvf")
    
    print("eICU:", len(data_agent.get_patient_keys()))
    