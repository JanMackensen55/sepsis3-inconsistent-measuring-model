import pandas as pd
import math
from collections import defaultdict
import numpy as np
import sys
import json

sys.path.append('../')
import utils

sys.path.append('../sepsis_def/')
from compute_sofa import sofa, sofa2

class umm_data_agent:
    def __init__(self, var_file, data_file, demo_file, icd_file,
                 text_file, mibi_file, antibio_file, gold_file, vent_file, rrt_file, ecmo_file,
                 full_questionnaire, add_sofa_vars, fio2_var, urine_var, default_file,
                 binning="first_value", sofa_typ="sofa2", missing_value="lcvf", organ_rule_out="no", onset_filter=True):
        with open(default_file) as f:
            self.default_values = json.load(f)
        self.fio2_var = fio2_var
        self.name = "umm"
        self.urine_var = urine_var
        self.binning = binning
        self.missing_value = missing_value # lcvf, interpolation, default_value
        self.organ_rule_out = organ_rule_out
        self.var_names = [var_name.strip() for var_name in utils.load_file(var_file)]
        self.var2ind_map = utils.names2indices(self.var_names)
        self.add_sofa_vars = add_sofa_vars
        self.sofa_type = sofa_typ
        self.onset_filter = onset_filter
        data = pd.read_csv(open(data_file, 'r'), delimiter=",")
        data["variablename"] = data["variablename"].replace({
            "v_dbp_inv": "v_dbp",
            "v_dbp_noninv": "v_dbp",
            "v_sbp_inv": "v_sbp",
            "v_sbp_noninv": "v_sbp",
            "v_mbp_inv": "v_mbp",
            "v_mbp_noninv": "v_mbp",
        })
        
        data = self.outlier_correction_data(data)

        demo = pd.read_csv(open(demo_file, 'r'), delimiter=",")
        data, demo = self.init_demo_data(data, demo)

        icds = pd.read_csv(open(icd_file, 'r'), delimiter=",")
        data = self.init_icd_data(data, demo, icds)

        data, mins, ranges, day_dict = self.time_to_hours(data)

        texts = pd.read_csv(open(text_file, 'r'), delimiter="|")
        data = self.init_text_data(data, demo, texts, mins)

        mibi = pd.read_csv(open(mibi_file, 'r'), delimiter="|")
        data = self.init_mibi_data(data, demo, mibi, mins, ranges)

        anti = pd.read_csv(open(antibio_file, 'r'), delimiter="|")
        data = self.init_anti_data(data, demo, anti, mins, ranges)

        vent = pd.read_csv(open(vent_file, 'r'), delimiter=",")
        data = self.init_vent_data(data, demo, vent, mins, ranges)

        ecmo = pd.read_csv(open(ecmo_file, 'r'), delimiter=",")
        data = self.init_ecmo_data(data, demo, ecmo, mins, ranges)

        rrt = pd.read_csv(open(rrt_file, 'r'), delimiter=",")
        data = self.init_rrt_data(data, demo, rrt, mins, ranges)

        data=data.rename(columns={"variablename":"variable", "encounterid":"ts_ind"})
        data=data.drop(columns='encounternumber')
        data=data.sort_values(by=['ts_ind', 'hour'])
        data["mean"]=0.0
        data["std"]=1.0

        gold = pd.read_csv(open(gold_file, 'r'), delimiter=",")
        gold, good_indices, data = self.init_gold_data(gold, demo, data, mins, ranges)

        questionnaire = pd.read_csv(open(full_questionnaire, 'r'), delimiter=";")
        questionnaire_dict = self.init_questionnaire_data(questionnaire, demo, mins, ranges)

        icd_dict = self.compute_icd_dict(data)
        text_dict = self.compute_text_dict(data)
        demo_dict = self.compute_demo_dict(data)

        data_antibiotics = data.query('variable == "Antibiotics"').copy()
        data_blood_culture = data.query('variable == "Blood Culture"').copy()

        data_rrt = data.query('variable == "RRT"').copy()
        data_vent = data.query('variable == "VENT"').copy()
        data_ecmo = data.query('variable == "ECMO"').copy()

        mask = data['value'].map(type).isin({int, float})
        res  = pd.to_numeric(data.loc[mask, 'value']) * data.loc[mask, 'std'] + data.loc[mask, 'mean']
        data.loc[mask, 'value'] = res

        sofa_data = data.loc[data.variable.isin(add_sofa_vars)].copy()
        data = data.loc[data.variable.isin(self.var_names)]

        data_dict, max_record_time = self.compute_clinical_data_arrays(data)
        antibiotics_dict = self.compute_anibotiotics_data(data_antibiotics, data_dict, max_record_time)
        blood_dict, fluid_dict = self.compute_blood_and_fluid_data(data_blood_culture, data_dict, max_record_time)
        rrt_dict = self.compute_rrt_data(data_rrt, data_dict, max_record_time)
        vent_dict = self.compute_vent_data(data_vent, data_dict, max_record_time)
        ecmo_dict = self.compute_ecmo_data(data_ecmo, data_dict, max_record_time)

        suplementary_sofa, sofa_var_names, sofa_v2i_map = self.compute_sup_sofa(data_dict, sofa_data, max_record_time, demo_dict)
        
        dysfunction_dict = self.get_organs_dysfunctions(questionnaire_dict, data_dict)

        complete_data = self.compute_complete_data(data_dict, antibiotics_dict, blood_dict, fluid_dict, rrt_dict, vent_dict, ecmo_dict, suplementary_sofa, demo_dict,
                                                        icd_dict, text_dict, questionnaire_dict, good_indices, sofa_var_names,
                                                        gold, self.var2ind_map, sofa_v2i_map, dysfunction_dict, day_dict)
        self.complete_data = self.apply_data_filter(complete_data)
        
    def get_data(self):
        return self.complete_data

    def get_data_by_id(self, key):
        return self.complete_data[key]
    
    def get_patient_keys(self):
        return self.complete_data.keys()
    

    
    def outlier_correction_data(self, data):
        mask = (data["variablename"] == self.fio2_var) & (data["value"] > 1)
        data.loc[mask, "value"] = data.loc[mask, "value"] / 100.0
        return data

    def init_demo_data(self, data, demo):
        demo = demo.rename(columns={'encounterId': 'encounterid', 'encounterNumber': 'encounternumber'})
        gender_rows = (
            demo[['encounterid', 'gender']]
            .rename(columns={'gender': 'value'})
            .assign(charttime=pd.NaT, variablename='Gender')
        )
        gender_rows = gender_rows[gender_rows['value'].notnull()]
        minutes_per_year = 60 * 24 * 365.25
        age_rows = (
            demo[['encounterid', 'age']]
            .assign(value = demo['age'] / minutes_per_year)  
            .drop(columns='age')
            .assign(charttime=pd.NaT, variablename='Age')
        )
        weight_rows = (
            demo[['encounterid']]
            .assign(value = 80)
            .assign(charttime=pd.NaT, variablename='Weight')
        )
        age_rows = age_rows[age_rows['value'].notnull()]
        for df in (gender_rows, age_rows, weight_rows):
            df['value'] = df['value'].astype(object)   
        gender_rows = gender_rows[data.columns]
        age_rows = age_rows[data.columns]
        weight_rows = weight_rows[data.columns]
        data = pd.concat([data, gender_rows, age_rows, weight_rows], ignore_index=True)
        data["TABLE"] = "Data"
        data["textvalue"] = ""
        data = pd.merge(data, demo, on='encounterid', how='left')
        data=(data[["encounterid", "encounternumber", "charttime", "variablename", "value", "TABLE",  "textvalue"]])
        return data, demo
    
    def init_icd_data(self, data, demo, icds):
        icds = icds[["encounternumber", "ICD_ver", "ICD_pri"]]
        icds = pd.merge(icds, demo, on='encounternumber', how='left')
        icds["TABLE"] = "Diagnoses"
        icds["textvalue"] = ""
        icd_rows = (
            icds[["encounterid", 'encounternumber', 'ICD_ver', "ICD_pri", "TABLE", "textvalue"]]
            .rename(columns={'ICD_ver': 'variablename', "ICD_pri":"value"})
            .assign(charttime=pd.NaT)
        )
        icd_rows    = icd_rows[data.columns]
        data = pd.concat([data, icd_rows], ignore_index=True)
        return data

    def time_to_hours(self, data):
        def create_day_change(start, max_hours):
            if np.isnan(max_hours):
                return []
            current = start.hour
            return [1 if ((i+current) % 24) == 0 else 0 for i in range(int(np.floor(np.abs(max_hours))) + 1)]
        
        data["charttime"] = pd.to_datetime(data["charttime"], errors="coerce")
        mins = data.groupby('encounterid')['charttime'].min()
        ranges = data.groupby('encounterid')['charttime'].agg(['min','max']).reset_index()
        data["hour"] = (data['charttime'] - data['encounterid'].map(mins) )/ pd.Timedelta(hours=1)
        max_hours = data.groupby('encounterid')['hour'].max()
        days_change_dic = {pa_id:create_day_change(mins[pa_id], max_hours[pa_id]) for pa_id in data["encounterid"].unique()}
        return data, mins, ranges, days_change_dic
    
    def init_text_data(self, data, demo, texts, mins):
        texts= (texts[["encounterId", "chartTime", "verboseForm", "kategorie"]])
        texts["TABLE"] = "TEXT"
        texts["value"]=-100
        texts.rename(columns={"encounterId": "encounterid", "chartTime":"charttime", "kategorie":"variablename", "verboseForm":"textvalue"}, inplace=True)
        texts = pd.merge(texts, demo, on='encounterid', how='left')
        texts=(texts[["encounterid", "encounternumber", "charttime", "variablename", "value", "TABLE",  "textvalue"]])
        texts["charttime"] = pd.to_datetime(texts["charttime"], errors="coerce")
        texts["hour"] = (texts['charttime'] - texts['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        data=(data[["encounterid", "encounternumber", "hour", "variablename", "value", "TABLE",  "textvalue"]])
        texts = (texts[["encounterid", "encounternumber", "hour", "variablename", "value", "TABLE",  "textvalue"]])
        data = pd.concat([data, texts], ignore_index=True)
        return data
    
    def init_mibi_data(self, data, demo, mibi, mins, ranges):
        mibi = pd.merge(mibi, demo, on='encounternumber', how='left')
        mibi["order_timestamp"] = pd.to_datetime(mibi["order_timestamp"], errors="coerce")
        mibi_filtered = (
            mibi.merge(ranges, on='encounterid', how='left')
                .query('order_timestamp >= min and order_timestamp <= max')
        )
        mibi = mibi_filtered
        mibi["hour"] = (mibi['order_timestamp'] - mibi['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        mibi["TABLE"]="MIBI"
        mibi["textvalue"]=""
        mibi_rows = (
            mibi[["encounterid", 'encounternumber', "hour", "TABLE", "textvalue"]]
            .assign(value=np.where(mibi["material_note"].str.contains("Blutkultur", na=False), 1, 0),
                    variablename="Blood Culture")
        )
        mibi_rows = mibi_rows[data.columns]
        data = pd.concat([data, mibi_rows], ignore_index=True)
        return data
    
    def init_anti_data(self, data, demo, anti, mins, ranges):
        anti = anti.rename(columns={"encounterId":"encounterid", "chartTime": "charttime"})
        anti = pd.merge(anti, demo, on='encounterid', how='left')
        anti["charttime"] = pd.to_datetime(anti["charttime"], errors="coerce")
        anti["hour"] = (anti['charttime'] - anti['encounterid'].map(mins))/ pd.Timedelta(hours=1) 
        anti_short = anti[["encounterid", "encounternumber", "charttime", "hour", "verboseForm", "valueNumber", "baseValueNumber", "isPrescribed","mainState","actionState"]]
        anti_short = anti_short.sort_values(by=['charttime'])
        anti_short = anti_short[anti_short['valueNumber'].notnull()]
        anti_short = anti_short[anti_short['hour'].notnull()]
        anti_short["TABLE"]="Antibiotics"
        anti_short["textvalue"]=""
        anti_rows = (
            anti_short[["encounterid", 'encounternumber', "hour", "verboseForm","TABLE", "textvalue"]]
            .assign(variablename="Antibiotics")
        )
        anti_rows = anti_rows.rename(columns={'verboseForm': 'value'})
        anti_rows    = anti_rows[data.columns]
        data = pd.concat([data, anti_rows], ignore_index=True)
        return data
    
    def init_vent_data(self, data, demo, vent, mins, ranges):
        vent = vent.rename(columns={"encounterId":"encounterid"})
        vent = pd.merge(vent, demo, on='encounterid', how='left')
        vent["startTime"] = pd.to_datetime(vent["startTime"], errors="coerce")
        vent["starthour"] = (vent['startTime'] - vent['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        vent["endTime"] = pd.to_datetime(vent["endTime"], errors="coerce")
        vent["endhour"] = (vent['endTime'] - vent['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        vent = vent.dropna(subset=["startTime","endTime", "starthour", "endhour"])
        vent["value"] = 1
        vent["textvalue"] = ""
        vent["TABLE"]= "VENT"
        vent["variablename"] = "VENT"
        vent = vent[["encounterid", 'encounternumber', "starthour", "endhour", "value","TABLE", "textvalue", "variablename"]]
        vent["hours"] = vent.apply(lambda row: list(range(int(row["starthour"]), int(math.ceil(row["endhour"])) + 1)), axis=1)
        vent = vent.explode("hours")
        vent["hour"] = vent["hours"]
        vent['hour'] = vent['hour'].astype(float)  
        vent["charttime"] = vent["hours"]
        vent = vent.drop(columns=["hours"])
        vent = vent[data.columns]
        data = pd.concat([data, vent], ignore_index=True)
        return data
    
    def init_ecmo_data(self, data, demo, ecmo, mins, ranges):
        ecmo = ecmo.rename(columns={"encounterId":"encounterid", "start_time":"startTime", "end_time":"endTime"})
        ecmo = pd.merge(ecmo, demo, on='encounterid', how='left')
        ecmo["startTime"] = pd.to_datetime(ecmo["startTime"], errors="coerce")
        ecmo["starthour"] = (ecmo['startTime'] - ecmo['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        ecmo["endTime"] = pd.to_datetime(ecmo["endTime"], errors="coerce")
        ecmo["endhour"] = (ecmo['endTime'] - ecmo['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        ecmo = ecmo.dropna(subset=["startTime","endTime", "starthour", "endhour", "mode"])
        ecmo["value"] = [1 if mode == "VV" else 2 for mode in ecmo["mode"]]
        ecmo["textvalue"] = ""
        ecmo["TABLE"]= "ECMO"
        ecmo["variablename"] = "ECMO"
        ecmo = ecmo[["encounterid", 'encounternumber', "starthour", "endhour", "value","TABLE", "textvalue", "variablename"]]
        ecmo["hours"] = ecmo.apply(lambda row: list(range(int(row["starthour"]), int(math.ceil(row["endhour"])) + 1)), axis=1)
        ecmo = ecmo.explode("hours")
        ecmo["hour"] = ecmo["hours"]
        ecmo['hour'] = ecmo['hour'].astype(float)  
        ecmo["charttime"] = ecmo["hours"]
        ecmo = ecmo.drop(columns=["hours"])
        ecmo = ecmo[data.columns]
        data = pd.concat([data, ecmo], ignore_index=True)
        return data



    def init_rrt_data(self, data, demo, rrt, mins, ranges):
        rrt = rrt.rename(columns={"encounterId":"encounterid", "chartTime": "charttime"})
        rrt = pd.merge(rrt, demo, on='encounterid', how='left')
        rrt["charttime"] = pd.to_datetime(rrt["charttime"], errors="coerce")
        rrt["hour"] = (rrt['charttime'] - rrt['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        rrt = rrt.sort_values(by=['charttime'])
        rrt = rrt[rrt['hour'].notnull()]
        rrt["TABLE"] = "RRT"
        rrt["textvalue"] = ""
        rrt["value"] = 1
        rrt["variablename"] = "RRT"
        rrt = rrt[data.columns]
        data = pd.concat([data, rrt], ignore_index=True)
        return data


    def init_gold_data(self, gold, demo, data, mins, ranges):
        gold = gold.rename(columns={"EncounterNumber":"encounternumber"})
        gold = pd.merge(gold, demo, on='encounternumber', how='left')
        indices = set(gold.encounterid.unique())
        good_indices = {x for x in indices if not (isinstance(x, float) and math.isnan(x))}
        gold=gold.query("value2 >= 3.0")
        gold["charttime"] = pd.to_datetime(gold["charttime"], errors="coerce")
        gold["value4"] = pd.to_datetime(gold["value4"], errors="coerce")
        gold['realdate'] = gold['value4'].fillna(gold['charttime'])
        gold_filtered = (
            gold.merge(ranges, on='encounterid', how='left')
                .query('realdate >= min and realdate <= max')
        )
        gold = gold_filtered
        gold["hour"] = (gold['realdate'] - gold['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        filter_out_ts_ind = gold.query("hour <= 48").encounterid.unique()
        data = data[~data['ts_ind'].isin(filter_out_ts_ind)]
        gold = gold[~gold['encounterid'].isin(filter_out_ts_ind)]
        return gold, good_indices, data

    def init_questionnaire_data(self, questionnaire, demo, mins, ranges):
        questionnaire = questionnaire.rename(columns={"EncounterNumber":"encounternumber"})
        questionnaire = pd.merge(questionnaire, demo, on='encounternumber', how='left')
        questionnaire["charttime"] = pd.to_datetime(questionnaire["charttime"], errors="coerce")
        questionnaire_filtered = (
            questionnaire.merge(ranges, on='encounterid', how='left')
                .query('charttime >= min and charttime <= max')
        )
        questionnaire = questionnaire_filtered
        questionnaire["hour"] = (questionnaire['charttime'] - questionnaire['encounterid'].map(mins))/ pd.Timedelta(hours=1)
        dictionary = dict()
        for index, row in questionnaire.iterrows():
            #print(row)
            ts_ind = row["encounterid"]
            hour = row["hour"]
            if ts_ind not in dictionary:
                dictionary[ts_ind]=dict()
            if hour not in dictionary[ts_ind]:
                dictionary[ts_ind][hour]=dict()
            for i in range(1, 7):
                key_key = "description"+str(i)
                value_key = "value"+str(i)
                key = row[key_key]
                value = row[value_key]
                if isinstance(key, str) or (not math.isnan(key)):
                    dictionary[ts_ind][hour][key]=value
        return dictionary
    
    def compute_icd_dict(self, data):
        icds  = data.query("TABLE=='Diagnoses'").copy()
        icd_dict = defaultdict(list)
        for row in icds.itertuples():
            icd_dict[row.ts_ind].append((row.value))
        return icd_dict
    
    def compute_text_dict(self, data):
        texts = data.query("TABLE=='TEXT'").copy()
        text_dict = defaultdict(list)
        for row in texts.itertuples():
            text_dict[row.ts_ind].append((row.hour, row.variable, row.textvalue))
        return text_dict
    
    def compute_demo_dict(self, data):
        data_demo = data.query('variable == "Age" or variable == "Gender" or variable == "Weight"').copy()
        data_demo['mean'] = np.where(data_demo['variable'].isin(["Weight"]), data_demo['mean'], 0)
        data_demo['std'] = np.where(data_demo['variable'].isin(["Weight"]), data_demo['std'], 1)
        mask = data_demo['value'].map(type).isin({int, float})
        res  = pd.to_numeric(data_demo.loc[mask, 'value']) * data_demo.loc[mask, 'std'] + data_demo.loc[mask, 'mean']
        data_demo.loc[mask, 'value'] = res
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

    def compute_clinical_data_arrays(self, data):
        data = data.drop(columns=['TABLE', 'mean', 'std'])
        data = data.drop_duplicates()
        #rm records from the last incomplete day and records with a negative hour value 
        max_record_time = data.groupby('ts_ind').agg({'hour':'max'}) - data.groupby('ts_ind').agg({'hour':'max'}).mod(24)
        max_record_time = max_record_time.rename(columns={'hour': 'max_hour'})
        max_record_time = max_record_time.query('max_hour >= 24.0')
        data = data.join(max_record_time, on = 'ts_ind', how = 'inner')
        #allow slightly negative times, which could be attributed to loose admission time charting
        data = data.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_fio2 = pd.DataFrame() 
        data_fio2['ts_ind'] = data['ts_ind'].drop_duplicates()
        data_fio2['hour'] = .9999
        data_fio2['variable'] = self.fio2_var
        data_fio2['value'] = .2
        data = pd.concat([data, data_fio2])
        data = utils.hourly_binning(data, self.binning)
        data_mask = data.copy()
        data_mask['variable'] = data_mask['variable'] + '_mask'
        data_mask['value'] = 1
        data = pd.concat([data, data_mask])
        data['variable_id'] = data.variable.map(self.var2ind_map)
        data = {ts_id: utils.df2array(ts_df, urine_var=self.urine_var,v2i_map=self.var2ind_map) for ts_id, ts_df in data.groupby('ts_ind')}
        if self.missing_value ==  "lcvf":
            data = {ts_ind: utils.lcvf_imput(arr_data, v2i_map=self.var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        elif self.missing_value ==  "interpolation":
            data = {ts_ind: utils.interpolation_imput(arr_data, v2i_map=self.var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        elif self.missing_value == "default_value":
            data = {ts_ind: utils.default_value_imput(arr_data, v2i_map=self.var2ind_map, defaults=self.default_values) for ts_ind, arr_data in data.items()}
        else:
            raise ValueError
        return data, max_record_time
    
    def compute_anibotiotics_data(self, data_antibiotics, data_dict, max_record_time):
        data_antibiotics = data_antibiotics.join(max_record_time, on = 'ts_ind', how = 'inner')
        data_antibiotics = data_antibiotics.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_antibiotics['hours'] = data_antibiotics['hour'].astype(int)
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
        data_blood_culture['hours'] = data_blood_culture['hour'].astype(int)
        
        data_blood = data_blood_culture[data_blood_culture["value"] == 1]
        data_blood = data_blood.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        blood_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for _, row in data_blood.iterrows():
            try:
                blood_dict[row['ts_ind']][row['hours']] = 1
            except Exception as e:
                pass
                #print("blood", e)

        data_fluid_culture = data_blood_culture[data_blood_culture["value"] != 1]
        data_fluid_culture = data_fluid_culture.drop(columns=['hour', 'variable', 'value', 'TABLE', 'mean', 'std'], errors='ignore').drop_duplicates()
        fluid_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for _, row in data_fluid_culture.iterrows():
            try:
                fluid_dict[row['ts_ind']][row['hours']] = 1
            except Exception as e:
                pass
                #print("blood", e)
        return blood_dict, fluid_dict
    
    def compute_rrt_data(self, data_rrt, data_dict, max_record_time):
        data_rrt = data_rrt.join(max_record_time, on='ts_ind', how='inner')
        data_rrt = data_rrt.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_rrt['hours'] = data_rrt['hour'].astype(int)
        rrt_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for _, row in data_rrt.iterrows():
            try:
                rrt_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        rrt_dict = {key: utils.fill_between_ones(rrt_dict[key], 48) for key in rrt_dict}
        return rrt_dict


    def compute_vent_data(self, data_vent, data_dict, max_record_time):
        data_vent = data_vent.join(max_record_time, on='ts_ind', how='inner')
        data_vent = data_vent.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_vent['hours'] = data_vent['hour'].astype(int)
        vent_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for _, row in data_vent.iterrows():
            try:
                vent_dict[row['ts_ind']][row['hours']] = 1
            except:
                pass
        return vent_dict
    

    def compute_ecmo_data(self, data_ecmo, data_dict, max_record_time):
        data_ecmo = data_ecmo.join(max_record_time, on='ts_ind', how='inner')
        data_ecmo = data_ecmo.query('hour > -1 and hour < max_hour').drop(columns=['max_hour'])
        data_ecmo['hours'] = data_ecmo['hour'].astype(int)
        ecmo_dict = {key:np.zeros(data_dict[key]["data_imput"].shape[0]) for key in data_dict}
        for _, row in data_ecmo.iterrows():
            try:
                ecmo_dict[row['ts_ind']][row['hours']] = row["value"]
            except:
                pass
        return ecmo_dict


    def compute_sup_sofa(self, data, sofa_data, max_record_time, demo_dict):
        def normalize_row(row):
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
        drug_conversion = {
            'Dobutamine': 1000 / 60,
            'Dopamine': 1000 / 60,
            'Epinephrine': 1000 / 60,
            'Norepinephrine': 1000 / 60
        }
        sofa_var_names = self.add_sofa_vars
        sofa_var2ind_map = utils.names2indices(sofa_var_names, add_mask=False)
        sofa_data = sofa_data.reset_index()
        sofa_data = pd.melt(sofa_data,  id_vars=['ts_ind', 'hour'], value_vars=self.add_sofa_vars)
        sofa_data['value'] = sofa_data.apply(normalize_row, axis=1)
        sofa_data['variable_id'] = sofa_data.variable.map(sofa_var2ind_map)
        supplementary_sofa_data = {ts_id: utils.df2array(ts_df, first_index = 'hour', v2i_map = sofa_var2ind_map) for ts_id, ts_df in sofa_data.groupby('ts_ind')}
        return supplementary_sofa_data, sofa_var_names, sofa_var2ind_map
    
    
    def get_organs_dysfunctions(self, questionnaire_dict, data_dict):
        def patient_organ_dysfunction(key, questionnaire_dict, data_dict):
            organs = ['Knochenmark', 'Herz', 'Leber', 'Niere', 'Gastrointestinal', 'Lunge', 'Gehirn', 'Gerinnungssystem']
            data_len = len(data_dict[key]["data_imput"])
            dysfunction_dic = {}
            for organ in organs:
                dysfunction = np.zeros(data_len)
                if key in questionnaire_dict:
                    for time in questionnaire_dict[key]:
                        if time >= data_len:
                            continue
                        one_quest = questionnaire_dict[key][time]
                        if "Organdysfunktion" in one_quest and one_quest["Organdysfunktion"] == "Ja":
                            if 'Ort'in one_quest and one_quest["Ort"] == organ:
                                if 'akut oder "neu"' in one_quest and one_quest['akut oder "neu"'] == 'akut':
                                    dysfunction[int(time)] = 1
                                if 'chronisch' in one_quest and one_quest['chronisch'] == 'chronisch':
                                    dysfunction[int(time):] =  1
                dysfunction = utils.fill_between_ones(dysfunction, 36)
                dysfunction = utils.remove_short_flags(dysfunction, 72)
                if np.any(dysfunction == 1):
                    first = np.argmax(dysfunction == 1)
                    dysfunction[first:] = 1
                dysfunction_dic[organ] = dysfunction
            return dysfunction_dic
    
        return {key: patient_organ_dysfunction(key, questionnaire_dict, data_dict) for key in data_dict}
    
    
    def compute_complete_data(self, data_dict, antibiotics_dict, blood_dict, fluid_dict, rrt_dict, vent_dict, ecmo_dict, suplementary_sofa, demo_dict,
                              icd_dict, text_dict, questionnaire_dict, good_indices, sofa_var_names, gold,
                              v2i_map, sofa_v2i_map, dysfunction_dict, day_dict):
        for ts_id in data_dict.keys():
            n_hours = data_dict[ts_id]["data_zero"].shape[0]  # total length of time series
            if ts_id in suplementary_sofa:
                supp = suplementary_sofa[ts_id]
                full_supp = np.zeros((n_hours, supp.shape[1]))
                supp_hours = supp.shape[0]
                hours_to_copy = min(n_hours, supp_hours)
                full_supp[:hours_to_copy, :] = supp[:hours_to_copy, :]
                data_dict[ts_id]["supplementary_sofa"] = full_supp
            else:
                # No data for this patient — fill with zeros
                data_dict[ts_id]["supplementary_sofa"] = np.zeros((n_hours, len(sofa_var_names)))
        for ts_id in data_dict.keys():
            data_dict[ts_id].update({'demographics': demo_dict[ts_id]})
            data_dict[ts_id].update({'blood_cultures': blood_dict[ts_id]})
            data_dict[ts_id].update({'fluid_cultures': fluid_dict[ts_id]})
            data_dict[ts_id].update({'antibiotics': antibiotics_dict[ts_id]})
            data_dict[ts_id].update({'dialysis': rrt_dict[ts_id]})
            data_dict[ts_id].update({'ventilation': vent_dict[ts_id]})
            data_dict[ts_id].update({'ecmo': ecmo_dict[ts_id]})
            data_dict[ts_id].update({"days": day_dict[ts_id]})
            if ts_id in icd_dict:
                data_dict[ts_id].update({"icd_codes": icd_dict[ts_id]})
            else:
                data_dict[ts_id].update({"icd_codes": []})
            if ts_id in text_dict:
                data_dict[ts_id].update({"texts": text_dict[ts_id]})
            if ts_id in questionnaire_dict: 
                data_dict[ts_id].update({"questionnaire": questionnaire_dict[ts_id]})
            if ts_id in dysfunction_dict:
                data_dict[ts_id].update({"organ_dysfunction": dysfunction_dict[ts_id]})
        complete_ts = data_dict
        complete_data = {}
        for ts_ind in complete_ts:
            if data_dict[ts_ind]["data_imput"].shape[0] < 2: continue
            if ts_ind not in good_indices: continue
            complete_data[ts_ind] = data_dict[ts_ind]
            #try:
            if self.sofa_type == "sofa":
                complete_data[ts_ind].update({'sofa': sofa(data_dict[ts_ind], v2i_map, sofa_v2i_map, dataset=self.name, organ_ro=self.organ_rule_out)})
            elif self.sofa_type == "sofa2":
                complete_data[ts_ind].update({'sofa': sofa2(data_dict[ts_ind], v2i_map, sofa_v2i_map, dataset=self.name, organ_ro=self.organ_rule_out)})
            #except Exception as e:
            #    print(e)
            #    del complete_data[ts_ind]
        for _, row in gold.iterrows():
            ts_ind = row["encounterid"]
            if ts_ind in complete_data:
                if "sepsis_gold" not in complete_data[ts_ind]:
                    complete_data[ts_ind]["sepsis_gold"] = np.zeros(complete_data[ts_ind]["data_imput"].shape[0])
                try:
                    complete_data[ts_ind]["sepsis_gold"][int(np.floor(row["hour"]))] = 1
                except:
                    pass
        for ts_ind in complete_data:
            if "sepsis_gold" not in complete_data[ts_ind]:
                complete_data[ts_ind]["sepsis_gold"] = np.zeros(complete_data[ts_ind]["data_imput"].shape[0])
            idx = np.where(complete_data[ts_ind]["sepsis_gold"] == 1)[0]
            if idx.size > 0:
                complete_data[ts_ind]["sepsis_gold"] = complete_data[ts_ind]["sepsis_gold"][:idx[0] + 1]
        return complete_data
    
    def apply_data_filter(self, complete_data):
        to_remove = set()
        print("umm Before Filter:", len(complete_data.keys()))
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
    data_agnet = umm_data_agent(
        var_file='../data/umm_data/vars_left_after_matching.txt',
        data_file='../data/umm_data/ZZ2_icca.csv',
        demo_file='../data/umm_data/ZZ1_patients.csv',
        icd_file='../data/umm_data/ZZ3_icd.csv',
        text_file='../data/umm_data/ZZ6_notes.csv',
        mibi_file='../data/umm_data/ZZ5_mibi_results_Pipe.csv',
        antibio_file='../data/umm_data/ZZ8_antibiose.csv',
        gold_file='../data/umm_data/ZZ4_umm_2.csv',
        vent_file='../data/umm_data/Z35_ptVentilation.csv',
        rrt_file='../data/umm_data/R28_rrt_combined_corr.csv',
        full_questionnaire="../data/umm_data/ZZ11_umm_full_questionnaire.csv",
        add_sofa_vars= ["d_dobutamine", "d_dopamine", "d_adrenaline", "d_noradrenaline"],
        default_file="../data/umm_data/defaults.json",
        ecmo_file="../data/umm_data/ecmo_umm.csv",
        fio2_var='v_fio2',
        urine_var='b_urine',
        binning="first_value",
        sofa_typ="sofa2"
    )
    print("UMM:", len(data_agnet.get_patient_keys()))



        