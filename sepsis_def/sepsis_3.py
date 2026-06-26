import numpy as np
import sys

sys.path.append('../')
import utils

class sepsis3:
    def __init__(self, clinical_sofa, si_window, od_definition, od_func, t_sepsis, si_typ, max_sofa, onset=48):
        self.sofa_keys = ["cardio", "respiratory", "coagulation", "liver", "renal", 'cns']
        self.clinical_sofa = clinical_sofa
        self.si_window = si_window
        self.od_definition = od_definition
        self.od_func = od_func
        self.t_sepsis = t_sepsis
        self.onset = onset
        self.si_typ = si_typ
        self.max_sofa = max_sofa

    def compute_sofa_at_each_timepoint(self, sofa_values, day_data=None):
        n = len(sofa_values["total"])
        agg_sofa_values = np.zeros(n, dtype=int)
        sub_sofas = {key:np.zeros(n, dtype=int) for key in self.sofa_keys}
        if self.clinical_sofa:
            for t in range(n):
                if self.max_sofa == "24":
                    start = max(0, t-23)
                    end = t+1
                elif self.max_sofa == "daily_growing":
                    day_starts = np.array(day_data)[:t+1].nonzero()[0]
                    start = day_starts[-1] if list(day_starts) else 0
                    end = t+1
                elif self.max_sofa == "daily_fix":
                    day_starts = np.array(day_data)[:t+1].nonzero()[0]
                    start = day_starts[-1] if list(day_starts) else 0
                    end = min(n, start+24)
                else:
                    raise ValueError
                total = 0
                for key in self.sofa_keys:
                    arr = np.array(sofa_values[key])
                    total += arr[start:end].max()
                    sub_sofas[key][t] += arr[start:end].max()
                agg_sofa_values[t] = total
        else:
            agg_sofa_values = sofa_values["total"]
            sub_sofas = {key:sofa_values[key] for key in sofa_values if key != "total"}
        return agg_sofa_values, sub_sofas



    def compute_suspected_infection_only_antibiotics(self, antibiotics, onset=48):
        n = len(antibiotics)
        suspected_infection = np.zeros(n, dtype=int)
        for t in range(onset, n, 1):
            if sum(antibiotics[t:min(t+24, n)]) >= 2:
                suspected_infection[t] = 1
        return suspected_infection

    def compute_suspected_infection(self, antibiotics, blood_cultures, onset=48):
        n = len(antibiotics)
        suspected_infection = np.zeros(n, dtype=int)
        for t in range(onset, n, 1):
            # Case A: blood culture first
            if blood_cultures[t] > 0:
                if np.any(antibiotics[t:min(t+72, n)] > 0 ):
                    suspected_infection[t] = 1
            # Case B: antibiotics first
            if antibiotics[t] > 0:
                if np.any(blood_cultures[t:min(t+24, n)] > 0):
                    suspected_infection[t] = 1
        return suspected_infection
    

    def _build_blood_cultures(self, blood, fluid):
        if self.si_typ in ["sepsis_3", "abx", "sepsis_3_with_2abx"]:
            combined = np.array(blood) + np.array(fluid)
            return np.array([1 if value >= 1 else 0 for value in combined])
        elif self.si_typ in ["cdc_ase", "abx_and_blood"]:
            return np.array(blood)
        else:
            raise ValueError
    
    def _build_abx(self, dict_abx):
        first_key = next(iter(dict_abx))
        final_abx = np.zeros(len(dict_abx[first_key]))
        for key in dict_abx:
            flags = dict_abx[key]
            if self.si_typ == "sepsis_3_with_2abx":
                flags = utils.check_double_dose(flags, 36)
            else:
                flags = utils.fill_between_ones(flags, 36)
                if self.si_typ == "cdc_ase":
                    flags = utils.remove_short_flags(flags, 96)
                flags = utils.keep_only_first_ones(flags)
            final_abx += np.array(flags)
        return final_abx

    def get_sepsis_label_timeserises(self, antibiotics, blood_cultures, fluid_cultures, sofa_dic, ablation="both", report_sub_timings=False, day_data=None):
        blood_cultures = self._build_blood_cultures(blood_cultures, fluid_cultures)
        antibiotics = self._build_abx(antibiotics)
        t_sepsis_timeseries = np.zeros(len(antibiotics))
        sofa_values, _ = self.compute_sofa_at_each_timepoint(sofa_dic, day_data=day_data)
        if ablation == "od":
            suspected_infection = np.ones(len(antibiotics))
        elif self.si_typ in ["sepsis_3", "cdc_ase", "sepsis_3_with_2abx", "abx_and_blood"]:
                suspected_infection = self.compute_suspected_infection(antibiotics, blood_cultures, onset=self.onset)
        elif self.si_typ == "abx":
            suspected_infection = self.compute_suspected_infection_only_antibiotics(antibiotics, onset=self.onset)
        
        if ablation == "si":
            t_sepsis_timeseries = suspected_infection
        else:
            if self.od_definition == "delta":
                t_sofa_l, t_si_l = self.compute_od_delta_timeseries(suspected_infection, sofa_values)
            else:
                t_sofa_l, t_si_l = self.compute_od_baseline_timeseries(suspected_infection, sofa_values)
            t_sepsis_l = [self.determine_t_sepsis(t_sofa, t_si) for t_sofa, t_si in zip(t_sofa_l, t_si_l)]
            for t in t_sepsis_l:
                t_sepsis_timeseries[t] = 1
        t_sepsis_timeseries[:self.onset] = 0
        if report_sub_timings and ablation=="both":
            return t_sepsis_timeseries, t_sepsis_l, t_sofa_l, t_si_l
        return t_sepsis_timeseries
    

    def compute_od_delta_timeseries(self, suspected_infection, sofa_values, delta=2):
        n = len(suspected_infection)
        t_sofa_list = []
        t_si_list = []
        for t in range(n):
            if suspected_infection[t] == 1:
                start = max(0, t-self.si_window[0])
                end = min(n, t+self.si_window[1]+1)
                if self.od_func == "current_vs_minimum":
                    for i in range(start+1, end):
                        if (sofa_values[i] - min(sofa_values[start: i])) >= delta:
                            t_sofa = i
                            t_si = t
                            t_sofa_list.append(t_sofa)
                            t_si_list.append(t_si)
                            break
                if self.od_func == "current_vs_start":
                    for i in range(start, end):
                        if (sofa_values[i] - sofa_values[start]) >= delta:
                            t_sofa = i
                            t_si = t
                            t_sofa_list.append(t_sofa)
                            t_si_list.append(t_si)
                            break
                if self.od_func == "current_vs_-24h": ### not in use!
                    print("DONT USE")
                    for i in range(start, end):
                        day_bevor = max(0, i-24)
                        if sofa_values[i] - sofa_values[day_bevor] >= delta:
                            t_sofa = i
                            t_si = t
                            t_sofa_list.append(t_sofa)
                            t_si_list.append(t_si)
                            break
                if self.od_func == "min_max" or self.od_func == "min_max_v2":
                    if start != t and t!=end:
                        min_sofa = sofa_values[start:t].min()
                        max_sofa = sofa_values[t:end].max()
                        if (max_sofa - min_sofa) >= delta:
                            if self.od_func == "min_max":
                                t_sofa = t + np.argmax(sofa_values[t:end])
                            else:
                                t_min  = np.argmin(sofa_values[start:t])
                                t_sofa = start + t_min + np.where(sofa_values[start+t_min:end] == max_sofa)[0][0]
                            t_si = t
                            t_sofa_list.append(t_sofa)
                            t_si_list.append(t_si)
                if self.od_func == "current_vs_min_6h":
                    start = start + 1 if start == 0 else start
                    for i in range(start, end):
                        six_hours = max(0, i-6)
                        if (sofa_values[i] - min(sofa_values[six_hours:i])) >= delta:
                            t_sofa = i
                            t_si = t
                            t_sofa_list.append(t_sofa)
                            t_si_list.append(t_si)
                            break
                if self.od_func == "current_vs_min_24h":
                    start = start + 1 if start == 0 else start
                    for i in range(start, end):
                        day_bevor = max(0, i-24)
                        if (sofa_values[i] - min(sofa_values[day_bevor:i])) >= delta:
                            t_sofa = i
                            t_si = t
                            t_sofa_list.append(t_sofa)
                            t_si_list.append(t_si)
                            break
                if self.od_func == "current_vs_last_outside":
                    last_obs_i = 0 if start == 0 else start-1
                    for i in range(start, end):
                        if (sofa_values[i] - sofa_values[last_obs_i]) >= delta:
                            t_sofa = i
                            t_si = t
                            t_sofa_list.append(t_sofa)
                            t_si_list.append(t_si)
                            break
        return t_sofa_list, t_si_list
    
    def compute_od_baseline_timeseries(self, suspected_infection, sofa_values):
        n = len(suspected_infection)
        t_sofa_list = []
        t_si_list = []
        for t in range(n):
            if self.od_func == "maximum":
                if suspected_infection[t] == 1:
                    start = max(0, t-self.si_window[0])
                    end = min(n, t+self.si_window[1]+1)
                    if max(sofa_values[start: end]) >=2:
                        t_sofa = np.argmax(sofa_values[start: end]) + start
                        t_si = t
                        t_sofa_list.append(t_sofa)
                        t_si_list.append(t_si)
            if self.od_func == "first_value":
                if suspected_infection[t] == 1:
                    start = max(0, t-self.si_window[0])
                    end = min(n, t+self.si_window[1]+1)
                    if max(sofa_values[start: end]) >=2:
                        t_sofa = next(i for i,v in enumerate(sofa_values[start:end]) if v >= 2) + start
                        t_si = t
                        t_sofa_list.append(t_sofa)
                        t_si_list.append(t_si)
        return t_sofa_list, t_si_list

    def determine_t_sepsis(self, t_sofa, t_si):
        if t_sofa == -1 and t_si == -1:
            return -1
        elif t_sofa == -1:
            return t_si
        else:
            if self.t_sepsis == "t_sofa":
                return t_sofa
            elif self.t_sepsis == "t_si":
                return t_si
            elif self.t_sepsis == "max":
                return max([t_sofa, t_si])
            else:
                return min([t_sofa, t_si])






