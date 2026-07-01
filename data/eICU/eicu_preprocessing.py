import numpy as np
import pandas as pd
import joblib
import re
from tqdm import tqdm
import warnings
import argparse
warnings.filterwarnings("ignore")
tqdm.pandas()


parser = argparse.ArgumentParser(prog='eicu_preprocessing')
parser.add_argument("--datapath", type=str, default="eicu-crd/2.0/", help="Path to eICU data")
args = parser.parse_args()

mimic_data_dir = args.datapath
DATA_PATH = "eicu-crd/2.0/"

def calculate_stroke_volume(vitalP_list, vitalA_list):
    
    # Extract HR data from vitalPeriodic
    hr_data = vitalP_list[vitalP_list['var'] == 'HR'][['stayid', 'time', 'value']].copy()
    hr_data.rename(columns={'value': 'HR'}, inplace=True)
    print(f"✓ Extracted HR data: {len(hr_data):,} measurements from {hr_data['stayid'].nunique():,} patients")
    
    # Extract cardiac output data from vitalAperiodic
    co_data = vitalA_list[vitalA_list['var'] == 'heart_time_volume'][['stayid', 'time', 'value']].copy()
    co_data.rename(columns={'value': 'cardiac_output'}, inplace=True)
    print(f"✓ Extracted cardiac output: {len(co_data):,} measurements from {co_data['stayid'].nunique():,} patients")
    
    # Find patients with both measurements
    patients_with_hr = set(hr_data['stayid'].unique())
    patients_with_co = set(co_data['stayid'].unique())
    patients_with_both = patients_with_hr.intersection(patients_with_co)
    
    print(f"\n✓ Patients with both HR and CO: {len(patients_with_both):,}")
    
    if len(patients_with_both) == 0:
        print("WARNING: No patients with both measurements found!")
        return pd.DataFrame(columns=['stayid', 'time', 'var', 'value', 'textvalue', 'TABLE'])
    
    stroke_volume_records = []
    
    # Process each patient
    for stayid in tqdm(patients_with_both, desc="Calculating stroke volume", unit="patients"):
        # Get patient-specific data
        patient_hr = hr_data[hr_data['stayid'] == stayid].copy()
        patient_co = co_data[co_data['stayid'] == stayid].copy()
        
        # Merge on time with outer join to keep all time points
        merged = pd.merge(patient_hr, patient_co, on=['stayid', 'time'], how='outer')
        merged.sort_values('time', inplace=True)
        
        # Forward fill to propagate values forward in time
        merged['HR_filled'] = merged['HR'].fillna(method='ffill')
        merged['CO_filled'] = merged['cardiac_output'].fillna(method='ffill')
        
        merged['HR_filled'] = merged['HR_filled'].fillna(method='bfill')
        merged['CO_filled'] = merged['CO_filled'].fillna(method='bfill')
        
        valid_mask = (
            merged['HR_filled'].notna() & 
            merged['CO_filled'].notna() & 
            (merged['HR_filled'] > 0) & 
            (merged['CO_filled'] > 0)     
        )
        
        merged['stroke_volume'] = np.nan
        merged.loc[valid_mask, 'stroke_volume'] = (
            (merged.loc[valid_mask, 'CO_filled'] / merged.loc[valid_mask, 'HR_filled']) * 1000
        )
        
        # Filter to physiological range
        # Normal range: 60-100 mL/beat
        # ICU range (wider): 20-200 mL/beat to account for critically ill patients
        sv_valid = merged[
            (merged['stroke_volume'].notna()) & 
            (merged['stroke_volume'] >= 20) & 
            (merged['stroke_volume'] <= 200)
        ]
        
        # Add valid measurements to records
        for _, row in sv_valid.iterrows():
            stroke_volume_records.append({
                'stayid': stayid,
                'time': row['time'],
                'value': row['stroke_volume']
            })
    
    # Create DataFrame in standard format
    if len(stroke_volume_records) > 0:
        stroke_volume_list = pd.DataFrame(stroke_volume_records)
        stroke_volume_list['var'] = 'stroke_volume'
        stroke_volume_list['textvalue'] = ""
        stroke_volume_list['TABLE'] = "Measurement"
        stroke_volume_list = stroke_volume_list[['stayid', 'time', 'var', 'value', 'textvalue', 'TABLE']]
        
        print(f"\n" + "="*70)
        print("STROKE VOLUME CALCULATION COMPLETE")
        print("="*70)
        print(f"Total measurements:     {len(stroke_volume_list):,}")
        print(f"Unique patients:        {stroke_volume_list['stayid'].nunique():,}")
        print(f"Mean stroke volume:     {stroke_volume_list['value'].mean():.2f} mL/beat")
        print(f"Std stroke volume:      {stroke_volume_list['value'].std():.2f} mL/beat")
        print(f"Median stroke volume:   {stroke_volume_list['value'].median():.2f} mL/beat")
        print(f"Range:                  [{stroke_volume_list['value'].min():.2f}, {stroke_volume_list['value'].max():.2f}] mL/beat")
        print(f"25th percentile:        {stroke_volume_list['value'].quantile(0.25):.2f} mL/beat")
        print(f"75th percentile:        {stroke_volume_list['value'].quantile(0.75):.2f} mL/beat")
        print("="*70 + "\n")
    else:
        print("\nWARNING: No valid stroke volume measurements calculated!")
        stroke_volume_list = pd.DataFrame(columns=['stayid', 'time', 'var', 'value', 'textvalue', 'TABLE'])
    
    return stroke_volume_list


# rasparatory support
respchart = pd.read_csv(DATA_PATH + 'respiratoryCharting.csv')
nursechart = pd.read_csv(DATA_PATH + 'nurseCharting.csv')
treatment = pd.read_csv(DATA_PATH + 'treatment.csv')

df_nurse = pd.DataFrame({
    "icustay_id": nursechart["patientunitstayid"],
    "charttime": nursechart["nursingchartoffset"],
    "string": nursechart["nursingchartvalue"].str.lower(),
    "activeUponDischarge": np.nan
})

# respchart label
df_resp_label = pd.DataFrame({
    "icustay_id": respchart["patientunitstayid"],
    "charttime": respchart["respchartoffset"],
    "string": respchart["respchartvaluelabel"].str.lower(),
    "activeUponDischarge": np.nan
})

# respchart oxygen device
mask_device = respchart["respchartvaluelabel"].str.lower().isin([
    "o2 device", "respiratory device", "ventilator type", "oxygen delivery method"
])

df_resp_device = pd.DataFrame({
    "icustay_id": respchart.loc[mask_device, "patientunitstayid"],
    "charttime": respchart.loc[mask_device, "respchartoffset"],
    "string": respchart.loc[mask_device, "respchartvalue"].str.lower(),
    "activeUponDischarge": np.nan
})

# treatment
df_treat = pd.DataFrame({
    "icustay_id": treatment["patientunitstayid"],
    "charttime": treatment["treatmentoffset"],
    "string": treatment["treatmentstring"].str.lower(),
    "activeUponDischarge": treatment["activeupondischarge"]
})

events = pd.concat(
    [df_nurse, df_resp_label, df_resp_device, df_treat],
    ignore_index=True
)

def classify_oxygen(s):
    if pd.isna(s):
        return np.nan

    # Invasive
    invasive_exact = {
        "plateau pressure", "postion at lip", "position at lip", "pressure control"
    }
    if (
        s in invasive_exact or
        "set vt" in s or "sputum" in s or "rsbi" in s or
        "tube" in s or "ett" in s or "endotracheal" in s or
        "tracheal suctioning" in s or "tracheostomy" in s or
        "reintubation" in s or "assist controlled" in s or
        "volume controlled" in s or "pressure controlled" in s or
        "trach collar" in s
    ):
        return 1

    # Non-invasive
    if (
        s in {"bi-pap", "ambubag"} or
        "ipap" in s or "niv" in s or "epap" in s or
        "mask leak" in s or "volume assured" in s or
        "non-invasive ventilation" in s or "cpap" in s
    ):
        return 1

    # Invasive oder non-invasive
    mixed_exact = {
        "flowtrigger","peep","tv/kg ibw","mean airway pressure",
        "peak insp. pressure","exhaled mv","exhaled tv (machine)",
        "exhaled tv (patient)","flow sensitivity","peak flow",
        "f total","pressure to trigger ps","adult con setting set rr",
        "adult con setting set vt","vti","exhaled vt",
        "adult con alarms hi press alarm","mve","respiratory phase",
        "inspiratory pressure, set","a1: high exhaled vt",
        "set fraction of inspired oxygen (fio2)","insp flow (l/min)",
        "adult con setting spont exp vt","spont tv",
        "pulse ox results vt","vt spontaneous (ml)",
        "peak pressure","ltv1200","tc"
    }
    if (
        s in mixed_exact or
        ("vent" in s and "hyperventilat" not in s) or
        "tidal" in s or "flow rate" in s or
        "minute volume" in s or "leak" in s or
        "pressure support" in s or "tidal volume" in s
    ):
        return 1

    # Supplemental oxygen
    supp_exact = {
        "t-piece","blow-by","oxyhood","nc","oxymizer","hfnc",
        "oximizer","high flow","oxymask","nch","hi flow",
        "hiflow","hhfnc","nasal canula","face tent",
        "high flow mask","aerosol mask","venturi mask",
        "cool aerosol mask","simple mask","face mask"
    }
    if (
        s in supp_exact or
        "nasal cannula" in s or
        "non-rebreather" in s or
        "nasal mask" in s or
        "face tent" in s
    ):
        return 1

    # Oxygen therapy unknown
    if (
        s in {"pressure support","rr spont","ps","insp cycle off (%)","trach mask/collar"} or
        "spontaneous" in s or
        "oxygen therapy" in s
    ):
        return 1

    return np.nan

events["oxygen_therapy"] = events["string"].apply(classify_oxygen)
events = events.dropna(subset=['oxygen_therapy'])
respiratorycare = (
    events[["icustay_id", "charttime"]]
          .rename(columns={"icustay_id": 'stayid', "charttime":"time"})
           .assign(value=1, var="Ventilation", textvalue="", TABLE="Ventilation")
)
respiratorycare = respiratorycare.groupby(['stayid', 'time'], as_index=False, sort=False).head(1)


medication = pd.read_csv(DATA_PATH + 'medication.csv')
medication2 = medication.dropna(subset=['drugname'])
pattern = (
    r"cipro|flagyl|maxipime|metronidazole|tazobactam|zosyn|"
    r"cef(?:azolin|epime)|"
    r"(?:(?:(?:azithro|clinda|vanco)my|ofloxa|vanco)c|levaqu|piperacill|roceph)in"
)
medication2["matched_drug"] = medication2["drugname"].str.extract(f"({pattern})", flags=re.IGNORECASE)
medication2 = medication2[medication2["matched_drug"].notna()]
medication2 = medication2[medication2['drugordercancelled']=='No']

AB_cases_meds = (
    medication2[["patientunitstayid", 'drugstartoffset']]
          .rename(columns={'patientunitstayid': 'stayid', "drugstartoffset":"time"})
           .assign(value=1, var="Antibiotics", textvalue=medication2["matched_drug"], TABLE="Antibiotics")

)

indrugs = pd.read_csv(DATA_PATH + 'infusionDrug.csv')
indrugs = indrugs.dropna(subset=['drugname'])
pattern = (
    r"bactrim|cipro|flagyl|metronidazole|zithromax|zosyn|"
    r"(?:amika|cleo|ofloxa)cin|"
    r"(?:azithro|clinda|tobra|vanco)mycin|"
    r"(?:ampi|oxa|peni|pipera)cillin|"
    r"cefazolin|levaquin|rifampin"
)
indrugs["matched_drug"] = indrugs["drugname"].str.extract(f"({pattern})", flags=re.IGNORECASE)
indrugs = indrugs[indrugs["matched_drug"].notna()]

AB_cases_indrugs = (
    indrugs[["patientunitstayid", 'infusionoffset']]
          .rename(columns={'patientunitstayid': 'stayid', "infusionoffset":"time"})
           .assign(value=1, var="Antibiotics", textvalue=indrugs["matched_drug"], TABLE="Antibiotics")

)
AB_cases = pd.concat([AB_cases_meds, AB_cases_indrugs])

microlab = pd.read_csv(DATA_PATH + 'microLab.csv') # 2.923 unique
microlab = (
    microlab[["patientunitstayid", 'culturetakenoffset']]
          .rename(columns={'patientunitstayid': 'stayid', "culturetakenoffset":"time"})
           .assign(value=1, var="Blood Culture", textvalue=microlab["culturesite"], TABLE="Blood Culture")
)

notes = pd.read_csv(DATA_PATH + 'note.csv') # 2.923 unique

notes = (
    notes[["patientunitstayid", 'noteoffset', 'notetype', 'notepath']]
          .rename(columns={'patientunitstayid': 'stayid', "noteoffset":"time", "notetype":"value", "notepath":"textvalue"})
           .assign(value=1, var="Clinical Notes",  TABLE="TEXT")
)

diagnoses = pd.read_csv(DATA_PATH + 'diagnosis.csv') # 2.923 unique

diagnoses = (
    diagnoses[["patientunitstayid", 'diagnosisoffset', "icd9code", "diagnosisstring"]]
          .rename(columns={'patientunitstayid': 'stayid', "diagnosisoffset":"time", "icd9code": "value", "diagnosisstring":"textvalue"})
    .assign(TABLE="Diagnoses")
)

# load patients and exclude some
pat = pd.read_csv(DATA_PATH + 'patient.csv')
pat.loc[pat['age'] =='> 89', 'age'] = 91.4  # change '> 89' to 91.4
pat.loc[pd.isna(pat['age']), 'age'] = -3 # change unknown to -3
pat['age'] = pat['age'].astype(float)
print('Number of patients:',len(pat),'(no exclusion)')
pat = pat[pat['age']>17]
print('Number of patients:',len(pat),'(age exclusion)')
pat = pat[(pat['gender']=='Male')|(pat['gender']=='Female')]
print('Number of patients:',len(pat),'(age and gender exclusion)')
pat = pat[pat['unitdischargeoffset']>24*60-1]
print('Number of patients:',len(pat),'(age and gender and 24h exclusion)')
pat = pat[pat['unitdischargeoffset']>48*60-1]
print('Number of patients:',len(pat),'(age and gender and 48h exclusion)')

log_str = 'Experiment started' + str(len(pat))
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)


""" 1, vitalPeriodic
contains 17 different variables.
only 8 vars are collected, 
maybe add 'cvp', 'pasystolic','padiastolic', 'pamean', 'st1', 'st2', 'st3', 'icp'
these eight contain 316.485.347 single data from 12.086 to 76.662 patients 


"""
vitalP = pd.read_csv(DATA_PATH + 'vitalPeriodic.csv')
# ['vitalperiodicid', 'patientunitstayid', 'observationoffset', 'temperature', 'sao2', 'heartrate', 'respiration', 'cvp', 'etco2',
#  'systemicsystolic', 'systemicdiastolic', 'systemicmean', 'pasystolic','padiastolic', 'pamean', 'st1', 'st2', 'st3', 'icp']

vitalP = vitalP[(vitalP['patientunitstayid'].isin(pat['patientunitstayid'])) & (vitalP['observationoffset']<24*60*7)& (vitalP['observationoffset']>=0)]  # reduce to included data

vitalP_list = pd.DataFrame()
for key in ['temperature','sao2','heartrate', 'respiration','etco2','systemicsystolic','systemicdiastolic','systemicmean']:
    aux = vitalP[vitalP[key]>0][['patientunitstayid','observationoffset', key]]
    aux['variable'] = key
    if key == 'systemicmean':
        aux['variable'] = 'MBP'
        aux = aux[aux[key]<= 375]
    elif key == 'systemicsystolic':
        aux['variable'] = 'SBP'
        aux = aux[aux[key]<= 375]
    elif key == 'systemicdiastolic':
        aux['variable'] = 'DBP'
        aux = aux[aux[key]<= 375]
    elif key == 'sao2':
        aux = aux[aux[key]<= 100]
        aux['variable'] = 'O2 Saturation'
    elif key == 'heartrate':
        aux = aux[aux[key]<= 390]
        aux['variable'] = 'HR'
    elif key == 'respiration':
        aux = aux[aux[key]<= 330]
        aux['variable'] = 'RR'
    elif key == 'temperature':
        aux = aux[aux[key].between(14.2,47)]
        aux['variable'] = 'Temperature'
    elif key == 'etco2':
        aux = aux[aux[key]<= 100]
        aux['variable'] = 'EtCO2'
    aux.rename(columns={key: 'value'}, inplace=True)
    vitalP_list = pd.concat([vitalP_list, aux], ignore_index=True)
    log_str =  'vitalPeriodic & ' + key + ' & ' + str(len(aux['patientunitstayid'].unique())) + ' & ' + str(len(aux)) + '//'
    print(log_str)
    with open('log_vars.csv', 'a') as file:
        print(log_str, file=file)
vitalP_list.rename(columns={'patientunitstayid':'stayid','observationoffset':'time','variable':'var'},inplace=True)
vitalP_list = vitalP_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
vitalP_list.to_csv('vitalP_list.csv', index=False)
log_str =  'vitalPeriodic&                             & ' + str(len(vitalP_list['stayid'].unique())) + ' & ' + str(len(vitalP_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('vitalP read with', len(vitalP_list), 'entries.')  # 342141929 (unfiltered)


import warnings
warnings.filterwarnings("ignore")
"""2, vitalAperiodic
up to 10 variables
we use only 3: MBP, SBP, DBP
don't use: paop, cardiacoutput, cardiacinput, svr, svri, pvr, pvri
    contains 76.224 resp. 76.233 different patients (98%)
contains 40.781.278 different entries 
maybe data from vitalP are also included in these. (then delete vitalP SBP, MBP, DBP?)
"""

vitalA = pd.read_csv(DATA_PATH + 'vitalAperiodic.csv')
vitalA = vitalA[(vitalA['patientunitstayid'].isin(pat['patientunitstayid'])) & (vitalA['observationoffset']<24*60*7) & (vitalA['observationoffset']>=0)]  # reduce to included data
vitalA_list = pd.DataFrame()
for key in ['noninvasivesystolic','noninvasivediastolic', 'noninvasivemean', "svri", "cardiacoutput"]:
    aux = vitalA[vitalA[key]>0][['patientunitstayid','observationoffset', key]]
    # aux['variable'] = key
    if key == 'noninvasivemean':
        aux['variable'] = 'MBP'
    elif key == 'noninvasivesystolic':
        aux['variable'] = 'SBP'
    elif key == 'noninvasivediastolic':
        aux['variable'] = 'DBP'
    elif key == 'svri':
        aux['variable'] = 'SVRI'
    elif key == 'cardiacoutput':
        aux['variable'] = 'heart_time_volume'
    aux.rename(columns={key: 'value'}, inplace=True)
    vitalA_list = pd.concat([vitalA_list, aux], ignore_index=True)
    log_str =  'vitalAperiodic & ' + key + ' & ' + str(len(aux['patientunitstayid'].unique())) + ' & ' + str(len(aux)) + '//'
    print(log_str)
    with open('log_vars.csv', 'a') as file:
        print(log_str, file=file)
vitalA_list.rename(columns={'patientunitstayid':'stayid','observationoffset':'time','variable':'var'},inplace=True)
vitalA_list = vitalA_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
vitalA_list.to_csv('vitalA_list.csv', index=False)
# Calculate stroke volume
print('\n' + '='*70)
print('PROCESSING: Stroke Volume Calculation')
print('='*70)
stroke_volume_list = calculate_stroke_volume(vitalP_list, vitalA_list)
stroke_volume_list.to_csv('stroke_volume_list.csv', index=False)

log_str = 'stroke_volume & calculated & ' + str(len(stroke_volume_list['stayid'].unique())) + ' & ' + str(len(stroke_volume_list)) + '//'
print(log_str)
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)

print(f'Stroke volume calculated with {len(stroke_volume_list):,} entries.')
print('='*70 + '\n')

# Show distribution
if len(stroke_volume_list) > 0:
    print(stroke_volume_list.groupby('var').count().reset_index()[['var','value']])
log_str =  'vitalAperiodic&                             & ' + str(len(vitalA_list['stayid'].unique())) + ' & ' + str(len(vitalA_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('vitalA read with', len(vitalA_list), 'entries.')

"""3, lab
use 51 variables
"""

lab = pd.read_csv(DATA_PATH + 'lab.csv')
lab = lab[(lab['patientunitstayid'].isin(pat['patientunitstayid'])) & (lab['labresultoffset']<24*60*7) & (lab['labresultoffset']>=0) & (lab['labresult']>=0)]  # reduce to included data
print(lab)
list_labname = ['bedside glucose', 'potassium', 'sodium', 'glucose', 'Hgb', 'chloride',                             
       'Hct', 'creatinine', 'BUN', 'calcium', 'bicarbonate',                                                        
       'platelets x 1000', 'WBC x 1000', 'RBC', 'MCV', 'MCHC', 'MCH', 'RDW',                                       
       'anion gap', 'magnesium', '-lymphs', '-monos',                                                             
       '-basos', 'albumin', 'AST (SGOT)', 'ALT (SGPT)',                                                            
       'alkaline phos.', 'total bilirubin', 'phosphate', 'paO2', 'paCO2', 'pH',                                   
       'PT - INR', 'PT', 'FiO2', 'O2 Sat (%)', 'Base Excess', 'PTT',                                              
       'lactate', 'troponin - I', 'fibrinogen', 'Total CO2',                                                       
       'Temperature', 'direct bilirubin', 'Respiratory Rate', 'urinary creatinine','-eos', '-polys', 'HCO3',      
       'Base Deficit','MPV','total protein', "CRP", "lipase", "PT - INR"]


lab_list = pd.DataFrame()
for key in list_labname:
    aux = lab[lab['labname']==key][['patientunitstayid','labresultoffset', 'labresult','labname']]
    # rename and update labname
    len_aux = len(aux)
    if key=='bedside glucose':
        aux['labname'] ='Bedside Glucose' 
        aux = aux[aux['labresult'].between(0,2200)]
    elif key=='potassium':
        aux['labname'] ='Potassium' 
        aux = aux[aux['labresult'].between(0,15)]
    elif key=='sodium':
        aux['labname'] ='Sodium' 
        aux = aux[aux['labresult'].between(0,250)]
    elif key=='glucose':
        aux['labname'] ='Glucose' 
        aux = aux[aux['labresult'].between(0,2200)]
    elif key=='Hgb':
        aux['labname'] ='Hgb' 
        aux = aux[aux['labresult'].between(0,30)]
    elif key=='chloride':
        aux['labname'] ='Chloride' 
        aux = aux[aux['labresult'].between(0, 200)]
    elif key=='Hct':
        aux = aux[aux['labresult'].between(0,100)]
    elif key=='creatinine':
        aux['labname'] ='Creatinine (Blood)' 
        aux = aux[aux['labresult'].between(0,66)]
    elif key=='BUN':
        aux = aux[aux['labresult'].between(0,275)]
    elif key=='calcium':
        aux['labname'] ='Calcium' 
        aux = aux[aux['labresult'].between(0, 40)] # like Calcium Total
    elif key=='bicarbonate':
        aux['labname'] ='Bicarbonate' 
        aux = aux[aux['labresult'].between(0,66)]
    elif key=='HCO3':
        aux['labname'] ='Bicarbonate' 
        aux = aux[aux['labresult'].between(0,66)]
    elif key=='platelets x 1000':
        aux['labname'] ='Platelets' 
        aux = aux[aux['labresult'].between(0,2200)]
    elif key=='WBC x 1000':
        aux['labname'] ='WBC' 
        aux = aux[aux['labresult'].between(0,1100)]
    elif key=='RBC':
        aux = aux[aux['labresult'].between(0,14)]
    elif key=='MCV':
        aux = aux[aux['labresult'].between(0,150)]
    elif key=='MCHC':
        aux = aux[aux['labresult'].between(0,50)]
    elif key=='MCH':
        aux = aux[aux['labresult'].between(0, 50)]
    elif key=='RDW':
        aux = aux[aux['labresult'].between(0,37)]
    elif key=='anion gap':
        aux['labname'] ='Anion Gap' 
        aux = aux[aux['labresult'].between(0,55)]
    elif key=='magnesium':
        aux['labname'] ='Magnesium' 
        aux = aux[aux['labresult'].between(0,22)]
    elif key=='-lymphs':
        aux['labname'] ='Lymphocytes' 
        aux = aux[aux['labresult'].between(0,100)]
    elif key=='-monos':
        aux['labname'] ='Monocytes' 
        aux = aux[aux['labresult'].between(0,100)]
    elif key=='-basos':
        aux['labname'] ='Basophils' 
        aux = aux[aux['labresult'].between(0,100)]
    elif key=='albumin':
        aux['labname'] ='Albumin' 
        aux = aux[aux['labresult'].between(0,10)]
    elif key=='AST (SGOT)':
        aux['labname'] ='AST' 
        aux = aux[aux['labresult'].between(0, 22000)]
    elif key=='ALT (SGPT)':
        aux['labname'] ='ALT' 
        aux = aux[aux['labresult'].between(0, 11000)]
    elif key=='alkaline phos.':
        aux['labname'] ='ALP' 
        aux = aux[aux['labresult'].between(0,4000)]
    elif key=='total bilirubin':
        aux['labname'] ='Bilirubin (Total)' 
        aux = aux[aux['labresult'].between(0,66)]
    elif key=='phosphate':
        aux['labname'] ='Phosphate' 
        aux = aux[aux['labresult'].between(0,22)]
    elif key=='paO2':
        aux['labname'] ='PaO2' 
        aux = aux[aux['labresult'].between(0,770)]
    elif key=='paCO2':
        aux['labname'] ='PaCO2' 
        aux = aux[aux['labresult'].between(0,220)]
    elif key=='pH':
        aux['labname'] ='pH' 
        aux = aux[aux['labresult'].between(0,14)]
    elif key=='PT - INR':
        aux['labname'] ='INR' 
        aux = aux[aux['labresult'].between(0,150)]
    elif key=='PT':
        aux = aux[aux['labresult'].between(0,150)]
    elif key=='FiO2':
        aux.loc[aux['labresult'] > 1000, 'labresult'] /= 10000
        aux.loc[aux['labresult'] > 100, 'labresult'] /= 1000
        aux.loc[aux['labresult'] > 10, 'labresult'] /= 100
        aux.loc[aux['labresult'] > 1, 'labresult'] /= 10
        aux = aux[aux['labresult'].between(0.2,1)]
    elif key=='O2 Sat (%)':
        aux['labname'] ='O2 Saturation' 
        aux = aux[aux['labresult'].between(0,100)]
    elif key=='Base Excess':
        aux = aux[aux['labresult'].between(-31, 28)]
    elif key=='PTT':
        aux = aux[aux['labresult'].between(0,150)]
    elif key=='lactate':
        aux['labname'] ='Lactate' 
        aux = aux[aux['labresult'].between(0,33)]
    elif key=='troponin - I':
        aux['labname'] ='Troponin - I' 
        aux = aux[aux['labresult'].between(0,15000)]  # not available
    elif key=='fibrinogen':
        aux['labname'] ='Fibrinogen' 
        aux = aux[aux['labresult'].between(0,15000)]  # not available
    elif key=='Total CO2':
        aux['labname'] ='CO2 (Total)' 
        aux = aux[aux['labresult'].between(0,65)]
    elif key=='Temperature':
        aux = aux[aux['labresult'].between(14.2,47)]
    elif key=='direct bilirubin':
        aux['labname'] ='Bilirubin (Direct)' 
        aux = aux[aux['labresult'].between(0,66)]
    elif key=='Respiratory Rate':
        aux['labname'] ='RR' 
        aux = aux[aux['labresult'].between(0,330)]
    elif key=='urinary creatinine':
        aux['labname'] ='Creatinine (Urine)' 
        aux = aux[aux['labresult'].between(0,650)]
    elif key=='-eos':
        aux['labname'] ='Eoisinophils' 
        aux = aux[aux['labresult'].between(0,100)]
    elif key=='-polys':
        aux['labname'] ='Neutrophils' 
        aux = aux[aux['labresult'].between(0,100)]
    elif key=='total protein':
        aux['labname'] ='Protein (Total)' 
        # aux = aux[aux['labresult'].between(0,100)] # (0 - 16)
    elif key=='MPV':
        aux = aux[aux['labresult'].between(4,17)]  # deletes 9 & 3 values
    print(aux['labname'].iloc[0], len(aux), len_aux-len(aux))
    log_str =  'lab & ' + key + ' & ' + str(len(aux['patientunitstayid'].unique())) + ' & ' + str(len(aux)) + ' & ' + str(len_aux-len(aux)) + '//'
    with open('log_vars.csv', 'a') as file:
        print(log_str, file=file)
    lab_list = pd.concat([lab_list, aux], ignore_index=True)
aux = lab[lab['labname']=="PT - INR"][['patientunitstayid','labresultoffset', 'labresult','labname']]
aux = aux[(aux['labresult'] > 0.1) & (aux['labresult'] <= 20)]
aux["labname"] = "quick_score"
aux["labresult"] = (1/aux["labresult"]) * 100
lab_list = pd.concat([lab_list, aux], ignore_index=True)
lab_list.rename(columns={'patientunitstayid':'stayid','labresultoffset':'time','labname':'var','labresult':'value'},inplace=True)
lab_list = lab_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
lab_list.to_csv('lab_list.csv', index=False)
log_str =  'lab &                             & ' + str(len(lab_list['stayid'].unique())) + ' & ' + str(len(lab_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('lab read with', len(lab_list), 'entries.')


"""
4, respiratory Charting
FiO2                       & 42720 & 1897060//
"""
respCh = pd.read_csv(DATA_PATH + 'respiratoryCharting.csv')
respCh = respCh[(respCh['patientunitstayid'].isin(pat['patientunitstayid'])) & (respCh['respchartoffset']<24*60*7+1) & (respCh['respchartoffset']>=0)]
FiO2_list = respCh[respCh['respchartvaluelabel'].isin(['FiO2', 'FIO2 (%)'])]
FiO2_list['respchartvalue'] = pd.to_numeric(FiO2_list['respchartvalue'], errors='coerce')
FiO2_list = FiO2_list.dropna(subset=['respchartvalue'])
FiO2_list = FiO2_list[FiO2_list['respchartvalue'] >=0]
FiO2_list.loc[FiO2_list['respchartvalue'] > 100, 'respchartvalue'] /= 1000
FiO2_list.loc[FiO2_list['respchartvalue'] > 10, 'respchartvalue'] /= 100
FiO2_list.loc[FiO2_list['respchartvalue'] > 1, 'respchartvalue'] /= 10
FiO2_list.rename(columns={'patientunitstayid':'stayid','respchartoffset':'time','respchartvaluelabel':'var','respchartvalue':'value'},inplace=True) 
FiO2_list = FiO2_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
FiO2_list['var'] = 'FiO2' # added 240319_1448
len_fio2 = len(FiO2_list)
FiO2_list = FiO2_list[FiO2_list['value'].between(0.2,1)]

log_str =  'respiratoryCharting &  FiO2                       & ' + str(len(FiO2_list['stayid'].unique())) + ' & ' + str(len(FiO2_list)) + '//'

with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)

FiO2_list.to_csv('respCh_list.csv', index=False)
print('respiratoryCharting read with', len(FiO2_list), 'entries.')
print(log_str, len(FiO2_list)-len_fio2)


"""5, intakeOutput
use only 3: urine, bodyweight, stool 
bodyweight maybe not necessary
2.072.573 entries, mostly urine 1,7M

"""
inOu = pd.read_csv(DATA_PATH  + 'intakeOutput.csv')
inOu = inOu[(inOu['patientunitstayid'].isin(pat['patientunitstayid'])) & (inOu['intakeoutputentryoffset']<24*60*7) & (inOu['intakeoutputentryoffset']>=0)]  # reduce to included data

inOu_list = pd.DataFrame()
for key in ['Urine','Bodyweight (kg)','Stool']:
    aux = inOu[inOu['celllabel']==key][['patientunitstayid','intakeoutputentryoffset', 'celllabel','cellvaluenumeric']]
    print(key, len(aux))
    # aux.rename(columns={key: 'value'}, inplace=True)
    # print(aux)
    if key == 'Urine':
        aux = aux[(aux['cellvaluenumeric']>=0) & (aux['cellvaluenumeric']<=2500)]
    elif key == 'Bodyweight (kg)':
        aux = aux[(aux['cellvaluenumeric']>=0) & (aux['cellvaluenumeric']<=300)]
    elif key == 'Stool':
        aux = aux[(aux['cellvaluenumeric']>=0) & (aux['cellvaluenumeric']<=4000)]
    inOu_list = pd.concat([inOu_list, aux], ignore_index=True)
    log_str =  'inputOutput & ' + key + ' & ' + str(len(aux['patientunitstayid'].unique())) + ' & ' + str(len(aux)) + '//'
    with open('log_vars.csv', 'a') as file:
        print(log_str, file=file)
inOu_list.rename(columns={'patientunitstayid':'stayid','intakeoutputentryoffset':'time','celllabel':'var','cellvaluenumeric':'value'}, inplace=True)
inOu_list = inOu_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
inOu_list.to_csv('inOu_list.csv', index=False)
log_str =  'inputOutput &                             & ' + str(len(inOu_list['stayid'].unique())) + ' & ' + str(len(inOu_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('inOu read with', len(inOu_list), 'entries.')

# 1 min, 49MB, 1.952.898 entries

print('\n' + '='*70)
print('PROCESSING: Dialysis/RRT from intakeOutput')
print('='*70)

# Extract dialysis cases where dialysisTotal is non-zero
# dialysisTotal is NEGATIVE for fluid removal, POSITIVE for fluid administered
dialysis_io = inOu[
    (inOu['dialysistotal'].notna()) & 
    (inOu['dialysistotal'] != 0)
][['patientunitstayid', 'intakeoutputentryoffset', 'dialysistotal']].copy()

if len(dialysis_io) > 0:
    dialysis_io_list = (
        dialysis_io.rename(columns={
            'patientunitstayid': 'stayid',
            'intakeoutputentryoffset': 'time',
        })
        .assign(value=1, var="Dialysis", textvalue="", TABLE="intakeOutput")
    )
    
    dialysis_io_list = dialysis_io_list[['stayid', 'time', 'var', 'value', 'textvalue', 'TABLE']]
    dialysis_io_list.to_csv('dialysis_io_list.csv', index=False)
    
    log_str = f'dialysis_fluid & intakeOutput & {dialysis_io_list["stayid"].nunique()} & {len(dialysis_io_list)} //'
    print(log_str)
    with open('log_vars.csv', 'a') as file:
        print(log_str, file=file)
    
    print(f'Dialysis fluid tracking: {len(dialysis_io_list):,} entries from {dialysis_io_list["stayid"].nunique()} patients')
else:
    print('WARNING: No dialysis fluid data found in intakeOutput!')
    dialysis_io_list = pd.DataFrame(columns=['stayid', 'time', 'var', 'value', 'textvalue', 'TABLE'])
    dialysis_io_list.to_csv('dialysis_io_list.csv', index=False)

print('='*70 + '\n')


# ============================================================================
# RRT/DIALYSIS EXTRACTION from treatment table
# ============================================================================

print('\n' + '='*70)
print('PROCESSING: RRT/Dialysis from treatment table')
print('='*70)

# Load treatment table
treatment = pd.read_csv(DATA_PATH  + 'treatment.csv')
treatment = treatment[
    (treatment['patientunitstayid'].isin(pat['patientunitstayid'])) & 
    (treatment['treatmentoffset'] < 24*60*7) & 
    (treatment['treatmentoffset'] >= 0)
]

# Extract RRT/Dialysis cases
rrt_cases = treatment[
    treatment['treatmentstring'].str.contains(
        'dialysis|hemodialysis|CRRT|continuous renal|hemofiltration|RRT', 
        case=False, 
        na=False
    )
].copy()

if len(rrt_cases) > 0:
    rrt_list = (
        rrt_cases[['patientunitstayid', 'treatmentoffset', 'treatmentstring']]
        .rename(columns={
            'patientunitstayid': 'stayid',
            'treatmentoffset': 'time',
            'treatmentstring': 'textvalue'
        })
        .assign(value=1, var="Dialysis", TABLE="treatment")
    )
    
    rrt_list = rrt_list[['stayid', 'time', 'var', 'value', 'textvalue', 'TABLE']]
    rrt_list.to_csv('rrt_list.csv', index=False)
    
    log_str = f'RRT_Dialysis & treatment & {rrt_list["stayid"].nunique()} & {len(rrt_list)} //'
    print(log_str)
    with open('log_vars.csv', 'a') as file:
        print(log_str, file=file)
    
    print(f'RRT/Dialysis extracted: {len(rrt_list):,} entries from {rrt_list["stayid"].nunique()} patients')
    print(f'\nTop 10 RRT types found:')
    print(rrt_list["textvalue"].value_counts().head(10))
else:
    print('WARNING: No RRT/Dialysis cases found in treatment table!')
    rrt_list = pd.DataFrame(columns=['stayid', 'time', 'var', 'value', 'textvalue', 'TABLE'])
    rrt_list.to_csv('rrt_list.csv', index=False)

print('='*70 + '\n')


"""
6, nurseCharting
get 14 values (GCSx3, HR, RR, O2 Sat, DBP,SBP,MBP, temperature, O2 L/$, Bedside Glucose)
"""

nursCh = pd.read_csv(DATA_PATH + 'nurseCharting.csv')
nursCh = nursCh[(nursCh['patientunitstayid'].isin(pat['patientunitstayid'])) & (nursCh['nursingchartoffset']<24*60*7) & (nursCh['nursingchartoffset']>=0)]
numeric_mask = pd.to_numeric(nursCh['nursingchartvalue'], errors='coerce').notna()
nursCh = nursCh[numeric_mask]
nursCh['nursingchartvalue'] = pd.to_numeric(nursCh['nursingchartvalue'])
# print('Number of patients:',len(pat),'(age and gender and 24h exclusion)')

key_list = [
    ['Glasgow coma score','Eyes', 'GCS eye'],
    ['Glasgow coma score','Motor', 'GCS motor'],
    ['Glasgow coma score','Verbal', 'GCS verbal'],
    ['Heart Rate','Heart Rate','HR'],
    ['Respiratory Rate','Respiratory Rate','RR'],
    ['O2 Saturation','O2 Saturation','O2 Saturation'],
    ['Non-Invasive BP','Non-Invasive BP Diastolic','DBP'],
    ['Non-Invasive BP','Non-Invasive BP Systolic','SBP'],
    ['Non-Invasive BP','Non-Invasive BP Mean','MBP'],
    ['Temperature','Temperature (C)','Temperature'],
    ['Bedside Glucose','Bedside Glucose','Bedside Glucose'],
    ['O2 L/%','O2 L/%','O2 L/%'],
    ["SVO2", "SVO2", "SVO2"],
    ["Invasive", "SVO2", "SVO2"]
    
    # ['O2 Admin Device','O2 Admin Device','O2 Admin Device']
]

nursCh_list = pd.DataFrame()
for key in key_list:
    aux = nursCh[(nursCh['nursingchartcelltypevallabel']==key[0]) & (nursCh['nursingchartcelltypevalname']==key[1])][['patientunitstayid','nursingchartoffset','nursingchartvalue']]
    # print(key, len(aux))
    aux['label'] = key[2]
    if key[2] == 'HR':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=390)]
    elif key[2] == 'RR':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=330)]
    elif key[2] == 'O2 Saturation':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=100)]
    elif key[2] == 'DBP':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=375)]
    elif key[2] == 'SBP':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=375)]
    elif key[2] == 'MBP':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=375)]
    elif key[2] == 'Temperature':
        aux = aux[(aux['nursingchartvalue']>=14.2) & (aux['nursingchartvalue']<=47)]
    elif key[2] == 'Bedside Glucose':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=2200)]
    elif key[2] == 'O2 L/%':
        aux = aux[(aux['nursingchartvalue']>=0) & (aux['nursingchartvalue']<=100)]
    nursCh_list = pd.concat([nursCh_list, aux], ignore_index=True)
    log_str =  'nurseCharting & ' + key[2] + ' & ' + str(len(aux['patientunitstayid'].unique())) + ' & ' + str(len(aux)) + '//'
    with open('log_vars.csv', 'a') as file:
        print(log_str, file=file)
nursCh_list.rename(columns={'patientunitstayid':'stayid','nursingchartoffset':'time','label':'var','nursingchartvalue':'value'},inplace=True)
nursCh_list = nursCh_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
nursCh_list.to_csv('nursCh_list.csv', index=False)
log_str =  'nurseCharting &                             & ' + str(len(nursCh_list['stayid'].unique())) + ' & ' + str(len(nursCh_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('nursCh read with', len(nursCh_list), 'entries.')


"""
7, physicalExam
3 vars (GCS)
325.872 data points, 
"""
physEx = pd.read_csv(DATA_PATH + 'physicalExam.csv')
physEx = physEx[(physEx['patientunitstayid'].isin(pat['patientunitstayid'])) & (physEx['physicalexamoffset']<24*60*7+1) & (physEx['physicalexamoffset']>=0)]
GCS_values = physEx[physEx['physicalexampath'].str.contains('GCS', case=False)]
eye_values = GCS_values[GCS_values['physicalexampath'].str.contains('eye', case=False)]
eye_values.loc[:,'labname'] = 'GCS eye'
motor_values = GCS_values[GCS_values['physicalexampath'].str.contains('eye', case=False)]
motor_values.loc[:,'labname'] = 'GCS motor'
verbal_values = GCS_values[GCS_values['physicalexampath'].str.contains('eye', case=False)]
verbal_values.loc[:,'labname'] = 'GCS verbal'
physEx_list = pd.concat([eye_values,motor_values,verbal_values], ignore_index=True)
physEx_list = physEx_list[['patientunitstayid','physicalexamoffset','physicalexamvalue', 'labname']]
physEx_list.rename(columns={'patientunitstayid':'stayid','physicalexamoffset':'time','labname':'var','physicalexamvalue':'value'},inplace=True)
physEx_list = physEx_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
physEx_list.to_csv('physEx_list.csv', index=False)
log_str =  'nurseCharting &                             & ' + str(len(physEx_list['stayid'].unique())) + ' & ' + str(len(physEx_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('physExamination read with', len(physEx_list), 'entries.')

""" 
8, infusionDrug
36 variables, thereby
4 SOFA relevant drugs in 10 vars,
12 further drugs in 26 vars
    Amio_list, Fentanyl_dose1, Fentanyl_dose2, Fentanyl_dose3, Furosemide_list, 
    Heparin_dose1, Heparin_dose2, Heparin_dose3, Heparin_dose4, 
    Insulin_dose1, Insulin_dose2, Insulin_dose3, Insulin_dose4,
    Midazolam_dose1, Midazolam_dose2, Milrinone_dose1, Milrinone_dose2,
    Nitrogly_list, Nitrogly_list2, Nitroprus, Pantoprazole_list, 
    Propofol_dose1, Propofol_dose2, Propofol_dose3,
    Vasopressin_dose1, Vasopressin_dose2, Vasopressin_dose3])
2.352.542 data points, available 3.230.649
"""

infusionDrug = pd.read_csv(DATA_PATH + 'infusionDrug.csv')
infusionDrug = infusionDrug[(infusionDrug['patientunitstayid'].isin(pat['patientunitstayid'])) & (infusionDrug['infusionoffset']<24*60*7) & (infusionDrug['infusionoffset']>=0)]
infusionDrug['drugrate'] = pd.to_numeric(infusionDrug['drugrate'], errors='coerce')

def normalize_row(value, weight):
    factor = 1000 / 60
    if pd.isna(weight):
        weight = 80
    return value * factor / weight

def estimate_weight(weight1, weight2, weight3):
    if not(pd.isna(weight1)) and 20 <= weight1 <= 635:
        return weight1
    if not(pd.isna(weight2)) and 20 <= weight2 <= 635:
        return weight2
    if not(pd.isna(weight3)) and 20 <= weight3 <= 635:
        return weight3
    return 80


Dobu_ratio = infusionDrug[(infusionDrug['drugname']=='Dobutamine (mcg/kg/min)')][['patientunitstayid','infusionoffset','drugrate']]
Dobu_ratio.rename(columns={'drugrate':'value'}, inplace=True)
Dobu_ratio['variable'] = 'Dobutamine ratio'
print('Dobu_ratio', len(Dobu_ratio['patientunitstayid'].unique()), len(Dobu_ratio))

Dobu_dose = infusionDrug[(infusionDrug['drugname']=='Dobutamine (ml/hr)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))]
Dobu_dose = pd.merge(Dobu_dose[['patientunitstayid','infusionoffset','drugname','drugrate', 'patientweight']], pat[['patientunitstayid','admissionweight', 'dischargeweight']])
Dobu_dose["weight"] = Dobu_dose.apply(lambda row: estimate_weight(row['patientweight'], row['admissionweight'], row['dischargeweight']),axis=1)
Dobu_dose.rename(columns={'drugrate':'value'}, inplace=True)
Dobu_dose['value'] = Dobu_dose.apply(lambda row: normalize_row(row['value'], row['weight']),axis=1)
Dobu_dose['variable'] = 'Dobutamine ratio'
Dobu_dose = Dobu_dose[['patientunitstayid','infusionoffset','variable','value']]
Dobu_ratio = pd.concat([Dobu_ratio, Dobu_dose])
print('Dobu_dose', len(Dobu_dose['patientunitstayid'].unique()), len(Dobu_dose))
#print('   People with Dobu', len(Dobu_dose['patientunitstayid'].append(Dobu_ratio['patientunitstayid']).unique()), len(Dobu_dose['patientunitstayid'].unique())+len(Dobu_ratio['patientunitstayid'].unique()))


Dopa_ratio = infusionDrug[(infusionDrug['drugname']=='Dopamine (mcg/kg/min)')][['patientunitstayid','infusionoffset','drugrate']]
Dopa_ratio.rename(columns={'drugrate':'value'}, inplace=True)
Dopa_ratio['variable'] = 'Dopamine ratio'
print('Dopa_ratio', len(Dopa_ratio['patientunitstayid'].unique()), len(Dopa_ratio))

Dopa_dose = infusionDrug[(infusionDrug['drugname']=='Dopamine (ml/hr)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))]
Dopa_dose = pd.merge(Dopa_dose[['patientunitstayid','infusionoffset','drugname','drugrate', 'patientweight']], pat[['patientunitstayid','admissionweight', 'dischargeweight']])
Dopa_dose["weight"] = Dopa_dose.apply(lambda row: estimate_weight(row['patientweight'], row['admissionweight'], row['dischargeweight']),axis=1)
Dopa_dose.rename(columns={'drugrate':'value'}, inplace=True)
Dopa_dose['value'] = Dopa_dose.apply(lambda row: normalize_row(row['value'], row['weight']),axis=1)
Dopa_dose['variable'] = 'Dopamine ratio'
Dopa_dose = Dopa_dose[['patientunitstayid','infusionoffset','variable','value']]
Dopa_ratio = pd.concat([Dopa_ratio, Dopa_dose])
print('Dopa_dose', len(Dopa_dose['patientunitstayid'].unique()), len(Dopa_dose))
#print('   People with Dopa', len(Dopa_dose['patientunitstayid'].append(Dopa_ratio['patientunitstayid']).unique()), len(Dopa_dose['patientunitstayid'].unique())+len(Dopa_ratio['patientunitstayid'].unique()))


Epi_ratio = infusionDrug[(infusionDrug['drugname']=='Epinephrine (mcg/min)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))]
Epi_ratio = pd.merge(Epi_ratio[['patientunitstayid','infusionoffset','drugname','drugrate', 'patientweight']], pat[['patientunitstayid','admissionweight', 'dischargeweight']])
Epi_ratio["weight"] = Epi_ratio.apply(lambda row: estimate_weight(row['patientweight'], row['admissionweight'], row['dischargeweight']),axis=1)
Epi_ratio.rename(columns={'drugrate':'value'}, inplace=True)
Epi_ratio['value'] = Epi_ratio['value'] / Epi_ratio['weight'].fillna(80)
Epi_ratio['variable'] = 'Epinephrine ratio'
Epi_ratio = Epi_ratio[['patientunitstayid','infusionoffset','variable','value']]
print('Epi_ratio', len(Epi_ratio['patientunitstayid'].unique()), len(Epi_ratio))

Epi_dose = infusionDrug[(infusionDrug['drugname']=='Epinephrine (ml/hr)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))]
Epi_dose = pd.merge(Epi_dose[['patientunitstayid','infusionoffset','drugname','drugrate', 'patientweight']], pat[['patientunitstayid','admissionweight', 'dischargeweight']])
Epi_dose["weight"] = Epi_dose.apply(lambda row: estimate_weight(row['patientweight'], row['admissionweight'], row['dischargeweight']),axis=1)
Epi_dose.rename(columns={'drugrate':'value'}, inplace=True)
Epi_dose['value'] = Epi_dose.apply(lambda row: normalize_row(row['value'], row['weight']),axis=1)
Epi_dose['variable'] = 'Epinephrine ratio'
Epi_dose = Epi_dose[['patientunitstayid','infusionoffset','variable','value']]
Epi_ratio = pd.concat([Epi_ratio, Epi_dose])
print('Epi_dose', len(Epi_dose['patientunitstayid'].unique()), len(Epi_dose))
#print('   People with Epinephrine', len(Epi_dose['patientunitstayid'].append(Epi_ratio['patientunitstayid']).unique()), len(Epi_dose['patientunitstayid'].unique())+len(Epi_ratio['patientunitstayid'].unique()))


Nor_mcgmin = infusionDrug[(infusionDrug['drugname']=='Norepinephrine (mcg/min)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))]
Nor_mcgmin = pd.merge(Nor_mcgmin[['patientunitstayid','infusionoffset','drugname','drugrate', 'patientweight']], pat[['patientunitstayid','admissionweight', 'dischargeweight']])#.describe()
Nor_mcgmin["weight"] = Nor_mcgmin.apply(lambda row: estimate_weight(row['patientweight'], row['admissionweight'], row['dischargeweight']),axis=1) 
Nor_mcgmin['value'] = Nor_mcgmin['drugrate'] / Nor_mcgmin['weight'].fillna(80)
Nor_mcgmin['variable'] = 'Norepinephrine ratio'
Nor_mcgmin = Nor_mcgmin[['patientunitstayid','infusionoffset', 'variable','value']]

Nor_mcgkgmin = infusionDrug[(infusionDrug['drugname']=='Norepinephrine (mcg/kg/min)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))][['patientunitstayid','infusionoffset','drugrate']]
Nor_mcgkgmin.rename(columns={'drugrate':'value'}, inplace=True)
Nor_mcgkgmin['variable'] = 'Norepinephrine ratio'
Nor_mcgkgmin = Nor_mcgkgmin[['patientunitstayid','infusionoffset','variable','value']]

Norepi_ratio = pd.concat([Nor_mcgmin, Nor_mcgkgmin])
print('Norepi_ratio', len(Norepi_ratio['patientunitstayid'].unique()), len(Norepi_ratio))

Norepi_dose2 = infusionDrug[(infusionDrug['drugname']=='Norepinephrine (ml/hr)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))]
Norepi_dose2 = pd.merge(Norepi_dose2[['patientunitstayid','infusionoffset','drugname','drugrate', 'patientweight']], pat[['patientunitstayid','admissionweight', 'dischargeweight']])
Norepi_dose2["weight"] = Norepi_dose2.apply(lambda row: estimate_weight(row['patientweight'], row['admissionweight'], row['dischargeweight']),axis=1) 
Norepi_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Norepi_dose2['value'] = Norepi_dose2.apply(lambda row: normalize_row(row['value'], row['patientweight']),axis=1)
Norepi_dose2['variable'] = 'Norepinephrine ratio'
Norepi_dose2 = Norepi_dose2[['patientunitstayid','infusionoffset','variable','value']]
print('Norepi_dose2', len(Norepi_dose2['patientunitstayid'].unique()), len(Norepi_dose2))


Norepi_dose3 = infusionDrug[(infusionDrug['drugname']=='norepinephrine Volume (ml) (ml/hr)') & (infusionDrug['patientunitstayid'].isin(pat['patientunitstayid']))]
Norepi_dose3 = pd.merge(Norepi_dose3[['patientunitstayid','infusionoffset','drugname','drugrate', 'patientweight']], pat[['patientunitstayid','admissionweight', 'dischargeweight']])
Norepi_dose3["weight"] = Norepi_dose3.apply(lambda row: estimate_weight(row['patientweight'], row['admissionweight'], row['dischargeweight']),axis=1) 
Norepi_dose3.rename(columns={'drugrate':'value'}, inplace=True)
Norepi_dose3['value'] = Norepi_dose3.apply(lambda row: normalize_row(row['value'], row['patientweight']),axis=1)
Norepi_dose3['variable'] = 'Norepinephrine ratio'
Norepi_dose3 = Norepi_dose3[['patientunitstayid','infusionoffset','variable','value']]
print('Norepi_dose3', len(Norepi_dose3['patientunitstayid'].unique()), len(Norepi_dose3))


Norepi_ratio = pd.concat([Norepi_ratio, Norepi_dose2, Norepi_dose3])


Amio_list = pd.DataFrame()
aux = infusionDrug[infusionDrug['drugname'].isin(['Amiodarone ()','Amiodarone (ml/hr)'])][['patientunitstayid','infusionoffset','drugrate']]
aux.rename(columns={'drugrate':'value'}, inplace=True)
Amio_list = pd.concat([Amio_list, aux], ignore_index=True)
aux = infusionDrug[(infusionDrug['drugname'].isin(['Amiodarone (mg/min)'])) & (infusionDrug['infusionrate']>-0.1)][['patientunitstayid','infusionoffset','infusionrate']]
aux.rename(columns={'infusionrate':'value'}, inplace=True)
Amio_list = pd.concat([Amio_list, aux], ignore_index=True)
Amio_list['variable'] = 'Amiodarone'
# Amio_list 
print('Amionide', len(Amio_list['patientunitstayid'].unique()),len(Amio_list))


Fentanyl_dose1 = infusionDrug[(infusionDrug['drugname']=='Fentanyl ()')][['patientunitstayid','infusionoffset','drugrate']]
Fentanyl_dose1.rename(columns={'drugrate':'value'}, inplace=True)
Fentanyl_dose1['variable'] = 'Fentanyl 1'
print('Fentanyl_dose1', len(Fentanyl_dose1['patientunitstayid'].unique()), len(Fentanyl_dose1))

Fentanyl_dose2 = infusionDrug[(infusionDrug['drugname']=='Fentanyl (mcg/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Fentanyl_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Fentanyl_dose2['variable'] = 'Fentanyl 2'
print('Fentanyl_dose2', len(Fentanyl_dose2['patientunitstayid'].unique()), len(Fentanyl_dose2))

Fentanyl_dose3 = infusionDrug[(infusionDrug['drugname']=='Fentanyl (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Fentanyl_dose3.rename(columns={'drugrate':'value'}, inplace=True)
Fentanyl_dose3['variable'] = 'Fentanyl 3'
print('Fentanyl_dose3', len(Fentanyl_dose3['patientunitstayid'].unique()), len(Fentanyl_dose3))

all_Fentanyl = pd.concat([Fentanyl_dose1,Fentanyl_dose2,Fentanyl_dose3])
print('   People with Fentanyl', len(all_Fentanyl['patientunitstayid'].unique()), len(all_Fentanyl))


Furosemide_list = pd.DataFrame()
Furosemide_list = infusionDrug[infusionDrug['drugname'].isin(['Furosemide (mg/hr)','Furosemide (ml/hr)'])][['patientunitstayid','infusionoffset','drugrate']]
Furosemide_list.rename(columns={'drugrate':'value'}, inplace=True)
Furosemide_list['variable'] = 'Furosemide'
print('Furosemide', len(Furosemide_list['patientunitstayid'].unique()),len(Furosemide_list))


Heparin_dose1 = infusionDrug[(infusionDrug['drugname']=='Heparin ()')][['patientunitstayid','infusionoffset','drugrate']]
Heparin_dose1.rename(columns={'drugrate':'value'}, inplace=True)
Heparin_dose1['variable'] = 'Heparin 1'
print('Heparin_dose1', len(Heparin_dose1['patientunitstayid'].unique()), len(Heparin_dose1))

Heparin_dose2 = infusionDrug[(infusionDrug['drugname']=='Heparin (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Heparin_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Heparin_dose2['variable'] = 'Heparin 2'
print('Heparin_dose2', len(Heparin_dose2['patientunitstayid'].unique()), len(Heparin_dose2))

Heparin_dose3 = infusionDrug[(infusionDrug['drugname']=='Heparin (units/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Heparin_dose3.rename(columns={'drugrate':'value'}, inplace=True)
Heparin_dose3['variable'] = 'Heparin 3'
print('Heparin_dose3', len(Heparin_dose3['patientunitstayid'].unique()), len(Heparin_dose3))

vol_hep = ['Volume (ml) Heparin-heparin 25,000 units in dextrose 500 mL infusion (ml/hr)',
    'Volume (ml) Heparin-heparin 25,000 units in 0.45 % sodium chloride 500 mL infusion (ml/hr)']
Heparin_dose4 = infusionDrug[(infusionDrug['drugname'].isin(vol_hep))][['patientunitstayid','infusionoffset','drugrate']]
Heparin_dose4.rename(columns={'drugrate':'value'}, inplace=True)
Heparin_dose4['variable'] = 'Heparin vol'
print('Heparin_dose4', len(Heparin_dose4['patientunitstayid'].unique()), len(Heparin_dose4))

all_Heparin = pd.concat([Heparin_dose1,Heparin_dose2, Heparin_dose3, Heparin_dose4])
print('   People with Heparin', len(all_Heparin['patientunitstayid'].unique()), len(all_Heparin))


Insulin_dose1 = infusionDrug[(infusionDrug['drugname']=='Insulin ()')][['patientunitstayid','infusionoffset','drugrate']]
Insulin_dose1.rename(columns={'drugrate':'value'}, inplace=True)
Insulin_dose1['variable'] = 'Insulin 1'
print('Insulin_dose1', len(Insulin_dose1['patientunitstayid'].unique()), len(Insulin_dose1))

Insulin_dose2 = infusionDrug[(infusionDrug['drugname']=='Insulin (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Insulin_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Insulin_dose2['variable'] = 'Insulin 2'
print('Insulin_dose2', len(Insulin_dose2['patientunitstayid'].unique()), len(Insulin_dose2))

Insulin_dose3 = infusionDrug[(infusionDrug['drugname']=='Insulin (units/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Insulin_dose3.rename(columns={'drugrate':'value'}, inplace=True)
Insulin_dose3['variable'] = 'Insulin 3'
print('Insulin_dose3', len(Insulin_dose3['patientunitstayid'].unique()), len(Insulin_dose3))

Insulin_dose4 = infusionDrug[(infusionDrug['drugname']=='Insulin 250 Units Sodium Chloride 0.9% 250 ml (units/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Insulin_dose4.rename(columns={'drugrate':'value'}, inplace=True)
Insulin_dose4['variable'] = 'Insulin 4'
print('Insulin_dose3', len(Insulin_dose4['patientunitstayid'].unique()), len(Insulin_dose4))

all_Insulin = pd.concat([Insulin_dose1,Insulin_dose2, Insulin_dose3, Insulin_dose4])
print('   People with Insulin', len(all_Insulin['patientunitstayid'].unique()), len(all_Insulin))


Midazolam_dose1 = infusionDrug[(infusionDrug['drugname']=='Midazolam (mg/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Midazolam_dose1.rename(columns={'drugrate':'value'}, inplace=True)
Midazolam_dose1['variable'] = 'Midazolam 1'
print('Midazolam_dose1', len(Midazolam_dose1['patientunitstayid'].unique()), len(Midazolam_dose1))

Midazolam_dose2 = infusionDrug[(infusionDrug['drugname']=='Midazolam (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Midazolam_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Midazolam_dose2['variable'] = 'Midazolam 2'
print('Midazolam_dose2', len(Midazolam_dose2['patientunitstayid'].unique()), len(Midazolam_dose2))

all_Midazolam = pd.concat([Midazolam_dose1,Midazolam_dose2])
print('   People with Midazolam', len(all_Midazolam['patientunitstayid'].unique()), len(all_Midazolam))

Milrinone_dose1 = infusionDrug[(infusionDrug['drugname']=='Milrinone (mcg/kg/min)')][['patientunitstayid','infusionoffset','drugrate']]
Milrinone_dose1.rename(columns={'drugrate':'value'}, inplace=True)
Milrinone_dose1['variable'] = 'Milrinone'
print('Milrinone_dose1', len(Milrinone_dose1['patientunitstayid'].unique()), len(Milrinone_dose1))

Milrinone_dose2 = infusionDrug[(infusionDrug['drugname']=='Milrinone (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Milrinone_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Milrinone_dose2['variable'] = 'Milrinone'
print('Milrinone_dose2', len(Milrinone_dose2['patientunitstayid'].unique()), len(Milrinone_dose2))

Milrinone = pd.concat([Milrinone_dose1,Milrinone_dose2])
Nitrogly_list = pd.DataFrame()
Nitrogly_list = infusionDrug[infusionDrug['drugname'].isin(['NitroGLYCERIN IVF Infused (ml/hr)','Nitroglycerin (ml/hr)'])][['patientunitstayid','infusionoffset','drugrate']]
Nitrogly_list.rename(columns={'drugrate':'value'}, inplace=True)
Nitrogly_list['variable'] = 'Nitroglycerin 1'
print('Nitrogly', len(Nitrogly_list['patientunitstayid'].unique()),len(Nitrogly_list))

Nitrogly_list2 = pd.DataFrame()
Nitrogly_list2 = infusionDrug[infusionDrug['drugname']=='Nitroglycerin (mcg/min)'][['patientunitstayid','infusionoffset','drugrate']]
Nitrogly_list2.rename(columns={'drugrate':'value'}, inplace=True)
Nitrogly_list2['variable'] = 'Nitroglycerin 2'
print('Nitrogly list 2', len(Nitrogly_list2['patientunitstayid'].unique()),len(Nitrogly_list2))

all_Nitrogly = pd.concat([Nitrogly_list,Nitrogly_list2])
print('   People with Nitrogly', len(all_Nitrogly['patientunitstayid'].unique()), len(all_Nitrogly))


Nitroprus = infusionDrug[(infusionDrug['drugname']=='Nitroprusside (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Nitroprus.rename(columns={'drugrate':'value'}, inplace=True)
Nitroprus['variable'] = 'Nitroprusside'
# Nitroprus 
print('Nitroprusside', len(Nitroprus['patientunitstayid'].unique()), len(Nitroprus))


Pantoprazole_list = pd.DataFrame()
aux = infusionDrug[(infusionDrug['drugname'].isin(['Pantoprazole (mg/hr)'])) & (infusionDrug['infusionrate']>-0.1)][['patientunitstayid','infusionoffset','infusionrate']]
aux.rename(columns={'infusionrate':'value'}, inplace=True)
Pantoprazole_list = pd.concat([Pantoprazole_list, aux], ignore_index=True)
aux = infusionDrug[infusionDrug['drugname']=='Pantoprazole (ml/hr)'][['patientunitstayid','infusionoffset','drugrate']]
aux.rename(columns={'drugrate':'value'}, inplace=True)
Pantoprazole_list = pd.concat([Pantoprazole_list, aux], ignore_index=True)
Pantoprazole_list['variable'] = 'Pantoprazole'
# Pantoprazole_list 
print('Pantoprazole', len(Pantoprazole_list['patientunitstayid'].unique()),len(Pantoprazole_list))

Propofol_dose1 = infusionDrug[(infusionDrug['drugname']=='Propofol ()')][['patientunitstayid','infusionoffset','drugrate']]
Propofol_dose1.rename(columns={'drugrate':'value'}, inplace=True)
Propofol_dose1['variable'] = 'Propofol 1'
print('Propofol_dose1', len(Propofol_dose1['patientunitstayid'].unique()), len(Propofol_dose1))

Propofol_dose2 = infusionDrug[(infusionDrug['drugname']=='Propofol (mcg/kg/min)')][['patientunitstayid','infusionoffset','drugrate']]
Propofol_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Propofol_dose2['variable'] = 'Propofol 2'
print('Propofol_dose2', len(Propofol_dose2['patientunitstayid'].unique()), len(Propofol_dose2))

Propofol_dose3 = infusionDrug[(infusionDrug['drugname']=='Propofol (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Propofol_dose3.rename(columns={'drugrate':'value'}, inplace=True)
Propofol_dose3['variable'] = 'Propofol 3'
print('Propofol_dose3', len(Propofol_dose3['patientunitstayid'].unique()), len(Propofol_dose3))

all_Propofol = pd.concat([Propofol_dose1,Propofol_dose2,Propofol_dose3])
print('   People with Propofol', len(all_Propofol['patientunitstayid'].unique()), len(all_Propofol))


Vasopressin_dose1 = infusionDrug[(infusionDrug['drugname']=='Vasopressin ()')][['patientunitstayid','infusionoffset','drugrate']]
Vasopressin_dose1.rename(columns={'drugrate':'value'}, inplace=True)
Vasopressin_dose1['variable'] = 'Vasopressin'
print('Vasopressin_dose1', len(Vasopressin_dose1['patientunitstayid'].unique()), len(Vasopressin_dose1))

Vasopressin_dose2 = infusionDrug[(infusionDrug['drugname']=='Vasopressin (ml/hr)')][['patientunitstayid','infusionoffset','drugrate']]
Vasopressin_dose2.rename(columns={'drugrate':'value'}, inplace=True)
Vasopressin_dose2['variable'] = 'Vasopressin'
print('Vasopressin_dose2', len(Vasopressin_dose2['patientunitstayid'].unique()), len(Vasopressin_dose2))

Vasopressin_dose3 = infusionDrug[(infusionDrug['drugname']=='Vasopressin (units/min)')][['patientunitstayid','infusionoffset','drugrate']]
Vasopressin_dose3.rename(columns={'drugrate':'value'}, inplace=True)
Vasopressin_dose3['variable'] = 'Vasopressin'
print('Vasopressin_dose3', len(Vasopressin_dose3['patientunitstayid'].unique()), len(Vasopressin_dose3))

Vasopressin = pd.concat([Vasopressin_dose1,Vasopressin_dose2,Vasopressin_dose3])



infD_list = pd.concat([Dobu_ratio, Dopa_ratio, 
    Epi_ratio, Norepi_ratio, 
    Amio_list, Fentanyl_dose1, Fentanyl_dose2, Fentanyl_dose3, Furosemide_list, 
    Heparin_dose1, Heparin_dose2, Heparin_dose3, Heparin_dose4, 
    Insulin_dose1, Insulin_dose2, Insulin_dose3, Insulin_dose4,
    Midazolam_dose1, Midazolam_dose2, Milrinone,
    Nitrogly_list, Nitrogly_list2, Nitroprus, Pantoprazole_list, 
    Propofol_dose1, Propofol_dose2, Propofol_dose3,
    Vasopressin])
                       
infD_list.rename(columns={'patientunitstayid':'stayid','infusionoffset':'time','variable':'var'},inplace=True)
infD_list = infD_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")
    
numeric_mask = pd.to_numeric(infD_list['value'], errors='coerce').notna()
infD_list = infD_list[numeric_mask]

infD_list['var'] = "d " + infD_list['var'].astype(str)

infD_list.to_csv('infD_list.csv', index=False)
    
log_str =  'infusionDrug &                             & ' + str(len(infD_list['stayid'].unique())) + ' & ' + str(len(infD_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('infD read with', len(infD_list), 'entries.')
infD_list.groupby('var').count()

"""
9, patient
'gender', 'age','admissionheight','hospitaladmittime24', 'admissionweight', 
'hospitaldischargeyear', 'unitvisitnumber','patienthealthsystemstayid', 'hospitaladmitoffset'
time is always 0, value sometimes either 0 or 1. 
only one value per patient
774.199 data points and 17 vars (8 ICU types)
"""

pat_list = pd.DataFrame()
for key in ['gender', 'age','admissionheight','hospitaladmittime24', 'admissionweight', 'hospitaldischargeyear', 
            'unitvisitnumber','patienthealthsystemstayid', 'hospitaladmitoffset']:
    aux = pat[['patientunitstayid', key]].copy()
    if key == 'gender':
        aux['gender'] = np.where(pat['gender'] == 'Male', 1, 0)
    aux['var'] = "s " + key.capitalize()
    aux.rename(columns={key: 'value','patientunitstayid':'stayid'}, inplace=True)
    if key == 'hospitaladmittime24':
        aux['value'] = aux['value'].apply(lambda x: (int(x[0:2]) * 60 +  int(x[3:5]))/60)
    pat_list = pd.concat([pat_list, aux], ignore_index=True)
pat_list['time'] = 0

pat_list = pat_list[['stayid','time','var','value']].assign(textvalue="", TABLE="Measurement")

list_unittype = pat[['patientunitstayid','unittype']].copy()
list_unittype[['value', 'time']] = 1, 0
list_unittype.rename(columns={'patientunitstayid':'stayid', 'unittype':'var'}, inplace=True)
list_unittype['var'] = "i " + list_unittype['var'].astype(str)

pat_list = pd.concat([pat_list, list_unittype])
numeric_mask = pd.to_numeric(pat_list['value'], errors='coerce').notna()
# print(pat_list[~numeric_mask].groupby('var').count())
pat_list = pat_list[numeric_mask]

pat_list.to_csv('pat_list.csv', index=False)
log_str =  'pat&                             & ' + str(len(pat_list['stayid'].unique())) + ' & ' + str(len(pat_list)) + '//'
with open('log_vars.csv', 'a') as file:
    print(log_str, file=file)
print('pat read with', len(pat_list), 'entries and', len(pat_list['var'].unique()), 'vars (8 ICU types).')  # 621632 (unfiltered)
pat_list.groupby('var').count().reset_index()


vitalP_list = pd.read_csv(DATA_PATH  +'vitalP_list.csv')
print('vitalP read')
vitalA_list = pd.read_csv(DATA_PATH + 'vitalA_list.csv')
print('vitalA read')
lab_list = pd.read_csv(DATA_PATH + 'lab_list.csv')
rC_list = pd.read_csv(DATA_PATH + 'respCh_list.csv')
inOu_list = pd.read_csv(DATA_PATH + 'inOu_list.csv')
nursCh_list = pd.read_csv(DATA_PATH + 'nursCh_list.csv')
print('lab, rC, inOu, nursCh read')
pE_list = pd.read_csv(DATA_PATH + 'physEx_list.csv')
infD_list = pd.read_csv(DATA_PATH + 'infD_list.csv')
pat_list = pd.read_csv(DATA_PATH + 'pat_list.csv')
print('physEx, infD, pat read -- all read')
stroke_volume_list = pd.read_csv(DATA_PATH + 'stroke_volume_list.csv')
print('stroke_volume read')

dialysis_io_list = pd.read_csv(DATA_PATH + 'dialysis_io_list.csv')
print('dialysis_io read')
rrt_list = pd.read_csv(DATA_PATH + 'rrt_list.csv')
print('rrt read')

# create patient index (from 0 to 77704)
pat_index = pat_list['stayid'].sort_values().unique()
pat_index = pd.DataFrame(pat_index).reset_index()
pat_index.rename(columns={'index':'id', 0:'stayid'}, inplace=True)
pat_index.to_csv('pat_index.csv', index=False)
print(pat_index)

# bring data to three subsets, otherwise kernel crashes
one_3 = pat_index['stayid'].loc[len(pat_index)//3]
two_3 = pat_index['stayid'].loc[(2*len(pat_index))//3]

vitalP_list1 = vitalP_list[vitalP_list['stayid']<one_3]
vitalP_list2 = vitalP_list[(vitalP_list['stayid']>=one_3) & (vitalP_list['stayid']<two_3)]
vitalP_list3 = vitalP_list[vitalP_list['stayid']>=two_3]
vitalA_list1 = vitalA_list[vitalA_list['stayid']<one_3]
vitalA_list2 = vitalA_list[(vitalA_list['stayid']>=one_3) & (vitalA_list['stayid']<two_3)]
vitalA_list3 = vitalA_list[vitalA_list['stayid']>=two_3]
lab_list1 = lab_list[lab_list['stayid']<one_3]
lab_list2 = lab_list[(lab_list['stayid']>=one_3) & (lab_list['stayid']<two_3)]
lab_list3 = lab_list[lab_list['stayid']>=two_3]
rC_list1 = rC_list[rC_list['stayid']<one_3]
rC_list2 = rC_list[(rC_list['stayid']>=one_3) & (rC_list['stayid']<two_3)]
rC_list3 = rC_list[rC_list['stayid']>=two_3]
inOu_list1 = inOu_list[inOu_list['stayid']<one_3]
inOu_list2 = inOu_list[(inOu_list['stayid']>=one_3) & (inOu_list['stayid']<two_3)]
inOu_list3 = inOu_list[inOu_list['stayid']>=two_3]
nursCh_list1 = nursCh_list[nursCh_list['stayid']<one_3]
nursCh_list2 = nursCh_list[(nursCh_list['stayid']>=one_3) & (nursCh_list['stayid']<two_3)]
nursCh_list3 = nursCh_list[nursCh_list['stayid']>=two_3]
pE_list1 = pE_list[pE_list['stayid']<one_3]
pE_list2 = pE_list[(pE_list['stayid']>=one_3) & (pE_list['stayid']<two_3)]
pE_list3 = pE_list[pE_list['stayid']>=two_3]
infD_list1 = infD_list[infD_list['stayid']<one_3]
infD_list2 = infD_list[(infD_list['stayid']>=one_3) & (infD_list['stayid']<two_3)]
infD_list3 = infD_list[infD_list['stayid']>=two_3]
pat_list1 = pat_list[pat_list['stayid']<one_3]
pat_list2 = pat_list[(pat_list['stayid']>=one_3) & (pat_list['stayid']<two_3)]
pat_list3 = pat_list[pat_list['stayid']>=two_3]
AB_cases1 = AB_cases[AB_cases['stayid']<one_3]
AB_cases2 = AB_cases[(AB_cases['stayid']>=one_3) & (AB_cases['stayid']<two_3)]
AB_cases3 = AB_cases[AB_cases['stayid']>=two_3]

dialysis_io_list1 = dialysis_io_list[dialysis_io_list['stayid']<one_3]
dialysis_io_list2 = dialysis_io_list[(dialysis_io_list['stayid']>=one_3) & (dialysis_io_list['stayid']<two_3)]
dialysis_io_list3 = dialysis_io_list[dialysis_io_list['stayid']>=two_3]

rrt_list1 = rrt_list[rrt_list['stayid']<one_3]
rrt_list2 = rrt_list[(rrt_list['stayid']>=one_3) & (rrt_list['stayid']<two_3)]
rrt_list3 = rrt_list[rrt_list['stayid']>=two_3]


microlab1 = microlab[microlab['stayid']<one_3]
microlab2 = microlab[(microlab['stayid']>=one_3) & (microlab['stayid']<two_3)]
microlab3 = microlab[microlab['stayid']>=two_3]


notes1 = notes[notes['stayid']<one_3]
notes2 = notes[(notes['stayid']>=one_3) & (notes['stayid']<two_3)]
notes3 = notes[notes['stayid']>=two_3]


diagnoses1 = diagnoses[diagnoses['stayid']<one_3]
diagnoses2 = diagnoses[diagnoses['stayid']>=one_3]
diagnoses2 = diagnoses2[diagnoses2['stayid']<two_3]
diagnoses3 = diagnoses[diagnoses['stayid']>=two_3]

respiratorycare1 = respiratorycare[respiratorycare['stayid']<one_3]
respiratorycare2 = respiratorycare[respiratorycare['stayid']>=one_3]
respiratorycare2 = respiratorycare2[respiratorycare2['stayid']<two_3]
respiratorycare3 = respiratorycare[respiratorycare['stayid'] >= two_3]

stroke_volume_list1 = stroke_volume_list[stroke_volume_list['stayid']<one_3]
stroke_volume_list2 = stroke_volume_list[(stroke_volume_list['stayid']>=one_3) & (stroke_volume_list['stayid']<two_3)]
stroke_volume_list3 = stroke_volume_list[stroke_volume_list['stayid']>=two_3]

# concatenate data to one dataframe
all_data_1 = pd.concat([vitalP_list1,vitalA_list1,lab_list1,inOu_list1, nursCh_list1, infD_list1, pat_list1, rC_list1, pE_list1, AB_cases1, microlab1, notes1, diagnoses1, stroke_volume_list1, dialysis_io_list1, rrt_list1, respiratorycare1])
all_data_2 = pd.concat([vitalP_list2,vitalA_list2,lab_list2,inOu_list2, nursCh_list2, infD_list2, pat_list2, rC_list2, pE_list2, AB_cases2, microlab2, notes2, diagnoses2, stroke_volume_list2, dialysis_io_list2, rrt_list2, respiratorycare2])
all_data_3 = pd.concat([vitalP_list3,vitalA_list3,lab_list3,inOu_list3, nursCh_list3, infD_list3, pat_list3, rC_list3, pE_list3, AB_cases3, microlab3, notes3, diagnoses3, stroke_volume_list3, dialysis_io_list3, rrt_list3, respiratorycare3])

all_data_1['id'] = all_data_1['stayid'].map(pat_index.set_index('stayid')['id'])
all_data_2['id'] = all_data_2['stayid'].map(pat_index.set_index('stayid')['id'])
all_data_3['id'] = all_data_3['stayid'].map(pat_index.set_index('stayid')['id'])

all_data_1 = all_data_1[['id','time','var','value', "textvalue", "TABLE"]]
all_data_1.sort_values(by=['id', 'time'], inplace=True)
print('all_data points 1', len(all_data_1))
all_data_2 = all_data_2[['id','time','var','value', "textvalue", "TABLE"]]
all_data_2.sort_values(by=['id', 'time'], inplace=True)
print('all_data points 2', len(all_data_2))
all_data_3 = all_data_3[['id','time','var','value', "textvalue", "TABLE"]]
all_data_3.sort_values(by=['id', 'time'], inplace=True)
print('all_data points 3', len(all_data_3))

all_data_no_duplicates_1 = all_data_1.drop_duplicates()  # 141061593/146413757
print('all data points 1 (without duplicates)', len(all_data_no_duplicates_1))
all_data_no_duplicates_2 = all_data_2.drop_duplicates()  # 131291032/136477010
print('all data points 2 (without duplicates)', len(all_data_no_duplicates_2))
all_data_no_duplicates_3 = all_data_3.drop_duplicates()  # 145305237/150750457
print('all data points 3 (without duplicates)', len(all_data_no_duplicates_3))


S = len(pat_index)
bp1, bp2 = int(0.64*S), int(0.8*S)
train_ind = pat_index['id'][:bp1]
valid_ind = pat_index['id'][bp1:bp2]
test_ind = pat_index['id'][bp2:]

all_data_1['time'] = all_data_1['time']/60
all_data_2['time'] = all_data_2['time']/60
all_data_3['time'] = all_data_3['time']/60

ts = pd.concat([all_data_1, all_data_2, all_data_3], ignore_index=True)
print(ts)
joblib.dump([ts, train_ind, valid_ind, test_ind], 'eicu_preprocessed.pkl')

ts, train_ind, valid_ind, test_ind = joblib.load('eicu_preprocessed.pkl')



ts['value_numeric'] = pd.to_numeric(ts['value'], errors='coerce')

# Calculate mean and std only for numeric variables
means_stds = ts[ts['value_numeric'].notna()].groupby('var').agg({'value_numeric': ['mean', 'std']})
means_stds.columns = ['mean', 'std']
means_stds.loc[means_stds['std'] == 0, 'std'] = 1

# Merge statistics
ts = ts.merge(means_stds.reset_index(), on='var', how='left')

# Normalize only numeric values
ts.loc[ts['value_numeric'].notna(), 'value'] = (
    (ts.loc[ts['value_numeric'].notna(), 'value_numeric'] - ts.loc[ts['value_numeric'].notna(), 'mean']) / 
    ts.loc[ts['value_numeric'].notna(), 'std']
)

# Fill NaN mean/std for non-numeric variables
ts['mean'] = ts['mean'].fillna(0)
ts['std'] = ts['std'].fillna(1)

# Drop temporary column
ts.drop('value_numeric', axis=1, inplace=True)

# Rename columns
ts.rename(columns={'id':'ts_ind', 'var':'variable', 'time':'hour'}, inplace=True)

joblib.dump([ts, train_ind, valid_ind, test_ind], 'eicu_preprocessed_n.pkl')
