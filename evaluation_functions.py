import numpy as np
from sklearn.metrics import cohen_kappa_score
from scipy.ndimage import gaussian_filter1d

def annotation_criteria_lindner_et_al(t_def, t_gold, annotation_window):
    # see Lindner et. al.
    if t_def == -1 and t_gold == -1:
        return "tn", 0, 0
    
    if t_def == -1 and t_gold != -1:
        return "fn", 0, 1
    
    if t_def != -1 and t_gold == -1:
        return "fp", 1, 0

    if t_def in range(t_gold-annotation_window[0], t_gold + annotation_window[1]+1,1):
        return "tp", 0, 0
    
    
    if (t_def > t_gold + annotation_window[1]):
        return "fn" , 0, 0
    
    if (t_def < t_gold - annotation_window[0]):
        return "fp", 0 ,0 
    
    raise Exception("no criteria met")

def annotation_criteria_patient_level(t_def, t_gold):
    if t_def != -1 and t_gold != -1:
        return "tp"
    if t_def == -1 and t_gold == -1:
        return "tn"
    if t_def == -1 and t_gold != -1:
        return "fn"
    if t_def != -1 and t_gold == -1:
        return "fp"

def phi_coefficient(confusion_matrix):
    tp, tn, fp, fn = confusion_matrix["tp"], confusion_matrix["tn"], confusion_matrix["fp"], confusion_matrix["fn"]
    phi = (tp * tn - fp * fn) / (((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5)
    return phi

def acc(confusion_matrix):
    tp, tn, fp, fn = confusion_matrix["tp"], confusion_matrix["tn"], confusion_matrix["fp"], confusion_matrix["fn"]
    acc = (tp + tn) / (tp + tn + fp + fn)
    return acc

def f1_score(confusion_matrix):
    tp, tn, fp, fn = confusion_matrix["tp"], confusion_matrix["tn"], confusion_matrix["fp"], confusion_matrix["fn"]
    f1 = (2*tp) / (2*tp + fp + fn)
    return f1

def sensitivity(confusion_matrix):
    tp, tn, fp, fn = confusion_matrix["tp"], confusion_matrix["tn"], confusion_matrix["fp"], confusion_matrix["fn"]
    return tp / (tp + fn)

def specificity(confusion_matrix):
    tp, tn, fp, fn = confusion_matrix["tp"], confusion_matrix["tn"], confusion_matrix["fp"], confusion_matrix["fn"]
    return tn / (tn + fp)

def percent_annotation_agreement(t1, t2):
    return np.mean(t1 == t2)

def cohen_kappa(t1, t2):
    return cohen_kappa_score(t1, t2, labels=[0, 1])

def gaussian_cosine_simalarity(t1, t2, sigma=5):
    smooth_a = gaussian_filter1d(np.array(t1, dtype=float), sigma=sigma)
    smooth_b = gaussian_filter1d(np.array(t2, dtype=float), sigma=sigma)
    numerator = np.sum(smooth_a * smooth_b)
    denominator = np.sqrt(np.sum(smooth_a**2) * np.sum(smooth_b**2))
    if denominator == 0:
        return 0.0
    return numerator / denominator

def gaussian_cosine_similarity_batch(t1, t2, sigma=5, pre_smothed=False):
    a = np.asarray(t1, dtype=np.float64)
    b = np.asarray(t2, dtype=np.float64)
    if not(pre_smothed):
        smoothed = gaussian_filter1d(np.stack([a, b]), sigma=sigma)
        smooth_a, smooth_b = smoothed[0], smoothed[1]
    else:
        smooth_a, smooth_b = a, b
    numerator = np.dot(smooth_a, smooth_b)
    denominator = np.linalg.norm(smooth_a) * np.linalg.norm(smooth_b)
    return 0.0 if denominator < 1e-10 else numerator / denominator
