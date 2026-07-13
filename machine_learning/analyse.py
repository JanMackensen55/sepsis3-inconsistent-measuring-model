import pickle
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from typing import List, Callable

import shap



def analyse_feature_importance(shap_values, name: str, feature_names=None):
    """
    Analyse and visualize feature importance.

    Args:
        shap_values: SHAP values from the explainer
        feature_names: List of 29 feature names (optional)
    """
    # If no feature names are provided, create default ones
    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(29)]

    # Convert to numpy if it's not already
    shap_values_np = np.array(shap_values)

    print(f"shap_values_np.shape={shap_values_np.shape}")

    # Reshape to aggregate across time steps if needed
    # Assuming shap_values has shape [B, 24, 29]
    if len(shap_values_np.shape) == 3:
        # Aggregate across time (mean absolute SHAP value for each feature)
        feature_importance = np.abs(shap_values_np).mean(axis=(0, 1))  # Average across batches and time

        # Plot global feature importance
        plt.figure(figsize=(10, 8))
        plt.barh(feature_names, feature_importance)
        plt.xlabel("Mean |SHAP value|")
        plt.title("Feature Importance")
        plt.tight_layout()
        # plt.show()

        save_path = f"{name}_shap.png"
        plt.savefig(save_path)

        print(f"Saved shapley figure at {save_path}.")

        # Create a summary plot
        # Reshape to [B, D] where D = T*D for the summary plot
        reshaped_values = shap_values_np.reshape(shap_values_np.shape[0], -1)
        feature_names_expanded = [f"{f}_t{t}" for f in feature_names for t in range(24)]

        shap.summary_plot(reshaped_values, feature_names=feature_names_expanded, show=False)

        sum_save_path = f"{name}_shap_summary.png"
        plt.savefig(sum_save_path)
        plt.close()
        print(f"Saved shapley summary figure at {sum_save_path}.")

def explain_model_kernel(model, background_data, test_data):

    # Create a simplified model wrapper for KernelExplainer
    def model_predict(x):
        x_tensor = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            return model(x_tensor).cpu().numpy()

    # Create background data - reshape to [num_samples, T*D]
    # background_flat = background_data.reshape(background_data.shape[0], -1)
    background_flat = background_data

    # Create explainer
    explainer = shap.KernelExplainer(model_predict, background_flat.cpu().numpy())

    # Calculate SHAP values for flattened input
    test_flat = test_samples.reshape(test_samples.shape[0], -1)
    shap_values = explainer.shap_values(test_flat)

    # Reshape back to [B, T, D] for analysis
    shap_values_reshaped = shap_values.reshape(test_samples.shape)

    return shap_values_reshaped


class ModelWrapper:
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def __call__(self, x):
        # Convert numpy array to PyTorch tensor
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32, device=self.device)

        # Make sure x has the correct shape [B, T, D]
        if len(x.shape) == 2:  # If SHAP gives [B,T*D]
            batch_size = x.shape[0]
            x = x.reshape(batch_size, 24, 29)

        with torch.no_grad():
            output = self.model(x)

        return output.cpu().numpy()


def explain_model_deep(model, background_data, test_data):
    """
    Args:
        model: Your PyTorch nn.Module
        background_data: Tensor or numpy array of shape [num_samples, 24, 29]
        test_data: Data to be explained of shape [num_samples, 24, 29]
    """
    # Create the model wrapper
    # model_wrapper = ModelWrapper(model)
    model_wrapper = model

    print([t.shape for t in (background_data, test_data)])

    # Create a SHAP explainer
    explainer = shap.DeepExplainer(model_wrapper, background_data)

    # Calculate SHAP values
    shap_values = explainer.shap_values(test_data, check_additivity=False)

    return shap_values[:,:,:,0]


def shapley(
        x_val,
        model: nn.Module,
        args, name: str,
        normalize: Callable=lambda t:t,
        n_bg=32,
        n_test=32,
    ):

    assert n_bg+n_test <= len(x_val), f"Not enough data in x_val ({len(x_val)})"

    e_indices = np.random.choice(range(len(x_val)), size=n_bg+n_test, replace=False)

    ind1 = e_indices[:n_bg]
    ind2 = e_indices[n_bg:]

    mat1 = torch.Tensor(x_val[ind1]).to(dtype=torch.float32)
    mat2 = torch.Tensor(x_val[ind2]).to(dtype=torch.float32)

    if args.normalize:
        mat1 = normalize(mat1)
        mat2 = normalize(mat2)

    shap_values = explain_model_deep(model, mat1, mat2)

    with open(f"data/dataset-{args.dataset}/vars_left_after_matching.txt", "r") as f:
        features = f.readlines()
        feature_names = [feat[:-1] for feat in features]

    analyse_feature_importance(shap_values, name, feature_names)




def interpret(x_val, model: nn.Module, args, normalize=lambda t:t):

    e_indices = np.random.choice(range(len(x_val)), size=args.batch_size, replace=False)

    ind = e_indices[:args.batch_size]

    print(f"Model Analysis:")

    with open("data/dataset-{args.dataset}/vars_left_after_matching.txt", "r") as f:
        features = f.readlines()
        feature_names = [feat[:-1] for feat in features]

        feat_names_to_idx = {fn: i for (i, fn) in enumerate(feature_names)}


    input_weight = model.enc_embedding.value_embedding.tokenConv.weight

    compare_given = True

    def get_avg_frob(feats, prnt=False):
        frobs = []
        for f in feats:
            idx = feat_names_to_idx[f]
            w = input_weight[:,idx]
            frobenius = torch.linalg.norm(w, ord="fro").item()
            if prnt:
                print(f"Frobenius norm of {f}: {frobenius}")
            frobs += [frobenius]

        return sum(frobs)/len(frobs)

    if compare_given:
        asked_feats_frob = get_avg_frob(args.feats, prnt=True)
        print(f"Avg Frobenius Norm of the feats provided:", asked_feats_frob)
    else:
        asked_feats_frob = get_avg_frob(args.feats)
        other_feats_frob = get_avg_frob([f for f in feat_names_to_idx.keys() if f not in args.feats])

        print(f"Avg Frobenius Norm of the feats provided:", asked_feats_frob)
        print(f"Avg Frobenius Norm of rest of the feats:", other_feats_frob)


def correlation(X: np.ndarray, name: str, feature_subset: List[str] = []):

    print("Correlation analysis:")

    data = X.reshape(-1, X.shape[-1])

    correlation_matrix = np.corrcoef(data, rowvar=False)

    with open("data/dataset-{args.dataset}/vars_left_after_matching.txt", "r") as f:
        features = f.readlines()
        feature_names = [feat[:-1] for feat in features]

        feat_names_to_idx = {fn: i for (i, fn) in enumerate(feature_names)}

    # Print exact pearson coeff for all combinations of feats in feature_subset

    for i, f1 in enumerate(feature_subset):
        for j, f2 in enumerate(feature_subset):
            if j > i:
                idx_i = feat_names_to_idx[f1]
                idx_j = feat_names_to_idx[f2]
                print("=====================")
                print(f"Feature 1: {f1}")
                print(f"Feature 2: {f2}")
                print(f"Pearson Correlation: {correlation_matrix[idx_i,idx_j]}")
                print("=====================")

    # Print correlation matrix for all features
    plt.imshow(correlation_matrix, cmap='coolwarm', interpolation='nearest')
    plt.colorbar()

    plt.xticks(ticks=np.arange(len(feature_names)), labels=feature_names, rotation=45, ha='right',
            fontisze=8)
    plt.yticks(ticks=np.arange(len(feature_names)), labels=feature_names, fontisze=8)

    plt.tight_layout() # makes sure all labels are contained in figure

    plt.title(f"Correlation of features (n={data.shape[0]}, d={data.shape[1]})")
    save_path = f"{name}_correlation.png"
    plt.savefig(save_path)
    print(f"Saved figure at {save_path}.")