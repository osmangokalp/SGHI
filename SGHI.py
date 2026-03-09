import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import warnings

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from scipy.io.arff import loadarff
from scipy.special import softmax
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import cross_val_score
from matplotlib.ticker import ScalarFormatter
from joblib import Parallel, delayed

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression


datasets_all = ['Colon', 'CNS', 'Leukemia', 'Breast', 'Lung', 'Ovarian', 'Leukemia_3c', 'Leukemia_4c', 'Lymphoma', 'MLL',  'SRBCT']
univariateFilter = 'mutual_info_classif'
rand_state = 42

def loadDataset(dataset):
    fileName = 'Datasets' + '/' + 'Original Data (Gene Duplicates Numbered with _)' + '/' + dataset + '.arff'
    raw_data = loadarff(fileName)

    # Extract data as a DataFrame
    df = pd.DataFrame(raw_data[0])

    # Feature names (excluding the last column, which is the target)
    feature_names = df.columns[:-1].astype(str).values

    # Separate features and target
    X = df.iloc[:, :-1].astype(float)
    y = df.iloc[:, -1].astype(str).values

    return X, y, feature_names

def remove_constant_features(X, feature_names, threshold=0.0):
    selector = VarianceThreshold(threshold=threshold)
    X_new = selector.fit_transform(X)

    # Get indices of selected features
    selected_indices = selector.get_support(indices=True)

    # Update feature names
    feature_names_new = feature_names[selected_indices]

    return X_new, feature_names_new

def univariateFilterScores(X, y, filter):
    from sklearn.feature_selection import SelectKBest, chi2, f_classif, mutual_info_classif
    if filter == 'chi2':
        selector = SelectKBest(chi2, k='all')
    elif filter == 'f_classif':
        selector = SelectKBest(f_classif, k='all')
    elif filter == 'mutual_info_classif':
        selector = SelectKBest(mutual_info_classif, k='all')
    else:
        raise ValueError("Filter not recognized. Use 'chi2', 'f_classif', or 'mutual_info_classif'.")

    selector.fit(X, y)
    return selector.scores_
    
# all data
data = []

# Load datasets and remove constant features
for ds in datasets_all:
    X, y, feature_names = loadDataset(ds)
    X_new, feature_names_new = remove_constant_features(X, feature_names)
    data.append((ds, X_new, y, feature_names_new))

    if (X.shape[1] != X_new.shape[1]):
        print(f"Dataset {ds} has {X.shape[1] - X_new.shape[1]} constant features removed.")


def detect_and_impute_missing_data(data):
    """
    Detects missing data in each dataset and imputes using the mean if necessary.

    Parameters:
    - data: List of tuples (dataset_name, X, y, feature_names)

    Returns:
    - data_imputed: List of tuples with imputed data
    """
    data_imputed = []
    imputer = SimpleImputer(strategy='mean')

    for ds, X, y, feature_names in data:
        # Check for missing data
        if np.isnan(X).any():
            print(f"Missing data detected and IMPUTED in dataset: {ds}")

            # Impute missing data
            X_imputed = imputer.fit_transform(X)
        else:
            X_imputed = X  # No missing data, retain original data

        # Store the updated data
        data_imputed.append((ds, X_imputed, y, feature_names))

    return data_imputed

# Apply the function to the 'data' variable
data_imputed = detect_and_impute_missing_data(data)



def check_normalization_needed(X):
    """
    Check if the dataset requires normalization based on feature ranges.
    If the range of any feature is significantly larger than others, normalization is recommended.

    Parameters:
    - X: NumPy array of feature data

    Returns:
    - Bool indicating whether normalization is needed
    """
    ranges = X.max(axis=0) - X.min(axis=0)
    max_range = ranges.max()
    min_range = ranges.min()

    # Define a threshold ratio (e.g., 10x difference in range)
    ratio_threshold = 10

    if max_range / min_range >= ratio_threshold:
        return True
    return False

# Apply to all datasets
for ds, X, y, feature_names in data_imputed:
    needs_normalization = check_normalization_needed(X)
    print(f"Dataset {ds} requires normalization: {needs_normalization}")


def apply_zscore_normalization(data):
    """
    Apply z-score normalization to all datasets in the data list.

    Parameters:
    - data: List of tuples (dataset_name, X, y, feature_names)

    Returns:
    - normalized_data: List of tuples (dataset_name, X_norm, y, feature_names)
    """
    normalized_data = []

    for ds, X, y, feature_names in data:
        scaler = StandardScaler()
        X_norm = scaler.fit_transform(X)
        normalized_data.append((ds, X_norm, y, feature_names))

    return normalized_data

# Apply z-score normalization
data_normalized = apply_zscore_normalization(data_imputed)

# Example: Check the mean and std of a dataset
for ds, X_norm, y, feature_names in data_normalized:
    print(f"\nDataset: {ds}")
    print(f"Mean of first feature: {np.mean(X_norm[:, 0]):.2f}")
    print(f"Std of first feature: {np.std(X_norm[:, 0]):.2f}")
    
    
def calculate_univariate_scores(data, ds, filter_name):
    """
    Calculate univariate filter scores for a single dataset and the specified filter_name.

    Parameters:
    - data: A list of tuples where each tuple contains (dataset_name, X, y, feature_names)
    - ds: Name of the dataset (string)
    - filter_name: A single filter name to apply (e.g., 'chi2', 'f_classif', 'mutual_info_classif')

    Returns:
    - scores: List of tuples (feature_index, feature_score, feature_name)
    """
    scores = []

    # Find the dataset by name in the list
    for dataset_name, X, y, feature_names in data:
        if dataset_name == ds:
            # Get the scores using the specified filter
            feature_scores = univariateFilterScores(X, y, filter_name)

            # Store scores for each feature
            for i in range(X.shape[1]):
                feature_name = feature_names[i]
                # store feature index, score, and feature name
                scores.append((i, feature_scores[i], feature_name))
            break  # Exit loop once the dataset is found

    return scores

# Preliminary experiment: Filter-based feature selection with Logistic Regression

# if results not exist
try:
    df_results = pd.read_csv('Results/filterLR.csv')
except FileNotFoundError:
    top_k_values = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    results = []

    # Loop through each dataset
    for ds, X, y, feature_names in data_normalized:
        # Baseline: No feature selection
        clf = LogisticRegression(max_iter=10000)
        baseline_accuracy = np.mean(cross_val_score(clf, X, y, cv=5, scoring='accuracy'))

        # Store baseline result
        results.append({'Dataset': ds, 'Top_k': 'None', 'Accuracy': baseline_accuracy})

        # Loop through each value in top_k_values
        for top_k in top_k_values:
            if top_k <= X.shape[1]:  # Ensure we don't select more features than available
                # Get the univariate filter scores for the dataset
                filter_scores = calculate_univariate_scores(data_normalized, ds, univariateFilter)

                # Sort scores by score column (column 1) and select top_k features
                sorted_scores = sorted(filter_scores, key=lambda x: x[1], reverse=True)
                top_k_features = [x[0] for x in sorted_scores[:top_k]]  # Feature indices

                # Select top_k features from the dataset
                X_selected = X[:, top_k_features]

                # Train and evaluate with Logistic Regression
                accuracy = np.mean(cross_val_score(clf, X_selected, y, cv=5, scoring='accuracy'))

                # Store the result for each top_k value
                results.append({'Dataset': ds, 'Top_k': top_k, 'Accuracy': accuracy})

    # Convert results to DataFrame
    df_results = pd.DataFrame(results)
    # save results to CSV
    df_results.to_csv('Results/filterLR.csv', index=False)

# Display results
print(df_results)

# The sub-procedures of the proposed algorithm

def sortGenes(filter_name, ds):
    """
    Sort genes based on the specified filter name and dataset.

    Parameters:
    - filter_name: The name of the filter to use (e.g., 'chi2', 'f_classif', 'mutual_info_classif')
    - ds: The dataset to use for sorting

    Returns:
    - sorted_ix: Indices of the sorted features
    """
    # Get the univariate filter scores for the dataset
    filter_scores = calculate_univariate_scores(data_normalized, ds, filter_name)

    # Sort scores by score column (column 1) and return sorted indices
    sorted_scores = sorted(filter_scores, key=lambda x: x[1], reverse=True)
    sorted_genes = [x[0] for x in sorted_scores]

    return sorted_genes

def createSemiGreedyCandidateList(sorted_genes, CL_size):
    """
    Create a candidate list based on the sorted indices.
    First determine ranks (0 is best rank), then calculate softmax probabilities usin negative of the ranks to favor higher-rank genes.
    Then select genes withot replacement using random sample approach w.r.t. the softmax probabilities.

    Parameters:
    - sorted_genes: Sorted indices of features
    - CL_size: Size of the candidate list

    Returns:
    - CL: Candidate list of features
    """
    temperature = 1 # temperature parameter for softmax. It can be tuned if needed.

    # first, find ranks
    sorted_genes = np.asarray(sorted_genes, dtype=int)
    remaining_indices = sorted_genes.copy()
    CL = np.array([], dtype=int)  # candidate list
    for _ in range(CL_size):
        ranks = np.arange(len(remaining_indices))  # [0, 1, 2, ...]
        probabilities = softmax(-ranks[:len(remaining_indices)]/temperature)  # We use negative ranks to give higher probabilities to lower (better) ranks
        selected_gene = np.random.choice(remaining_indices, p=probabilities)
        CL = np.append(CL, selected_gene)
        remaining_indices = remaining_indices[remaining_indices != selected_gene]

    return CL

def searchBestGene(CL, S, classifier, n_folds, data, ds):
    """
    Find the best mean-accuracy gene from the candidate list.

    Parameters:
    - CL: Candidate list of features
    - S: Current selected features
    - classifier: Classifier to use for evaluation
    - n_folds: Number of folds for cross-validation
    - data: A list of tuples where each tuple contains (dataset_name, X, y, feature_names)
    - ds: Name of the dataset (string)
    Returns:
    - best_gene: The feature that improves the accuracy the most
    - best_accuracy: The accuracy of the best feature
    """

    best_acc = 0.0
    for ds_name, X, y, feature_names in data:
        if ds_name == ds:
            X_data = X
            y_data = y
            break

    for candidate_gene in CL:
        # Add the candidate gene to the selected features
        S = np.append(S, candidate_gene)

        # Train and evaluate with the classifier
        scores = cross_val_score(classifier, X_data[:, S], y_data, cv=n_folds, scoring='accuracy')
        acc = scores.mean()

        # Check if this is the best accuracy so far
        if acc > best_acc:
            best_acc = acc
            best_gene = candidate_gene

        # Remove the candidate gene from the selected features for the next iteration
        S = S[:-1]

    return best_gene, best_acc


# SGHI ALGORITHM IMPLEMENTATION
def semiGreedyHybridIncrementalGeneSelection(k, CL_size, classifier, filter_name, data, ds, k_fold):
    # Step 1: Sort genes based on the specified filter
    sorted_genes = np.array(sortGenes(filter_name, ds), dtype=int)

    # Initialize selected set and best subset
    S = np.array([], dtype=int)
    S_star = np.array([], dtype=int)
    acc_star = 0.0
    all_acc_values = []

    # Early stopping threshold and counter
    thresh = 5
    no_improve_counter = 0

    # Iteratively add features
    while len(S) < k:
        # Create candidate list
        CL = createSemiGreedyCandidateList(sorted_genes, CL_size)

        # Find the best improving gene and its resulting accuracy
        gene, acc = searchBestGene(CL, S, classifier, k_fold, data, ds)

        # Add the selected gene to the subset
        S = np.append(S, gene)

        # Store the accuracy for this iteration
        all_acc_values.append(float(acc))

        # Check for improvement
        if acc > acc_star:
            acc_star = acc
            S_star = S.copy()
            no_improve_counter = 0  # reset counter
        else:
            no_improve_counter += 1

        # Remove the selected gene from the sorted list
        sorted_genes = sorted_genes[sorted_genes != gene]

        # Early stopping condition
        if no_improve_counter >= thresh:
            break

    return S_star, acc_star, all_acc_values

# Test the proposed algorithm
k = 25
CL_size = 25
classifier = LogisticRegression(max_iter=10000)
k_fold = 5
filter_name = 'mutual_info_classif'
ds = 'Breast'
S_star, acc_star, all_acc_values = semiGreedyHybridIncrementalGeneSelection(k, CL_size, classifier, filter_name, data_normalized, ds, k_fold)

print(f"Selected features: {S_star}")
print(f"Accuracy of selected features: {acc_star:.2f}")
print(f"Number of selected features: {len(S_star)}")
print(f"All accuracy values during selection: {all_acc_values}")
