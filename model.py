"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    X_mean = np.nanmean(X, axis = 0)
    X_mean = np.where(np.isnan(X_mean),0,X_mean)
    Xclean_custom = np.nan_to_num(X, nan=X_mean)
    return Xclean_custom

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    
    q1 = np.quantile(X, .25, axis = 0)
    q3 = np.quantile(X, .75, axis = 0)
    iqr = q3-q1
    lower = q1 - k * iqr
    upper  = q3 +k * iqr
    return (lower, upper)

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    X_clean = np.clip(X, lower, upper)
    return X_clean

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    
    ratio = numerator / (denominator + eps)
    return ratio

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    X_clean = np.column_stack((X, col))
    return X_clean

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    from sklearn.preprocessing import OneHotEncoder
    enc = OneHotEncoder(sparse_output=False)
    one_hot = enc.fit_transform(labels.reshape(-1, 1))
    return one_hot

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    X_mean = X.mean(axis =0)
    X_std = X.std(axis = 0)
    X_std = np.where(X_std ==0, 1, X_std)
    return (X_mean, X_std)

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    

    standardized = (X - mean) / std
    return standardized

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    X_bias = np.column_stack((np.ones(shape = X.shape[0]), X))
    return X_bias

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_samples)
    return indices

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    train_len = int(train_ratio * len(indices))
    val_len = int(val_ratio * len(indices))
    test_len = len(indices) - train_len - val_len

    train = indices[:train_len,]
    val = indices[train_len:train_len+val_len,]
    test = indices[train_len+val_len:,]

    return (train,val,test)

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    X_sub = X[indices]
    y_sub = y[indices]

    return (X_sub,y_sub)

# Step 13 - ols_fit
def ols_fit(X, y):
    # TODO: return the ordinary-least-squares weight vector for a linear model.
    # solution theta = (X^T X )^-1 Xy 
    # for numerical stability (X^T X) theta = Xy

    theta = np.linalg.lstsq(X, y, rcond=None)[0]

    # alternative theta  = np.linalg.lstsq(X, y, rcond=None)[0]
    return theta

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    
    return X @ theta

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    return np.mean(np.abs(y_true - y_pred))

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    return np.sqrt(np.mean((y_true-y_pred)**2))

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    SS_res = np.sum((y_true -y_pred)**2)
    mean = np.mean(y_true)
    SS_tot = np.sum((y_true - mean)**2)
    return 1 - (SS_res / SS_tot) if SS_tot != 0 else 0

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    resid = (y_true - y_pred)
    mean = np.mean(resid)
    std = np.std(resid)
    median_abs = np.median(np.abs(resid))

    resid_dict = {
        'mean': mean,
        'std': std,
        'median_abs': median_abs
    }

    return resid_dict

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    X_clean = impute_nan_with_mean(X)
    lower,upper = compute_iqr_bounds(X_clean, iqr_k)
    X_clean = clip_columns(X_clean, lower, upper)

    return X_clean

# Step 20 - assemble_feature_matrix
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...
    ratio = make_ratio_feature(
    X_num[:, ratio_num_idx],
    X_num[:, ratio_den_idx])
    X_clean = append_column(X_num, ratio)

    if cat_labels is not None:
        one_hot = one_hot_encode(cat_labels)
        X_clean = np.column_stack((X_clean, one_hot))

    return X_clean

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    # TODO: Shuffle and materialize train/validation/test matrices from X and y...
    indices = make_shuffled_indices(len(X), seed)

    train, val, test = partition_indices(
        indices, train_ratio, val_ratio
    )

    X_train, y_train = subset_xy(X, y, train)
    X_val, y_val = subset_xy(X, y, val)
    X_test, y_test = subset_xy(X, y, test)

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test
    }

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # Fit standardizer using training features only
    X_mean, X_std = fit_standardizer(splits['X_train'])

    # Standardize each feature matrix using training statistics
    X_train = apply_standardizer(splits['X_train'], X_mean, X_std)
    X_val = apply_standardizer(splits['X_val'], X_mean, X_std)
    X_test = apply_standardizer(splits['X_test'], X_mean, X_std)

    # Add bias columns
    X_train = add_bias_column(X_train)
    X_val = add_bias_column(X_val)
    X_test = add_bias_column(X_test)

    # Reconstruct dictionary, preserving original y values
    std_splits = {
        'X_train': X_train,
        'y_train': splits['y_train'],
        'X_val': X_val,
        'y_val': splits['y_val'],
        'X_test': X_test,
        'y_test': splits['y_test']
    }

    return std_splits, X_mean, X_std

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    
    metrics_dict = {
        'mae': mean_absolute_error(y_true,y_pred),
        'rmse': root_mean_squared_error(y_true,y_pred),
        'r2': r_squared(y_true,y_pred),
        'residual_summary' : residual_summary(y_true,y_pred)
    }


    return metrics_dict

# Step 24 - house_price_pipeline
def house_price_pipeline(X, y, ratio_num_idx, ratio_den_idx, cat_labels=None, train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5):
    # TODO: Run full clean->featurize->split->standardize->OLS->evaluate pipeline...
    # 1. Clean numeric features
    X_clean = prepare_cleaned_features(X, iqr_k=iqr_k)

    # 2. Assemble feature matrix
    X_feat = assemble_feature_matrix(
        X_clean, ratio_num_idx, ratio_den_idx, cat_labels=cat_labels
    )

    # 3. Reproducible split
    splits = make_train_val_test(X_feat, y, train_ratio, val_ratio, seed)

    # 4. Train-only standardization + bias  -> returns (dict, mean, std)
    std_splits, X_mean, X_std = standardize_and_add_bias(splits)

    X_train = std_splits["X_train"]
    y_train = std_splits["y_train"]
    X_val   = std_splits["X_val"]
    y_val   = std_splits["y_val"]
    X_test  = std_splits["X_test"]
    y_test  = std_splits["y_test"]

    # 5. OLS fit on training split
    theta = ols_fit(X_train, y_train)

    # 6. Predictions + evaluation
    y_val_pred  = ols_predict(X_val,  theta)
    y_test_pred = ols_predict(X_test, theta)

    val_metrics  = evaluate_predictions(y_val,  y_val_pred)
    test_metrics = evaluate_predictions(y_test, y_test_pred)

    return {
        "theta": theta,
        "y_test": y_test,
        "y_test_pred": y_test_pred,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
    }

