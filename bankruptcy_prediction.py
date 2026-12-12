import gc
import json
import os
import platform
import time
import warnings
 
# Prevent BLAS/OpenMP thread oversubscription inside a 4-CPU container
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
 
import joblib
import matplotlib
matplotlib.use("Agg")  # Headless backend for cluster/CI execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
 
import torch
import torch.nn as nn
 
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import plot_tree
 
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
 
# Configuration
DATA_PATH = os.environ.get("DATA_PATH", "./data/final_project/bankruptcy/train")
TEST_PATH = os.environ.get("TEST_PATH", "./data/final_project/bankruptcy/sample")
RANDOM_STATE = 10
N_JOBS = min(4, os.cpu_count() or 1)
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
 
plt.rcParams["figure.figsize"] = (12, 7)
 
 
# ---------------------------------------------------------------------------
# PyTorch Scikit-Learn Compatible Classifier
# ---------------------------------------------------------------------------
class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        hidden_dims=(128, 64),
        dropout=0.2,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=64,
        epochs=50,
        threshold=0.5,
        random_state=RANDOM_STATE,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.threshold = threshold
        self.random_state = random_state
 
    def _build_network(self, input_dim):
        layers_list = []
        in_features = input_dim
        for hidden_dim in self.hidden_dims:
            layers_list.append(nn.Linear(in_features, hidden_dim))
            layers_list.append(nn.BatchNorm1d(hidden_dim))
            layers_list.append(nn.ReLU())
            if self.dropout > 0.0:
                layers_list.append(nn.Dropout(self.dropout))
            in_features = hidden_dim
        layers_list.append(nn.Linear(in_features, 1))
        return nn.Sequential(*layers_list)
 
    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
 
        self.classes_ = np.array([0, 1])
        self.input_dim_ = X_arr.shape[1]
 
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        if USE_CUDA:
            torch.cuda.manual_seed_all(self.random_state)
        else:
            torch.set_num_threads(1)
 
        self.model_ = self._build_network(self.input_dim_).to(DEVICE)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs
        )
 
        # Keep fold tensors resident on target device to avoid batch copy bottlenecks
        X_tensor = torch.from_numpy(X_arr).to(DEVICE)
        y_tensor = torch.from_numpy(y_arr).to(DEVICE)
        n_samples = X_tensor.shape[0]
 
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(self.random_state)
 
        self.loss_history_ = []
        self.model_.train()
 
        for _ in range(self.epochs):
            perm = torch.randperm(n_samples, device=DEVICE, generator=gen)
            epoch_loss = 0.0
            batches = 0
 
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                # BatchNorm1d requires at least 2 samples during training
                if idx.numel() < 2:
                    continue
 
                batch_x = X_tensor[idx]
                batch_y = y_tensor[idx]
 
                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
 
                epoch_loss += loss.item()
                batches += 1
 
            scheduler.step()
            self.loss_history_.append(epoch_loss / max(batches, 1))
 
        return self
 
    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        probs_list = []
 
        with torch.no_grad():
            for start in range(0, X_arr.shape[0], 2048):
                batch_x = torch.from_numpy(X_arr[start : start + 2048]).to(DEVICE)
                logits = self.model_(batch_x)
                probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
                probs_list.append(probs)
 
        pos_probs = np.concatenate(probs_list, axis=0)
        return np.column_stack([1.0 - pos_probs, pos_probs])
 
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
 
    def save_weights(self, filepath):
        checkpoint = {
            "input_dim": self.input_dim_,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "threshold": self.threshold,
            "state_dict": {k: v.cpu() for k, v in self.model_.state_dict().items()},
        }
        torch.save(checkpoint, filepath)
 
 
# ---------------------------------------------------------------------------
# Data Loading, EDA & Preprocessing
# ---------------------------------------------------------------------------
def data_reading(path):
    data_files = {}
    for file_name in sorted(os.listdir(path)):
        if not file_name.endswith(".csv"):
            continue
        print(f"Reading file: {file_name} from {path}")
        full_path = os.path.join(path, file_name)
        curr_table = pd.read_csv(full_path, index_col=0)
        curr_table.replace("?", np.nan, inplace=True)
 
        feature_cols = [c for c in curr_table.columns if c != "Bankrupt"]
        curr_table[feature_cols] = curr_table[feature_cols].apply(
            pd.to_numeric, errors="coerce"
        )
        if "Bankrupt" in curr_table.columns:
            curr_table["Bankrupt"] = pd.to_numeric(
                curr_table["Bankrupt"], errors="raise"
            ).astype(int)
 
        data_files[file_name[:-4]] = curr_table
 
    print(f"Finished reading folder: {path} ({len(data_files)} files)")
    return data_files
 
 
def run_eda(df, year):
    feature_cols = [c for c in df.columns if c != "Bankrupt"]
    desc = df.describe()
    desc.to_csv(f"{year}_eda_summary.csv")
 
    stds = desc.loc["std", feature_cols]
    extreme_cols = stds[stds > 10000].index.tolist()
    regular_cols = [c for c in feature_cols if c not in extreme_cols]
 
    if extreme_cols:
        fig, ax = plt.subplots()
        df[extreme_cols].boxplot(ax=ax, rot=45)
        ax.set_title(f"{year} - Extreme Variance Features (std > 10,000)")
        fig.savefig(f"{year}_eda_boxplot_extreme.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
 
    if regular_cols:
        fig, ax = plt.subplots(figsize=(16, 7))
        df[regular_cols].boxplot(ax=ax, rot=90)
        ax.set_title(f"{year} - Regular Variance Features (std <= 10,000)")
        fig.savefig(f"{year}_eda_boxplot_regular.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
 
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["Bankrupt"].value_counts().sort_index()
    ax.bar(["Not Bankrupt (0)", "Bankrupt (1)"], counts.values)
    for i, val in enumerate(counts.values):
        ax.text(i, val, str(val), ha="center", va="bottom")
    ax.set_title(f"{year} - Class Distribution")
    ax.set_ylabel("Count")
    fig.savefig(f"{year}_eda_class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
 
 
def drop_numerical_outliers_train(X_train, y_train, z_thresh=3.0):
    print(f"Before dropping train outliers: {X_train.shape}")
    z_scores = X_train.apply(lambda col: stats.zscore(col, nan_policy="omit"))
    # Preserve NaN cells (imputed inside CV pipeline) and reject extreme |z| >= z_thresh
    within_bounds = z_scores.isna() | (z_scores.abs() < z_thresh)
    keep_mask = within_bounds.all(axis=1)
 
    X_clean = X_train.loc[keep_mask].copy()
    y_clean = y_train.loc[keep_mask].copy()
    print(f"After dropping train outliers:  {X_clean.shape}")
    return X_clean, y_clean
 
 
# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------
def plot_heatmap(grid, x_param, y_param, title, filename):
    results = pd.DataFrame(grid.cv_results_)
    x_col = f"param_{x_param}"
    y_col = f"param_{y_param}"
 
    results["_x"] = results[x_col].astype(str)
    results["_y"] = results[y_col].astype(str)
 
    # Preserve original parameter ordering
    x_order = [str(v) for v in grid.param_grid[x_param]]
    y_order = [str(v) for v in grid.param_grid[y_param]]
 
    pivot = results.pivot_table(
        index="_y", columns="_x", values="mean_test_score", aggfunc="mean"
    ).reindex(index=y_order, columns=x_order)
 
    scores = pivot.values
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(scores, cmap="viridis", aspect="auto", origin="lower")
    fig.colorbar(im, ax=ax, label="Mean CV Score")
 
    ax.set_xticks(np.arange(len(x_order)))
    ax.set_xticklabels(x_order)
    ax.set_yticks(np.arange(len(y_order)))
    ax.set_yticklabels(y_order)
    ax.set_xlabel(x_param.split("__")[-1])
    ax.set_ylabel(y_param.split("__")[-1])
    ax.set_title(title)
 
    midpoint = (np.nanmin(scores) + np.nanmax(scores)) / 2.0
    for i in range(scores.shape[0]):
        for j in range(scores.shape[1]):
            val = scores[i, j]
            if not np.isnan(val):
                text_color = "black" if val > midpoint else "white"
                ax.text(j, i, f"{val:.4f}", ha="center", va="center", color=text_color)
 
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
 
 
# ---------------------------------------------------------------------------
# Model Grid Searches (SMOTE inside ImbPipeline to prevent CV leakage)
# ---------------------------------------------------------------------------
def gbm_grid_search(X_train, y_train, year, cv, score_method="recall"):
    base_pipe = ImbPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("gbm", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
 
    # Stage 1: n_estimators and max_depth
    param_stage1 = {
        "gbm__n_estimators": [50, 100, 200, 300, 400],
        "gbm__max_depth": [3, 4, 5, 6, 7],
    }
    gsearch1 = GridSearchCV(
        estimator=base_pipe,
        param_grid=param_stage1,
        scoring=score_method,
        n_jobs=N_JOBS,
        cv=cv,
    )
    gsearch1.fit(X_train, y_train)
    print(f"[{year}] GBM Stage 1 best: {gsearch1.best_params_} ({gsearch1.best_score_:.4f})")
    plot_heatmap(
        gsearch1,
        x_param="gbm__n_estimators",
        y_param="gbm__max_depth",
        title=f"{year} - GBM Grid Search Stage 1 ({score_method})",
        filename=f"{year}_gbm_heatmap_estimators_depth.png",
    )
 
    # Stage 2: min_samples_split and min_samples_leaf
    param_stage2 = {
        "gbm__min_samples_split": [10, 20, 40, 60],
        "gbm__min_samples_leaf": [5, 10, 20, 40],
    }
    gsearch2 = GridSearchCV(
        estimator=gsearch1.best_estimator_,
        param_grid=param_stage2,
        scoring=score_method,
        n_jobs=N_JOBS,
        cv=cv,
    )
    gsearch2.fit(X_train, y_train)
    print(f"[{year}] GBM Stage 2 best: {gsearch2.best_params_} ({gsearch2.best_score_:.4f})")
    plot_heatmap(
        gsearch2,
        x_param="gbm__min_samples_split",
        y_param="gbm__min_samples_leaf",
        title=f"{year} - GBM Grid Search Stage 2 ({score_method})",
        filename=f"{year}_gbm_heatmap_split_leaf.png",
    )
 
    # Stage 3: subsample and max_features
    param_stage3 = {
        "gbm__subsample": [0.7, 0.85, 1.0],
        "gbm__max_features": ["sqrt", "log2", None],
    }
    gsearch3 = GridSearchCV(
        estimator=gsearch2.best_estimator_,
        param_grid=param_stage3,
        scoring=score_method,
        n_jobs=N_JOBS,
        cv=cv,
    )
    gsearch3.fit(X_train, y_train)
    print(f"[{year}] GBM Stage 3 best: {gsearch3.best_params_} ({gsearch3.best_score_:.4f})")
    plot_heatmap(
        gsearch3,
        x_param="gbm__subsample",
        y_param="gbm__max_features",
        title=f"{year} - GBM Grid Search Stage 3 ({score_method})",
        filename=f"{year}_gbm_heatmap_subsample_maxfeatures.png",
    )
 
    # Stage 4: proportional learning_rate & n_estimators scaling
    n_est = gsearch1.best_params_["gbm__n_estimators"]
    param_stage4 = [
        {"gbm__learning_rate": [0.2], "gbm__n_estimators": [max(25, n_est // 2)]},
        {"gbm__learning_rate": [0.1], "gbm__n_estimators": [n_est]},
        {"gbm__learning_rate": [0.05], "gbm__n_estimators": [min(n_est * 2, 800)]},
        {"gbm__learning_rate": [0.02], "gbm__n_estimators": [min(n_est * 4, 1200)]},
    ]
    gsearch4 = GridSearchCV(
        estimator=gsearch3.best_estimator_,
        param_grid=param_stage4,
        scoring=score_method,
        n_jobs=N_JOBS,
        cv=cv,
    )
    gsearch4.fit(X_train, y_train)
    print(f"[{year}] GBM Stage 4 best: {gsearch4.best_params_} ({gsearch4.best_score_:.4f})")
 
    pd.DataFrame(gsearch4.cv_results_).to_csv(f"{year}_gbm_cv_results.csv", index=False)
 
    best_pipe = gsearch4.best_estimator_
    best_gbm = best_pipe.named_steps["gbm"]
 
    # Save first decision tree visualization (pure matplotlib, no graphviz binary required)
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        best_gbm.estimators_[0, 0],
        feature_names=list(X_train.columns),
        max_depth=3,
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title(f"{year} - GBM First Estimator Tree (Top 3 Levels)")
    fig.savefig(f"{year}_gbm_tree_0.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
 
    # Save feature importances table and bar chart
    feat_imp = pd.Series(
        best_gbm.feature_importances_, index=X_train.columns, name="importance"
    ).sort_values(ascending=False)
    feat_imp.to_csv(f"{year}_gbm_feature_importance.csv")
 
    fig, ax = plt.subplots(figsize=(14, 7))
    feat_imp.head(25).plot(kind="bar", ax=ax, title=f"{year} - Top 25 GBM Feature Importances")
    ax.set_ylabel("Feature Importance Score")
    fig.savefig(f"{year}_gbm_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
 
    best_params = {
        **gsearch1.best_params_,
        **gsearch2.best_params_,
        **gsearch3.best_params_,
        **gsearch4.best_params_,
    }
    return best_pipe, best_params
 
 
def nn_grid_search(X_train, y_train, year, cv, score_method="recall"):
    pipe_nn = ImbPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler_pre", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("poly", PolynomialFeatures(include_bias=False)),
            ("scaler_post", StandardScaler()),
            ("nn", PyTorchMLPClassifier(random_state=RANDOM_STATE)),
        ]
    )
 
    param_nn = {
        "poly__degree": [1, 2],
        "nn__hidden_dims": [(64, 16), (128, 64, 16), (256, 128, 32)],
        "nn__dropout": [0.1, 0.3],
        "nn__lr": [1e-3, 3e-4],
        "nn__batch_size": [64, 128],
        "nn__epochs": [50],
    }
 
    # Avoid multiprocessing collisions on a single GPU; parallelize across CPUs if CPU-only
    nn_n_jobs = 1 if USE_CUDA else N_JOBS
 
    nsearch = GridSearchCV(
        estimator=pipe_nn,
        param_grid=param_nn,
        scoring=score_method,
        n_jobs=nn_n_jobs,
        cv=cv,
    )
    nsearch.fit(X_train, y_train)
    print(f"[{year}] PyTorch NN best: {nsearch.best_params_} ({nsearch.best_score_:.4f})")
 
    pd.DataFrame(nsearch.cv_results_).to_csv(f"{year}_nn_cv_results.csv", index=False)
 
    best_pipe = nsearch.best_estimator_
    loss_hist = best_pipe.named_steps["nn"].loss_history_
 
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(loss_hist) + 1), loss_hist, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCEWithLogits Loss")
    ax.set_title(f"{year} - Best PyTorch MLP Training Loss")
    fig.savefig(f"{year}_nn_training_loss.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
 
    return best_pipe, nsearch.best_params_
 
 
def train_all_models(X_train, y_train, year, score_method="recall"):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = {}
    timings = {}
    best_hyperparams = {}
 
    # 1. Naive Bayes
    t0 = time.perf_counter()
    pipe_nb = ImbPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", GaussianNB()),
        ]
    )
    pipe_nb.fit(X_train, y_train)
    models["clf"] = pipe_nb
    timings["clf"] = time.perf_counter() - t0
    print(f"[{year}] Finished Naive Bayes ({timings['clf']:.2f}s)")
 
    # 2. Logistic Regression
    t0 = time.perf_counter()
    pipe_logit = ImbPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler_pre", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("poly", PolynomialFeatures(include_bias=False)),
            ("scaler_post", StandardScaler()),
            ("select", SelectPercentile(score_func=f_classif)),
            ("logit", LogisticRegression(max_iter=2000, solver="lbfgs")),
        ]
    )
    params_logit = {
        "poly__degree": [1, 2],
        "select__percentile": [25, 50, 75, 100],
        "logit__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    }
    lsearch = GridSearchCV(
        estimator=pipe_logit,
        param_grid=params_logit,
        scoring=score_method,
        cv=cv,
        n_jobs=N_JOBS,
    )
    lsearch.fit(X_train, y_train)
    models["lr"] = lsearch.best_estimator_
    timings["lr"] = time.perf_counter() - t0
    best_hyperparams["lr"] = lsearch.best_params_
    pd.DataFrame(lsearch.cv_results_).to_csv(f"{year}_lr_cv_results.csv", index=False)
    print(f"[{year}] Finished Logistic Regression ({timings['lr']:.2f}s)")
 
    # 3. Support Vector Machine
    t0 = time.perf_counter()
    pipe_svc = ImbPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("svc", SVC(cache_size=1000)),
        ]
    )
    params_svc = [
        {
            "svc__kernel": ["rbf"],
            "svc__gamma": [0.01, 0.1, 1.0, 10.0, 100.0],
            "svc__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        },
        {
            "svc__kernel": ["linear"],
            "svc__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        },
        {
            "svc__kernel": ["poly"],
            "svc__degree": [2, 3],
            "svc__C": [0.1, 1.0, 10.0],
        },
    ]
    ssearch = GridSearchCV(
        estimator=pipe_svc,
        param_grid=params_svc,
        scoring=score_method,
        cv=cv,
        n_jobs=N_JOBS,
    )
    ssearch.fit(X_train, y_train)
    models["svc"] = ssearch.best_estimator_
    timings["svc"] = time.perf_counter() - t0
    best_hyperparams["svc"] = ssearch.best_params_
    pd.DataFrame(ssearch.cv_results_).to_csv(f"{year}_svc_cv_results.csv", index=False)
    print(f"[{year}] Finished SVC ({timings['svc']:.2f}s)")
 
    # 4. Gradient Boosting Classifier
    t0 = time.perf_counter()
    gbm_best, gbm_params = gbm_grid_search(
        X_train, y_train, year=year, cv=cv, score_method=score_method
    )
    models["gbm"] = gbm_best
    timings["gbm"] = time.perf_counter() - t0
    best_hyperparams["gbm"] = gbm_params
    print(f"[{year}] Finished Gradient Boosting ({timings['gbm']:.2f}s)")
 
    # 5. PyTorch Neural Network
    t0 = time.perf_counter()
    nn_best, nn_params = nn_grid_search(
        X_train, y_train, year=year, cv=cv, score_method=score_method
    )
    models["nn"] = nn_best
    timings["nn"] = time.perf_counter() - t0
    best_hyperparams["nn"] = nn_params
    print(f"[{year}] Finished PyTorch Neural Network ({timings['nn']:.2f}s)")
 
    with open(f"{year}_best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(best_hyperparams, f, indent=2, default=str)
 
    return models, timings
 
 
# ---------------------------------------------------------------------------
# Evaluation & Visualizations
# ---------------------------------------------------------------------------
def get_model_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], 0.5
    return model.decision_function(X), 0.0
 
 
def evaluate_models(models, timings, X_test, y_test, year):
    rows = []
    markers = {"clf": "s", "lr": "o", "svc": "^", "gbm": "D", "nn": "*"}
 
    fig_roc, ax_roc = plt.subplots()
    fig_pr, ax_pr = plt.subplots()
    fig_cm, axes_cm = plt.subplots(1, len(models), figsize=(22, 4))
 
    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        y_score, thresh_ref = get_model_scores(model, X_test)
 
        rows.append(
            {
                "year": year,
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
                "roc_auc": roc_auc_score(y_test, y_score),
                "avg_precision": average_precision_score(y_test, y_score),
                "train_time_sec": timings[name],
            }
        )
 
        # ROC curve
        fpr, tpr, roc_thresh = roc_curve(y_test, y_score)
        close_roc = int(np.argmin(np.abs(roc_thresh - thresh_ref)))
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, y_score):.3f})")
        ax_roc.plot(
            fpr[close_roc],
            tpr[close_roc],
            markers[name],
            c="k",
            markersize=9,
            fillstyle="none",
            mew=1.8,
        )
 
        # Precision-Recall curve
        prec, rec, pr_thresh = precision_recall_curve(y_test, y_score)
        if len(pr_thresh) > 0:
            close_pr = int(np.argmin(np.abs(pr_thresh - thresh_ref)))
            ax_pr.plot(
                rec,
                prec,
                label=f"{name} (AP={average_precision_score(y_test, y_score):.3f})",
            )
            ax_pr.plot(
                rec[close_pr],
                prec[close_pr],
                markers[name],
                c="k",
                markersize=9,
                fillstyle="none",
                mew=1.8,
            )
 
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm, display_labels=[0, 1]).plot(
            ax=axes_cm[idx], colorbar=False
        )
        axes_cm[idx].set_title(name.upper())
 
    report_df = pd.DataFrame(rows).set_index("model")
    report_df.to_csv(f"{year}_model_comparison.csv")
    print(f"\n[{year}] Model Comparison Report:\n{report_df}\n")
 
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title(f"{year} - ROC Curve Comparison")
    ax_roc.legend(loc="lower right")
    fig_roc.savefig(f"{year}_roc_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig_roc)
 
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{year} - Precision-Recall Curve Comparison")
    ax_pr.legend(loc="upper right")
    fig_pr.savefig(f"{year}_pr_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig_pr)
 
    fig_cm.suptitle(f"{year} - Test Set Confusion Matrices")
    fig_cm.savefig(f"{year}_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig_cm)
 
    return report_df.reset_index()
 
 
def run_holdout_predictions(models, test_df, year):
    feature_cols = [c for c in test_df.columns if c != "Bankrupt"]
    X_holdout = test_df[feature_cols].copy()
 
    gbm_pred = models["gbm"].predict(X_holdout)
    gbm_prob = models["gbm"].predict_proba(X_holdout)[:, 1]
    nn_pred = models["nn"].predict(X_holdout)
    nn_prob = models["nn"].predict_proba(X_holdout)[:, 1]
 
    agreement = float((gbm_pred == nn_pred).mean())
    print(f"[{year}] GBM and PyTorch NN holdout agreement: {agreement:.4f}")
 
    pred_df = pd.DataFrame(
        {
            "gbm_pred": gbm_pred,
            "gbm_prob": gbm_prob,
            "nn_pred": nn_pred,
            "nn_prob": nn_prob,
        },
        index=X_holdout.index,
    )
    pred_df.to_csv(f"{year}_test_predictions.csv")
 
 
# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    total_start = time.perf_counter()
    print(
        f"Host: {platform.node()} | CPUs used: {N_JOBS} | "
        f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if USE_CUDA else 'CPU'})"
    )
 
    train_files = data_reading(DATA_PATH)
    test_files = data_reading(TEST_PATH)
 
    all_reports = []
    runtime_records = []
 
    for year in sorted(train_files.keys()):
        print(f"\n{'=' * 60}\nProcessing {year}\n{'=' * 60}")
        year_start = time.perf_counter()
        data = train_files[year].copy()
 
        run_eda(data, year)
 
        y = data["Bankrupt"]
        X = data.drop(columns=["Bankrupt"])
 
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
        )
        X_train, y_train = drop_numerical_outliers_train(X_train, y_train, z_thresh=3.0)
 
        models, timings = train_all_models(X_train, y_train, year=year, score_method="recall")
        report_df = evaluate_models(models, timings, X_test, y_test, year=year)
        all_reports.append(report_df)
 
        if year in test_files:
            run_holdout_predictions(models, test_files[year], year=year)
 
        # Save best classical model and PyTorch model artifacts
        joblib.dump(models["gbm"], f"{year}_best_gbm.joblib")
        models["nn"].named_steps["nn"].save_weights(f"{year}_best_nn.pt")
 
        runtime_records.append(
            {
                "year": year,
                "device": str(DEVICE),
                "n_jobs": N_JOBS,
                **{f"{k}_sec": round(v, 2) for k, v in timings.items()},
                "total_year_sec": round(time.perf_counter() - year_start, 2),
            }
        )
 
        # Free memory between years to stay well within 16Gi RAM / GPU VRAM
        del models, X_train, X_test, y_train, y_test, data
        if USE_CUDA:
            torch.cuda.empty_cache()
        gc.collect()
 
    if all_reports:
        pd.concat(all_reports, ignore_index=True).to_csv(
            "all_years_model_comparison.csv", index=False
        )
    if runtime_records:
        pd.DataFrame(runtime_records).to_csv("runtime_summary.csv", index=False)
 
    print(f"\nPipeline complete in {time.perf_counter() - total_start:.2f}s.")
 
 
if __name__ == "__main__":
    main()

