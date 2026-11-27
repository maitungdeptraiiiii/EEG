"""10-fold cross-subject CV for the 5 ML models (standard vs target only).
Subjects 1..40 are split into 10 folds of 4 test subjects each; subjects 41, 42 are skipped.
Fold k (0..9): test = [4k+1, 4k+2, 4k+3, 4k+4], train = remaining 36 subjects from 1..40.
Results are saved per model and per fold to ../results/cv_ml_<model>.json (resumable).

Usage:
  python cv_ml.py [model_name ...]
  Model names: LDA(shrink), SVM-RBF, LogReg-L2, RandomForest, xDAWN+Riemann+LR, or 'all' (default).
"""
import os, sys, gc, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from common import load, metrics, METRICS
from ml_baseline import WinMean

SUBS_40 = list(range(1, 41))
FOLDS = [SUBS_40[i:i + 4] for i in range(0, 40, 4)]   # 10 folds x 4 test subjects

FEAT_MODELS = {
    "LDA(shrink)": lambda: make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
    "SVM-RBF": lambda: make_pipeline(StandardScaler(), SVC(C=1, class_weight="balanced", probability=True, cache_size=500)),
    "LogReg-L2": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000)),
    "RandomForest": lambda: RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0),
}
ALL_MODELS = list(FEAT_MODELS.keys()) + ["xDAWN+Riemann+LR"]


def safe_fname(name):
    return name.replace("+", "_").replace("(", "_").replace(")", "").replace(" ", "_")


def eval_fold_preds(test_subs, y_by_sub, p_by_sub):
    y_all = np.concatenate([y_by_sub[s] for s in test_subs])
    p_all = np.concatenate([p_by_sub[s] for s in test_subs])
    fold_m = {k: float(v) for k, v in metrics(y_all, p_all).items()}
    per_sub = {str(s): {k: float(v) for k, v in metrics(y_by_sub[s], p_by_sub[s]).items()} for s in test_subs}
    return {"test_subjects": test_subs, "fold_metrics": fold_m, "per_subject": per_sub}


def load_features_40():
    wm = WinMean()
    F, Y = {}, {}
    for s in SUBS_40:
        X, y, *_ = load(s)
        F[s] = wm.transform(X).astype(np.float32)
        Y[s] = y
    return F, Y


def _run_one_svm_fold(args):
    k, test_subs, F_tr, y_tr, F_te_dict, Y_te_dict = args
    t0 = time.time()
    clf = make_pipeline(StandardScaler(), SVC(C=1, class_weight="balanced", probability=True, cache_size=250))
    clf.fit(F_tr, y_tr)
    p_by_sub = {s: clf.predict_proba(F_te_dict[s])[:, 1] for s in test_subs}
    entry = eval_fold_preds(test_subs, Y_te_dict, p_by_sub)
    entry["seconds"] = round(time.time() - t0, 1)
    return k, entry


def run_feature_model(name, F, Y, res_dir, workers=1):
    out_path = os.path.join(res_dir, f"cv_ml_{safe_fname(name)}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"model": name, "type": "ML", "folds": {}}
    if name == "SVM-RBF" and workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        todo = [(k, ts) for k, ts in enumerate(FOLDS) if str(k) not in res["folds"]]
        if not todo:
            return
        with ProcessPoolExecutor(max_workers=workers) as ex:
            it = iter(todo)
            futs = {}
            def _submit_next():
                try:
                    k, test_subs = next(it)
                except StopIteration:
                    return False
                train_subs = [s for s in SUBS_40 if s not in test_subs]
                Xtr = np.concatenate([F[s] for s in train_subs], axis=0)
                ytr = np.concatenate([Y[s] for s in train_subs], axis=0)
                F_te = {s: F[s] for s in test_subs}
                Y_te = {s: Y[s] for s in test_subs}
                fut = ex.submit(_run_one_svm_fold, (k, test_subs, Xtr, ytr, F_te, Y_te))
                futs[fut] = (k, test_subs)
                return True
            for _ in range(workers):
                if not _submit_next():
                    break
            while futs:
                for fut in as_completed(list(futs.keys())):
                    futs.pop(fut)
                    k, entry = fut.result()
                    res["folds"][str(k)] = entry
                    json.dump(res, open(out_path, "w"), indent=2)
                    fm = entry["fold_metrics"]
                    print(f"[ML] {name} fold {k} (test={entry['test_subjects']}) {entry['seconds']}s | "
                          f"AUC={fm['ROC-AUC']:.3f} BA={fm['Balanced Accuracy']:.3f} "
                          f"Rec={fm['Recall Target']:.3f} Prec={fm['Precision Target']:.3f} "
                          f"F1={fm['Macro F1']:.3f} Acc={fm['Accuracy']:.3f}", flush=True)
                    _submit_next()
                    break
        return
    for k, test_subs in enumerate(FOLDS):
        fk = str(k)
        if fk in res["folds"]:
            continue
        t0 = time.time()
        train_subs = [s for s in SUBS_40 if s not in test_subs]
        Xtr = np.concatenate([F[s] for s in train_subs], axis=0)
        ytr = np.concatenate([Y[s] for s in train_subs], axis=0)
        clf = FEAT_MODELS[name]()
        clf.fit(Xtr, ytr)
        y_by_sub, p_by_sub = {}, {}
        for s in test_subs:
            y_by_sub[s] = Y[s]
            p_by_sub[s] = clf.predict_proba(F[s])[:, 1]
        entry = eval_fold_preds(test_subs, y_by_sub, p_by_sub)
        entry["seconds"] = round(time.time() - t0, 1)
        res["folds"][fk] = entry
        json.dump(res, open(out_path, "w"), indent=2)
        fm = entry["fold_metrics"]
        print(f"[ML] {name} fold {k} (test={test_subs}) {entry['seconds']}s | "
              f"AUC={fm['ROC-AUC']:.3f} BA={fm['Balanced Accuracy']:.3f} "
              f"Rec={fm['Recall Target']:.3f} Prec={fm['Precision Target']:.3f} "
              f"F1={fm['Macro F1']:.3f} Acc={fm['Accuracy']:.3f}", flush=True)
        del Xtr, ytr, clf
        gc.collect()


def run_xdawn_riemann(res_dir):
    name = "xDAWN+Riemann+LR"
    out_path = os.path.join(res_dir, f"cv_ml_{safe_fname(name)}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"model": name, "type": "ML", "folds": {}}
    for k, test_subs in enumerate(FOLDS):
        fk = str(k)
        if fk in res["folds"]:
            continue
        t0 = time.time()
        train_subs = [s for s in SUBS_40 if s not in test_subs]

        # Streaming spatial PCA (n=60) over training subjects to avoid float64 OOM
        C = np.zeros((127, 127), dtype=np.float64)
        total_samples = 0
        for s in train_subs:
            X, y, *_ = load(s)
            X64 = X.astype(np.float64)
            C += np.einsum("ect,edt->cd", X64, X64)
            total_samples += X.shape[0] * X.shape[2]
            del X, X64
        C /= total_samples
        _, v = np.linalg.eigh(C)
        W = v[:, ::-1][:, :60].T  # (60, 127) float64

        # Project training subjects to 60 spatial components
        Xtr_list, ytr_list = [], []
        for s in train_subs:
            X, y, *_ = load(s)
            Xp = np.einsum("kc,ect->ekt", W, X.astype(np.float64)).astype(np.float32)
            Xtr_list.append(Xp)
            ytr_list.append(y)
            del X
        Xtr = np.concatenate(Xtr_list, axis=0)
        ytr = np.concatenate(ytr_list, axis=0)
        del Xtr_list, ytr_list
        gc.collect()

        # Fit xDAWN + TangentSpace + LogisticRegression
        xd = XdawnCovariances(nfilter=4, estimator="oas")
        cov_tr = xd.fit_transform(Xtr.astype(np.float64), ytr)
        del Xtr
        gc.collect()
        ts = TangentSpace()
        Ztr = ts.fit_transform(cov_tr)
        del cov_tr
        gc.collect()
        lr = LogisticRegression(class_weight="balanced", max_iter=2000)
        lr.fit(Ztr, ytr)
        del Ztr, ytr
        gc.collect()

        # Predict on test subjects
        y_by_sub, p_by_sub = {}, {}
        for s in test_subs:
            X, y, *_ = load(s)
            Xp = np.einsum("kc,ect->ekt", W, X.astype(np.float64))
            cov_te = xd.transform(Xp)
            Zte = ts.transform(cov_te)
            y_by_sub[s] = y
            p_by_sub[s] = lr.predict_proba(Zte)[:, 1]
            del X, Xp, cov_te, Zte

        entry = eval_fold_preds(test_subs, y_by_sub, p_by_sub)
        entry["seconds"] = round(time.time() - t0, 1)
        res["folds"][fk] = entry
        json.dump(res, open(out_path, "w"), indent=2)
        fm = entry["fold_metrics"]
        print(f"[ML] {name} fold {k} (test={test_subs}) {entry['seconds']}s | "
              f"AUC={fm['ROC-AUC']:.3f} BA={fm['Balanced Accuracy']:.3f} "
              f"Rec={fm['Recall Target']:.3f} Prec={fm['Precision Target']:.3f} "
              f"F1={fm['Macro F1']:.3f} Acc={fm['Accuracy']:.3f}", flush=True)
        del xd, ts, lr
        gc.collect()


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    res_dir = os.path.join(here, "..", "results")
    os.makedirs(res_dir, exist_ok=True)
    args = sys.argv[1:]
    models = ALL_MODELS if (not args or args == ["all"]) else args
    feat_todo = [m for m in models if m in FEAT_MODELS]
    if feat_todo:
        print("Loading WinMean features for 40 subjects...", flush=True)
        F, Y = load_features_40()
        for m in feat_todo:
            run_feature_model(m, F, Y, res_dir, workers=3 if m == "SVM-RBF" else 1)
        del F, Y
        gc.collect()
    if "xDAWN+Riemann+LR" in models:
        run_xdawn_riemann(res_dir)
    print("CV_ML_DONE", flush=True)
