"""10-fold cross-subject CV for the 5 DL models (standard vs target only).
Subjects 1..40 are split into 10 folds of 4 test subjects each; subjects 41, 42 are skipped.
Fold k (0..9): test = [4k+1, 4k+2, 4k+3, 4k+4], train = remaining 36 subjects from 1..40.

Uses a disk-backed float32 memmap cache (../data/cache_40.dat) so peak RAM stays low (<500 MB)
while training on GPU with per-channel z-score computed strictly on the fold's 36 training subjects.

Usage:
  python cv_dl.py [MODEL ...]
  MODEL in EEGNet, Shallow, Deep4, Inception, Conformer, or 'all' (default).
"""
import os, sys, gc, copy, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from common import load, metrics, METRICS
from dl import build, dev

SUBS_40 = list(range(1, 41))
FOLDS = [SUBS_40[i:i + 4] for i in range(0, 40, 4)]
ALL_MODELS = ["EEGNet", "Shallow", "Deep4", "Inception", "Conformer"]


def ensure_memmap(data_dir):
    dat_path = os.path.join(data_dir, "cache_40.dat")
    meta_path = os.path.join(data_dir, "cache_40_meta.json")
    if os.path.exists(dat_path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        X_mm = np.memmap(dat_path, dtype=np.float32, mode="r", shape=tuple(meta["shape"]))
        y_all = np.array(meta["y"], dtype=np.int64)
        return X_mm, y_all, meta["ranges"]

    print("Building float32 memmap cache for subjects 1..40...", flush=True)
    # Pass 1: count total trials
    counts = {}
    nch, nt = None, None
    for s in SUBS_40:
        X, y, *_ = load(s)
        counts[s] = len(y)
        nch, nt = X.shape[1], X.shape[2]
        del X, y
    total = sum(counts.values())
    tmp_path = dat_path + ".tmp"
    X_mm = np.memmap(tmp_path, dtype=np.float32, mode="w+", shape=(total, nch, nt))
    y_all = np.empty(total, dtype=np.int64)
    ranges = {}
    pos = 0
    for s in SUBS_40:
        X, y, *_ = load(s)
        n = len(y)
        X_mm[pos:pos + n] = X.astype(np.float32)
        y_all[pos:pos + n] = y
        ranges[str(s)] = [pos, pos + n]
        pos += n
        del X, y
    X_mm.flush()
    del X_mm
    os.replace(tmp_path, dat_path)
    meta = {"shape": [total, nch, nt], "ranges": ranges, "y": y_all.tolist()}
    json.dump(meta, open(meta_path, "w"))
    print(f"Memmap cache ready: shape={(total, nch, nt)}", flush=True)
    X_mm = np.memmap(dat_path, dtype=np.float32, mode="r", shape=(total, nch, nt))
    return X_mm, y_all, ranges


def compute_train_stats(X_mm, train_subs, ranges):
    nch = X_mm.shape[1]
    nt = X_mm.shape[2]
    s1 = np.zeros(nch, dtype=np.float64)
    n_tot = 0
    for s in train_subs:
        a, b = ranges[str(s)]
        blk = np.asarray(X_mm[a:b], dtype=np.float64)
        s1 += blk.sum(axis=(0, 2))
        n_tot += (b - a) * nt
    mu = s1 / n_tot
    s2 = np.zeros(nch, dtype=np.float64)
    for s in train_subs:
        a, b = ranges[str(s)]
        blk = np.asarray(X_mm[a:b], dtype=np.float64)
        s2 += ((blk - mu[None, :, None]) ** 2).sum(axis=(0, 2))
    sd = np.sqrt(s2 / n_tot) + 1e-8
    return mu.astype(np.float32)[None, :, None], sd.astype(np.float32)[None, :, None]


def predict_sub_indices(model, X_mm, sub_idx_list, mu_t, sd_t, bs=128):
    """Predict on list of (sub, sorted_global_indices) using contiguous per-subject reads."""
    model.eval()
    out = []
    use_amp = (dev == "cuda")
    with torch.no_grad():
        for a, b, rel_idx in sub_idx_list:
            blk = np.array(X_mm[a:b], dtype=np.float32, copy=True)[rel_idx]
            for i in range(0, len(blk), bs):
                xb = torch.from_numpy(blk[i:i + bs]).to(dev)
                xb = (xb - mu_t) / sd_t
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(xb)
                out.append(torch.softmax(logits.float(), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def fit_predict_fold(name, X_mm, y_all, train_subs, test_subs, ranges, epochs=20, lr=1e-3, bs=64, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    mu, sd = compute_train_stats(X_mm, train_subs, ranges)
    mu_t = torch.from_numpy(mu).to(dev)
    sd_t = torch.from_numpy(sd).to(dev)

    # Split each training subject 85/15 stratified so reads stay contiguous per subject
    rng = np.random.default_rng(seed)
    tr_rel, val_rel = {}, {}
    y_a_all, y_b_all = [], []
    for s in train_subs:
        a, b = ranges[str(s)]
        ys = y_all[a:b]
        loc_tr, loc_val = train_test_split(np.arange(b - a), test_size=0.15, stratify=ys, random_state=seed)
        loc_tr.sort()
        loc_val.sort()
        tr_rel[s] = (a, b, loc_tr)
        val_rel[s] = (a, b, loc_val)
        y_a_all.append(ys[loc_tr])
        y_b_all.append(ys[loc_val])
    y_a_cat = np.concatenate(y_a_all)
    y_b_cat = np.concatenate(y_b_all)
    val_list = [val_rel[s] for s in train_subs]

    model = build(name, X_mm.shape[1], X_mm.shape[2]).to(dev)
    w = torch.tensor(len(y_a_cat) / (2 * np.bincount(y_a_cat)), dtype=torch.float32).to(dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    use_amp = (dev == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, bst = -1.0, None
    subs_arr = list(train_subs)
    chunk_size = 4  # 4 subjects (~2000 trials, ~250 MB) read contiguously, shuffled in RAM
    for ep in range(epochs):
        model.train()
        rng.shuffle(subs_arr)
        for ci in range(0, len(subs_arr), chunk_size):
            c_subs = subs_arr[ci:ci + chunk_size]
            xs, ys_c = [], []
            for s in c_subs:
                a, b, loc = tr_rel[s]
                xs.append(np.array(X_mm[a:b], dtype=np.float32, copy=True)[loc])
                ys_c.append(y_all[a:b][loc])
            X_buf = np.concatenate(xs, axis=0)
            y_buf = np.concatenate(ys_c, axis=0)
            del xs, ys_c
            perm = rng.permutation(len(y_buf))
            for i in range(0, len(perm), bs):
                p = perm[i:i + bs]
                if len(p) < 2:
                    continue
                xb = torch.from_numpy(X_buf[p]).to(dev)
                xb = (xb - mu_t) / sd_t
                yb_t = torch.from_numpy(y_buf[p]).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = lossf(model(xb), yb_t)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            del X_buf, y_buf
        val_p = predict_sub_indices(model, X_mm, val_list, mu_t, sd_t)
        s_auc = roc_auc_score(y_b_cat, val_p)
        if s_auc > best:
            best, bst = s_auc, copy.deepcopy(model.state_dict())

    model.load_state_dict(bst)
    y_by_sub, p_by_sub = {}, {}
    for s in test_subs:
        a, b = ranges[str(s)]
        y_by_sub[s] = y_all[a:b]
        p_by_sub[s] = predict_sub_indices(model, X_mm, [(a, b, np.arange(b - a))], mu_t, sd_t)

    del model, opt, bst, mu_t, sd_t, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return y_by_sub, p_by_sub


def eval_fold_preds(test_subs, y_by_sub, p_by_sub):
    y_all = np.concatenate([y_by_sub[s] for s in test_subs])
    p_all = np.concatenate([p_by_sub[s] for s in test_subs])
    fold_m = {k: float(v) for k, v in metrics(y_all, p_all).items()}
    per_sub = {str(s): {k: float(v) for k, v in metrics(y_by_sub[s], p_by_sub[s]).items()} for s in test_subs}
    return {"test_subjects": test_subs, "fold_metrics": fold_m, "per_subject": per_sub}


def run_dl_model(name, X_mm, y_all, ranges, res_dir, epochs=20):
    out_path = os.path.join(res_dir, f"cv_dl_{name}.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"model": name, "type": "DL", "epochs": epochs, "folds": {}}
    for k, test_subs in enumerate(FOLDS):
        fk = str(k)
        if fk in res["folds"]:
            continue
        t0 = time.time()
        train_subs = [s for s in SUBS_40 if s not in test_subs]
        y_by_sub, p_by_sub = fit_predict_fold(name, X_mm, y_all, train_subs, test_subs, ranges, epochs=epochs, seed=k)
        entry = eval_fold_preds(test_subs, y_by_sub, p_by_sub)
        entry["seconds"] = round(time.time() - t0, 1)
        res["folds"][fk] = entry
        json.dump(res, open(out_path, "w"), indent=2)
        fm = entry["fold_metrics"]
        print(f"[DL:{dev}] {name} fold {k} (test={test_subs}) {entry['seconds']}s | "
              f"AUC={fm['ROC-AUC']:.3f} BA={fm['Balanced Accuracy']:.3f} "
              f"Rec={fm['Recall Target']:.3f} Prec={fm['Precision Target']:.3f} "
              f"F1={fm['Macro F1']:.3f} Acc={fm['Accuracy']:.3f}", flush=True)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(here, "..", "data")
    res_dir = os.path.join(here, "..", "results")
    os.makedirs(res_dir, exist_ok=True)
    args = sys.argv[1:]
    models = ALL_MODELS if (not args or args == ["all"]) else args
    X_mm, y_all, ranges = ensure_memmap(data_dir)
    for m in models:
        run_dl_model(m, X_mm, y_all, ranges, res_dir, epochs=20)
    print("CV_DL_DONE", flush=True)
