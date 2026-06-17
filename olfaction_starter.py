"""
Olfaction ML Starter — Scentience / MUI Robotics
=================================================
Predict 138 odor descriptors from a molecule's SMILES string.

Dataset : data/leffingwell-goodscent-merge-dataset.csv
          col 0  = nonStereoSMILES (input)
          col 1  = descriptors (semicolon text, human-readable; not used as feature)
          col 2+ = 138 binary odor-descriptor labels (the targets)

Pipeline:
   1. SMILES  -> numeric features  (RDKit Morgan fingerprint + physchem descriptors)
   2. Iterative-stratified train/val/test split (multi-label aware)
   3. Random Forest  multi-label baseline
   4. ANN (MLP)      multi-label baseline  (PyTorch)
   5. Gaussian feature-space augmentation (Part 2)
      - jitter   : additive noise on all train samples
      - minority : Gaussian oversampling of rare-label samples
      - mlsmote  : Multi-Label SMOTE — interpolates minority neighbours
   6. Multi-label metrics: macro/micro AUROC, macro/micro F1, mAP, Hamming loss
      + rare-label vs common-label F1 breakdown

Install:
   pip install rdkit scikit-learn numpy pandas torch iterative-stratification scikit-multilearn
Run:
   python olfaction_starter.py --model both --augment none
   python olfaction_starter.py --model both --tune              # Phase 2.6 threshold tuning
   python olfaction_starter.py --model rf   --augment mlsmote --compare
"""

import argparse
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 0. CONFIG
# ----------------------------------------------------------------------------
DATA_PATH = "../github_repo/data/leffingwell-goodscent-merge-dataset.csv"
SMILES_COL = "nonStereoSMILES"
DESC_TEXT_COL = "descriptors"
MORGAN_BITS = 1024
MORGAN_RADIUS = 2      # ECFP4
SEED = 42
np.random.seed(SEED)


# ----------------------------------------------------------------------------
# 1. FEATURIZATION
# ----------------------------------------------------------------------------
def featurize(smiles_list):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, rdFingerprintGenerator
    from rdkit.DataStructs import ConvertToNumpyArray

    desc_fns = [
        Descriptors.MolWt, Crippen.MolLogP, Descriptors.TPSA,
        Descriptors.NumHAcceptors, Descriptors.NumHDonors,
        Descriptors.NumRotatableBonds, Descriptors.RingCount,
        Descriptors.FractionCSP3, Descriptors.NumAromaticRings,
        Descriptors.HeavyAtomCount,
    ]

    # New MorganGenerator API (replaces deprecated GetMorganFingerprintAsBitVect).
    # Build the generator once, reuse it for every molecule.
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)

    fps, phys, keep = [], [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = morgan_gen.GetFingerprint(mol)
        arr = np.zeros((MORGAN_BITS,), dtype=np.int8)
        ConvertToNumpyArray(fp, arr)
        fps.append(arr)
        phys.append([fn(mol) for fn in desc_fns])
        keep.append(i)

    X = np.hstack([np.array(fps, dtype=np.float32),
                   np.array(phys, dtype=np.float32)])
    return X, np.array(keep)


# ----------------------------------------------------------------------------
# 2. SPLIT (multi-label stratified) due to the little amount of data, we want to split rare labels more evenly
# ----------------------------------------------------------------------------
def split(X, Y, test_frac=0.15, val_frac=0.15):
    from skmultilearn.model_selection import iterative_train_test_split
    X_tmp, Y_tmp, X_te, Y_te = iterative_train_test_split(X, Y, test_size=test_frac)
    rel = val_frac / (1 - test_frac)
    X_tr, Y_tr, X_va, Y_va = iterative_train_test_split(X_tmp, Y_tmp, test_size=rel)
    return X_tr, Y_tr, X_va, Y_va, X_te, Y_te


# ----------------------------------------------------------------------------
# 3. AUGMENTATION  — feature space only, never on SMILES
# ----------------------------------------------------------------------------
def mlsmote(X_min, Y_min, n_synthetic, k=5):
    """Multi-Label SMOTE: interpolate between minority samples in feature space.

    For each synthetic point:
      - pick a random minority head sample i
      - pick a random k-NN neighbour j of i
      - new X = X_i + alpha * (X_j - X_i),  alpha ~ Uniform(0,1)
      - new Y = majority vote over {head + k neighbours}

    Interpolation stays closer to the real data manifold than pure Gaussian
    noise, which matters for the binary Morgan fingerprint dimensions.
    """
    from sklearn.neighbors import NearestNeighbors

    k_actual = min(k, len(X_min) - 1)
    if k_actual < 1:
        return (np.empty((0, X_min.shape[1]), dtype=np.float32),
                np.empty((0, Y_min.shape[1]), dtype=np.int8))

    nbrs = NearestNeighbors(n_neighbors=k_actual + 1).fit(X_min)
    _, nbr_idx = nbrs.kneighbors(X_min)   # col 0 = self

    X_syn, Y_syn = [], []
    for _ in range(n_synthetic):
        i = np.random.randint(len(X_min))
        j_pos = np.random.randint(1, k_actual + 1)
        j = nbr_idx[i, j_pos]

        alpha = np.random.random()
        x_new = X_min[i] + alpha * (X_min[j] - X_min[i])

        # majority vote: head + its k neighbours
        all_labels = np.vstack([Y_min[i], Y_min[nbr_idx[i, 1:]]])
        y_new = (all_labels.mean(axis=0) >= 0.5).astype(np.int8)

        X_syn.append(x_new)
        Y_syn.append(y_new)

    return np.array(X_syn, dtype=np.float32), np.array(Y_syn, dtype=np.int8)


def gaussian_augment(X, Y, mode="jitter", factor=1.0, sigma=0.05):
    """Expand the TRAIN set only. Three strategies:

    'jitter'  : X' = X + N(0, sigma*std) for all training samples
    'minority': Gaussian oversampling of samples carrying a rare label (freq < median)
    'mlsmote' : Multi-Label SMOTE on the minority pool

    NEVER call this on val or test.
    """
    if mode == "none":
        return X, Y

    freq = Y.sum(axis=0)
    rare_labels = np.where(freq < np.median(freq))[0]
    minority_mask = Y[:, rare_labels].sum(axis=1) > 0
    minority_idx = np.where(minority_mask)[0]

    if mode == "mlsmote":
        n_synthetic = int(len(minority_idx) * factor)
        if n_synthetic == 0:
            print("  [mlsmote] minority pool is empty — skipping")
            return X, Y
        X_syn, Y_syn = mlsmote(X[minority_idx], Y[minority_idx],
                               n_synthetic=n_synthetic)
        return np.vstack([X, X_syn]), np.vstack([Y, Y_syn])

    std = X.std(axis=0, keepdims=True)
    n_new = int(len(X) * factor)
    pool = minority_idx if mode == "minority" else np.arange(len(X))
    idx = np.random.choice(pool, size=n_new, replace=True)
    noise = np.random.normal(0.0, sigma, size=(n_new, X.shape[1])) * std
    return np.vstack([X, X[idx] + noise]), np.vstack([Y, Y[idx]])


# ----------------------------------------------------------------------------
# 4a. RANDOM FOREST
# ----------------------------------------------------------------------------
def train_rf(X_tr, Y_tr):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.multioutput import MultiOutputClassifier
    base = RandomForestClassifier(
        n_estimators=300, max_depth=None, n_jobs=-1,
        class_weight="balanced", random_state=SEED)
    clf = MultiOutputClassifier(base, n_jobs=-1)
    clf.fit(X_tr, Y_tr)
    return clf


def rf_proba(clf, X):
    probs = clf.predict_proba(X)
    return np.column_stack([p[:, 1] if p.shape[1] == 2 else p[:, 0] for p in probs])


# ----------------------------------------------------------------------------
# 4b. ANN (MLP)
# ----------------------------------------------------------------------------
def train_ann(X_tr, Y_tr, X_va, Y_va, epochs=40, lr=1e-3, hidden=(512, 256)):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    print("\n  [training ANN — epoch/loss below belong to the ANN, not the RF]")

    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    Xtr = (X_tr - mu) / sd
    Xva = (X_va - mu) / sd

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    Ytr = torch.tensor(Y_tr, dtype=torch.float32, device=dev)
    Xva = torch.tensor(Xva, dtype=torch.float32, device=dev)

    layers, d = [], X_tr.shape[1]
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(0.3)]
        d = h
    layers += [nn.Linear(d, Y_tr.shape[1])]
    net = nn.Sequential(*layers).to(dev)

    pos = Y_tr.sum(0); neg = len(Y_tr) - pos
    pos_weight = torch.tensor(neg / (pos + 1e-6), dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)

    bs = 256
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        epoch_loss = 0.0
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[b]), Ytr[b])
            loss.backward(); opt.step()
            epoch_loss += loss.item()
        if (ep + 1) % 10 == 0:
            print(f"  epoch {ep+1:3d}/{epochs}  loss={epoch_loss:.4f}")
    net.eval()
    with torch.no_grad():
        proba = torch.sigmoid(net(Xva)).cpu().numpy()
    return net, (mu, sd), proba


def ann_proba(net, norm, X):
    import torch
    mu, sd = norm
    dev = next(net.parameters()).device
    Xn = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xn)).cpu().numpy()


# ----------------------------------------------------------------------------
# 5. METRICS
# ----------------------------------------------------------------------------
def evaluate(Y_true, Y_score, thr=0.5, name=""):
    """Full multi-label metrics + rare vs common label F1 breakdown.

    rare  = labels whose test-set frequency is below the median observed frequency.
    The Phase 2 goal: augmentation should lift rare_F1 without hurting common_F1.
    """
    from sklearn.metrics import (roc_auc_score, f1_score,
                                 average_precision_score, hamming_loss)
    Y_pred = (Y_score >= thr).astype(int)
    keep = Y_true.sum(0) > 0

    out = {
        "macro_AUROC": roc_auc_score(Y_true[:, keep], Y_score[:, keep], average="macro"),
        "micro_AUROC": roc_auc_score(Y_true[:, keep], Y_score[:, keep], average="micro"),
        "macro_F1":    f1_score(Y_true, Y_pred, average="macro",  zero_division=0),
        "micro_F1":    f1_score(Y_true, Y_pred, average="micro",  zero_division=0),
        "mAP":         average_precision_score(Y_true[:, keep], Y_score[:, keep], average="macro"),
        "hamming":     hamming_loss(Y_true, Y_pred),
    }

    # rare / common breakdown
    f1_per = f1_score(Y_true, Y_pred, average=None, zero_division=0)
    freq = Y_true.sum(axis=0)
    valid = freq > 0
    rare_thresh = float(np.median(freq[valid])) if valid.any() else 0.0
    rare_mask   = (freq < rare_thresh) & valid
    common_mask = (freq >= rare_thresh) & valid
    out["rare_F1"]   = float(np.mean(f1_per[rare_mask]))   if rare_mask.any()   else float("nan")
    out["common_F1"] = float(np.mean(f1_per[common_mask])) if common_mask.any() else float("nan")

    print(f"\n=== {name} ===")
    for k, v in out.items():
        print(f"  {k:12s}: {v:.4f}")
    print(f"  (rare={rare_mask.sum()} labels with test-freq < {rare_thresh:.0f}  |  "
          f"common={common_mask.sum()} labels)")
    return out


def tune_thresholds(Y_va, S_va, grid=None, min_pos=1):
    """Phase 2.6 — pick a per-label decision threshold that maximizes F1 on the
    VALIDATION set, then apply it to test.

    The fixed 0.5 cutoff is wrong for imbalanced multi-label data: a rare label
    whose scores rarely exceed 0.5 gets zero recall. Tuning one threshold per
    label on val is the standard free F1 win — no new data, no retraining.

    Discipline (same as augmentation): tune on VAL ONLY, never on test.
    Labels with < min_pos positives in val have nothing to tune on -> keep 0.5.
    Returns a (n_labels,) float array of thresholds.
    """
    from sklearn.metrics import f1_score
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)
    n_labels = Y_va.shape[1]
    thr = np.full(n_labels, 0.5, dtype=np.float32)
    for j in range(n_labels):
        if Y_va[:, j].sum() < min_pos:
            continue
        yj, sj = Y_va[:, j], S_va[:, j]
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            f1 = f1_score(yj, (sj >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thr[j] = best_t
    return thr


def print_comparison_table(baseline, augmented, aug_label,
                           col_a="augmented", title="Phase 2 comparison"):
    """Side-by-side before/after diff table — the Phase 2 deliverable."""
    keys = ["macro_AUROC", "micro_AUROC", "macro_F1", "micro_F1",
            "mAP", "hamming", "rare_F1", "common_F1"]
    width = 62
    print(f"\n{'=' * width}")
    print(f"  {title}: baseline  vs  {aug_label}")
    print(f"{'=' * width}")
    print(f"  {'metric':<14}  {'baseline':>10}  {col_a:>10}  {'delta':>10}")
    print(f"  {'-' * (width - 2)}")
    for k in keys:
        b = baseline.get(k, float("nan"))
        a = augmented.get(k, float("nan"))
        delta = a - b
        sign = "+" if delta >= 0 else ""
        # for hamming lower is better, so flip the arrow
        if k == "hamming":
            arrow = "^ better" if delta < 0 else ("v worse" if delta > 0 else "-")
        else:
            arrow = "^ better" if delta > 0 else ("v worse" if delta < 0 else "-")
        print(f"  {k:<14}  {b:>10.4f}  {a:>10.4f}  {sign}{delta:>8.4f}  {arrow}")
    print(f"{'=' * width}")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",    default=DATA_PATH)
    ap.add_argument("--model",   choices=["rf", "ann", "both"], default="both")
    ap.add_argument("--augment", choices=["none", "jitter", "minority", "mlsmote"],
                    default="none")
    ap.add_argument("--aug_factor", type=float, default=1.0)
    ap.add_argument("--epochs",  type=int, default=40)
    ap.add_argument("--compare", action="store_true",
                    help="Train baseline (no aug) then re-train with --augment; "
                         "print side-by-side diff table. Requires --augment != none.")
    ap.add_argument("--tune", action="store_true",
                    help="Phase 2.6: tune a per-label decision threshold on the "
                         "validation set and report test metrics at fixed 0.5 vs tuned.")
    args = ap.parse_args()

    # --- load & featurize (done once regardless of --compare) ---
    df = pd.read_csv(args.data)
    label_cols = [c for c in df.columns if c not in (SMILES_COL, DESC_TEXT_COL)]
    print(f"Loaded {len(df)} molecules, {len(label_cols)} labels.")

    X, keep = featurize(df[SMILES_COL].tolist())
    Y = df.loc[keep, label_cols].to_numpy(dtype=np.int8)
    print(f"Featurized: X={X.shape}  Y={Y.shape}  "
          f"(dropped {len(df)-len(keep)} unparseable SMILES)")

    X_tr, Y_tr, X_va, Y_va, X_te, Y_te = split(X, Y)
    print(f"Split -> train {X_tr.shape[0]} | val {X_va.shape[0]} | test {X_te.shape[0]}")

    def _tuned_report(S_va, S_te, base_res, model_label, tag):
        """Tune thresholds on val, re-score test, print fixed-vs-tuned diff."""
        thr = tune_thresholds(Y_va, S_va)
        tuned = evaluate(Y_te, S_te, thr=thr,
                         name=f"{model_label} (test, tuned thr) [{tag}]")
        print_comparison_table(base_res, tuned,
                               aug_label=f"per-label tuned thresholds [{model_label}]",
                               col_a="tuned", title="Phase 2.6 threshold tuning")
        return tuned

    def run_models(X_train, Y_train, tag):
        results = {}
        if args.model in ("rf", "both"):
            rf = train_rf(X_train, Y_train)
            S_te = rf_proba(rf, X_te)
            results["rf"] = evaluate(Y_te, S_te, name=f"Random Forest (test) [{tag}]")
            if args.tune:
                results["rf_tuned"] = _tuned_report(
                    rf_proba(rf, X_va), S_te, results["rf"], "Random Forest", tag)
        if args.model in ("ann", "both"):
            net, norm, S_va = train_ann(X_train, Y_train, X_va, Y_va, epochs=args.epochs)
            S_te = ann_proba(net, norm, X_te)
            results["ann"] = evaluate(Y_te, S_te, name=f"ANN / MLP (test) [{tag}]")
            if args.tune:
                results["ann_tuned"] = _tuned_report(
                    S_va, S_te, results["ann"], "ANN / MLP", tag)
        return results

    if args.compare and args.augment != "none":
        print("\n[COMPARE] Pass 1 — baseline (no augmentation)")
        baseline = run_models(X_tr, Y_tr, "baseline")

        before = len(X_tr)
        X_tr_aug, Y_tr_aug = gaussian_augment(
            X_tr, Y_tr, mode=args.augment, factor=args.aug_factor)
        print(f"\n[COMPARE] Pass 2 — {args.augment}  "
              f"(train {before} -> {len(X_tr_aug)})")
        augmented = run_models(X_tr_aug, Y_tr_aug, args.augment)

        for key in baseline:
            print_comparison_table(
                baseline[key], augmented[key],
                aug_label=f"{args.augment} factor={args.aug_factor} "
                          f"[{key.upper()}]")
    else:
        if args.augment != "none":
            before = len(X_tr)
            X_tr, Y_tr = gaussian_augment(
                X_tr, Y_tr, mode=args.augment, factor=args.aug_factor)
            print(f"Augment ({args.augment}): train {before} -> {len(X_tr)}")
        run_models(X_tr, Y_tr, args.augment)


if __name__ == "__main__":
    main()
