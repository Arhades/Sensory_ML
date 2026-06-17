"""
Phase 4 — Continual / incremental learning on REAL Metal-Oxide-Sensor data
===========================================================================
This is the first script aimed at MUI's actual modality: a Metal Oxide Sensor
(MOS) gas-sensor *array* — an E-Nose — not molecule SMILES. We use the Vergara
"Gas Sensor Array Drift" dataset (UCI #224): 13,910 measurements, 16 MOS sensors
× 8 features = 128 features, 6 gases, collected in 10 batches over 36 months. The
sensors physically *drift* over those months — the exact deployment problem MUI
faces: a model trained today degrades as the hardware ages.

The continual-learning question: can we keep an deployed E-Nose model accurate as
new data arrives over time, WITHOUT (a) retraining from scratch every time, or
(b) catastrophically forgetting earlier operating conditions?

Setup = DOMAIN-INCREMENTAL continual learning:
  * 10 tasks = the 10 time-ordered batches (same 6 gases throughout, drifting input).
  * Train through batch 1 -> 2 -> ... -> 10 sequentially.
  * After finishing batch i, test on EVERY batch j -> accuracy matrix R[i][j].
  * Base model is an MLP (= the company's ANN), so each strategy is literally
    "your ANN + a continual-learning wrapper."

Strategies compared (lower bound -> upper bound):
  frozen  : train once on batch 1, never update      (shows raw sensor drift)
  naive   : fine-tune on each new batch in sequence   (shows CATASTROPHIC FORGETTING)
  replay  : naive + a small reservoir buffer of past samples mixed into training
  ewc     : naive + Elastic Weight Consolidation (Fisher-weighted anchor penalty)
  joint   : retrain on ALL batches seen so far each step (upper bound; not incremental)

Metrics (after the final batch):
  ACC  = mean test accuracy over all 10 batches
  BWT  = backward transfer = mean_{j<10}(R[10][j] - R[j][j]); negative = forgetting

Adapting to MUI's own MOS data later: replace the loader — any stream of
(sensor_features, gas_label) measurements grouped into time-ordered "sessions"
plugs straight in; everything downstream is generic.

   python continual_learning.py                 # all strategies
   python continual_learning.py --epochs 60 --ewc_lambda 200
"""
import argparse
import copy
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
DATA_DIR = "data_sensor/Dataset"
N_FEATURES = 128
N_BATCHES = 10
N_CLASSES = 6


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
def load_batches(data_dir=DATA_DIR):
    """Return list of (X, y) per batch; y in 0..5. Fit one scaler on batch-1
    train stats (a realistic 'calibrate once at deployment' choice that leaves
    the drift intact so forgetting is observable)."""
    from sklearn.datasets import load_svmlight_file
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    raw = []
    for b in range(1, N_BATCHES + 1):
        X, y = load_svmlight_file(f"{data_dir}/batch{b}.dat", n_features=N_FEATURES)
        raw.append((X.toarray().astype(np.float32), (y.astype(int) - 1)))  # -> 0..5

    tasks = []
    for X, y in raw:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.3, random_state=SEED, stratify=y)
        tasks.append({"Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte})

    scaler = StandardScaler().fit(tasks[0]["Xtr"])
    for t in tasks:
        t["Xtr"] = scaler.transform(t["Xtr"]).astype(np.float32)
        t["Xte"] = scaler.transform(t["Xte"]).astype(np.float32)
    return tasks


# ----------------------------------------------------------------------------
# MODEL  (an MLP == the company's ANN)
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim=N_FEATURES, hidden=(256, 128), n_out=N_CLASSES, p=0.3):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(p)]
            d = h
        layers += [nn.Linear(d, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------------
# TRAIN HELPERS
# ----------------------------------------------------------------------------
def _batches(X, y, bs, shuffle, dev):
    n = len(X)
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for i in range(0, n, bs):
        b = idx[i:i + bs]
        yield X[b].to(dev), y[b].to(dev)


def train_on(model, X, y, dev, epochs, lr=1e-3, bs=128, ewc_terms=None,
             ewc_lambda=0.0):
    """SGD on (X,y). If ewc_terms is given, add the EWC quadratic penalty."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    Xt = torch.tensor(X); yt = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        for xb, yb in _batches(Xt, yt, bs, True, dev):
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            if ewc_terms:
                loss = loss + ewc_lambda * ewc_penalty(model, ewc_terms)
            loss.backward(); opt.step()


@torch.no_grad()
def accuracy(model, X, y, dev):
    model.eval()
    Xt = torch.tensor(X).to(dev)
    pred = model(Xt).argmax(1).cpu().numpy()
    return float((pred == y).mean())


def eval_all(model, tasks, dev):
    return np.array([accuracy(model, t["Xte"], t["yte"], dev) for t in tasks])


# ----------------------------------------------------------------------------
# EWC  (Elastic Weight Consolidation, Kirkpatrick et al. 2017)
# ----------------------------------------------------------------------------
def compute_fisher(model, X, y, dev, bs=128, max_samples=1500):
    """Diagonal empirical Fisher = mean over samples of (d log p(y|x)/dθ)^2.
    Big Fisher entries = weights that matter for this task -> protect them."""
    model.eval()
    if len(X) > max_samples:
        sel = np.random.RandomState(SEED).choice(len(X), max_samples, replace=False)
        X, y = X[sel], y[sel]
    Xt = torch.tensor(X); yt = torch.tensor(y, dtype=torch.long)
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    n_seen = 0
    for xb, yb in _batches(Xt, yt, bs, False, dev):
        for i in range(len(xb)):
            model.zero_grad()
            logp = F.log_softmax(model(xb[i:i + 1]), dim=1)
            logp[0, yb[i]].backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.detach() ** 2
            n_seen += 1
    return {n: f / max(n_seen, 1) for n, f in fisher.items()}


def ewc_penalty(model, ewc_terms):
    loss = 0.0
    cur = dict(model.named_parameters())
    for star, fisher in ewc_terms:          # one (params*, Fisher) per past task
        for n, p in cur.items():
            loss = loss + (fisher[n] * (p - star[n]) ** 2).sum()
    return 0.5 * loss


# ----------------------------------------------------------------------------
# STRATEGIES  — each returns the R matrix R[i][j] = acc on batch j after batch i
# ----------------------------------------------------------------------------
def run_strategy(name, tasks, dev, epochs, ewc_lambda, buffer_cap):
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = MLP().to(dev)
    R = np.zeros((len(tasks), len(tasks)))
    ewc_terms = []
    buf_X = np.empty((0, N_FEATURES), np.float32); buf_y = np.empty((0,), int)
    seen_X = np.empty((0, N_FEATURES), np.float32); seen_y = np.empty((0,), int)

    for i, t in enumerate(tasks):
        if name == "frozen":
            if i == 0:
                train_on(model, t["Xtr"], t["ytr"], dev, epochs)
            # else: do nothing — never update

        elif name == "naive":
            train_on(model, t["Xtr"], t["ytr"], dev, epochs)

        elif name == "replay":
            X = np.vstack([t["Xtr"], buf_X]); y = np.concatenate([t["ytr"], buf_y])
            train_on(model, X, y, dev, epochs)
            buf_X, buf_y = reservoir(buf_X, buf_y, t["Xtr"], t["ytr"], buffer_cap)

        elif name == "ewc":
            train_on(model, t["Xtr"], t["ytr"], dev, epochs,
                     ewc_terms=ewc_terms, ewc_lambda=ewc_lambda)
            star = {n: p.detach().clone() for n, p in model.named_parameters()}
            ewc_terms.append((star, compute_fisher(model, t["Xtr"], t["ytr"], dev)))

        elif name == "joint":
            seen_X = np.vstack([seen_X, t["Xtr"]]); seen_y = np.concatenate([seen_y, t["ytr"]])
            model = MLP().to(dev)                      # retrain from scratch (upper bound)
            torch.manual_seed(SEED)
            train_on(model, seen_X, seen_y, dev, epochs)

        R[i] = eval_all(model, tasks, dev)
    return R


def reservoir(buf_X, buf_y, X, y, cap, rng=np.random):
    """Reservoir-sample new task samples into a fixed-capacity buffer."""
    for k in range(len(X)):
        if len(buf_X) < cap:
            buf_X = np.vstack([buf_X, X[k:k + 1]]); buf_y = np.append(buf_y, y[k])
        else:
            j = rng.randint(0, len(buf_X) + k + 1)
            if j < cap:
                buf_X[j] = X[k]; buf_y[j] = y[k]
    return buf_X, buf_y


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--ewc_lambda", type=float, default=100.0)
    ap.add_argument("--buffer_cap", type=int, default=500)
    ap.add_argument("--strategies", default="frozen,naive,replay,ewc,joint")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}")
    tasks = load_batches()
    sizes = [len(t['Xtr']) for t in tasks]
    print(f"Loaded {N_BATCHES} MOS-sensor batches | train sizes {sizes} | "
          f"{N_FEATURES} features | {N_CLASSES} gases\n")

    summary = {}
    for name in args.strategies.split(","):
        print(f"running strategy: {name} ...", flush=True)
        R = run_strategy(name, tasks, dev, args.epochs, args.ewc_lambda, args.buffer_cap)
        T = len(tasks) - 1
        acc = R[T].mean()                                  # avg over all batches
        bwt = np.mean([R[T][j] - R[j][j] for j in range(T)])  # <0 = forgetting
        learn = np.mean([R[j][j] for j in range(len(tasks))]) # avg "just-learned" acc
        summary[name] = dict(R=R, ACC=acc, BWT=bwt, LEARN=learn)

    # ---- report ----
    print("\n" + "=" * 70)
    print("  Phase 4 — continual learning on Vergara MOS gas-sensor drift stream")
    print("=" * 70)
    print(f"  {'strategy':<10} {'final ACC':>10} {'BWT (forget)':>14} {'avg learned':>12}")
    print("  " + "-" * 66)
    for name, s in summary.items():
        print(f"  {name:<10} {s['ACC']:>10.4f} {s['BWT']:>+14.4f} {s['LEARN']:>12.4f}")
    print("=" * 70)
    print("  final ACC  = mean test acc over all 10 batches after the last batch")
    print("  BWT        = backward transfer; how much old-batch acc changed (<0 = forgot)")
    print("  avg learned= mean acc on each batch right after training on it (plasticity)")

    # final-row accuracy per batch, for the two key contrasts
    print("\n  Per-batch test accuracy after the FINAL batch (R[10][j]):")
    print(f"  {'strategy':<10} " + " ".join(f"b{j+1:>2}" for j in range(N_BATCHES)))
    for name in ("frozen", "naive", "replay", "ewc", "joint"):
        if name in summary:
            row = summary[name]["R"][-1]
            print(f"  {name:<10} " + " ".join(f"{v:4.2f}" for v in row))


if __name__ == "__main__":
    main()
