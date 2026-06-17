"""
Phase 5 — Spiking Neural Network on REAL Metal-Oxide-Sensor data
================================================================
The model class closest to MUI's neuromorphic ambitions and to the Imam & Cleland
NMI paper: instead of passing continuous activations, neurons communicate with
discrete **spikes over time**. We classify the 6 gases of the Vergara MOS dataset
(128 sensor features) with a hand-rolled **Leaky Integrate-and-Fire (LIF)** network
trained by **surrogate gradients** (BPTT), and compare it to the plain ANN.

Pure PyTorch, no snntorch — so every spiking mechanism is visible:

  1. RATE ENCODING — each (min-max scaled) sensor feature becomes a firing
     probability; over T timesteps we sample Bernoulli spike trains. "Spikes in."
  2. LIF NEURON — membrane potential integrates incoming current and leaks (×beta)
     each step; when it crosses threshold the neuron fires a spike and resets.
  3. SURROGATE GRADIENT — the spike (a hard step function) has zero gradient
     a.e., so on the backward pass we substitute a smooth sigmoid derivative.
     This is what makes a spiking net trainable with ordinary autograd.
  4. READOUT — the 6 output neurons are non-spiking leaky integrators; their
     accumulated membrane potential over T steps is the class logit.

What to expect (and to write in the report): on STATIC tabular data a well-tuned
ANN usually matches or slightly beats an SNN on raw accuracy — the SNN's real
payoffs are (a) energy efficiency (sparse spikes, neuromorphic hardware) and
(b) native one-shot online learning via STDP (the Imam & Cleland result). This
script demonstrates the SNN works on our modality and quantifies the accuracy
gap + the spike sparsity ("energy" proxy).

   python snn_sensor.py                 # SNN vs ANN on pooled Vergara data
   python snn_sensor.py --timesteps 30 --epochs 50
"""
import argparse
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
# DATA  (pool all 10 batches -> one stratified split; Phase-5 is about the model
# class, not drift — drift was Phase 4)
# ----------------------------------------------------------------------------
def load_pooled():
    from sklearn.datasets import load_svmlight_file
    from sklearn.model_selection import train_test_split
    Xs, ys = [], []
    for b in range(1, N_BATCHES + 1):
        X, y = load_svmlight_file(f"{DATA_DIR}/batch{b}.dat", n_features=N_FEATURES)
        Xs.append(X.toarray().astype(np.float32)); ys.append((y.astype(int) - 1))
    X = np.vstack(Xs); y = np.concatenate(ys)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y)
    return Xtr, ytr, Xte, yte


def minmax_fit(X):
    lo = X.min(0); hi = X.max(0); rng = np.where(hi - lo < 1e-8, 1.0, hi - lo)
    return lo, rng


def minmax_apply(X, lo, rng):
    return np.clip((X - lo) / rng, 0.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------------
# SPIKING MACHINERY
# ----------------------------------------------------------------------------
class SurrogateSpike(torch.autograd.Function):
    """Forward = Heaviside step (a real spike, 0/1). Backward = smooth sigmoid
    derivative (the 'surrogate'), so gradients can flow through the spike."""
    alpha = 5.0

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).float()

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        sig = torch.sigmoid(SurrogateSpike.alpha * x)
        return grad_out * SurrogateSpike.alpha * sig * (1 - sig)


spike_fn = SurrogateSpike.apply


def rate_encode(x01, T):
    """x01: [B,F] in [0,1] -> Bernoulli spike trains [T,B,F]."""
    return (torch.rand(T, *x01.shape, device=x01.device) < x01.unsqueeze(0)).float()


class SNN(nn.Module):
    """2 spiking LIF hidden layers + a leaky-integrator readout."""
    def __init__(self, in_dim=N_FEATURES, hidden=(256, 128), n_out=N_CLASSES,
                 beta=0.9, thr=1.0):
        super().__init__()
        h1, h2 = hidden
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc_out = nn.Linear(h2, n_out)
        self.beta, self.thr = beta, thr

    def forward(self, spikes):
        T, B, _ = spikes.shape
        dev = spikes.device
        u1 = torch.zeros(B, self.fc1.out_features, device=dev)
        u2 = torch.zeros(B, self.fc2.out_features, device=dev)
        out = torch.zeros(B, self.fc_out.out_features, device=dev)
        n_spikes = 0.0
        for t in range(T):
            u1 = self.beta * u1 + self.fc1(spikes[t])
            s1 = spike_fn(u1 - self.thr); u1 = u1 - s1 * self.thr   # fire + reset
            u2 = self.beta * u2 + self.fc2(s1)
            s2 = spike_fn(u2 - self.thr); u2 = u2 - s2 * self.thr
            out = self.beta * out + self.fc_out(s2)                # integrate (no spike)
            n_spikes = n_spikes + s1.sum().item() + s2.sum().item()
        return out / T, n_spikes / B           # logits, avg spikes/sample


# ----------------------------------------------------------------------------
# TRAIN / EVAL
# ----------------------------------------------------------------------------
def iterate(X, y, bs, shuffle, dev):
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), bs):
        b = idx[i:i + bs]
        yield X[b].to(dev), y[b].to(dev)


def train_snn(Xtr, ytr, dev, T, epochs, lr=1e-3, bs=256):
    torch.manual_seed(SEED)
    model = SNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr, dtype=torch.long)
    for ep in range(epochs):
        model.train(); tot = 0.0
        for xb, yb in iterate(Xt, yt, bs, True, dev):
            opt.zero_grad()
            logits, _ = model(rate_encode(xb, T))
            loss = F.cross_entropy(logits, yb)
            loss.backward(); opt.step(); tot += loss.item()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            print(f"  [SNN] epoch {ep+1:3d}/{epochs}  loss={tot:.3f}")
    return model


@torch.no_grad()
def eval_snn(model, X, y, dev, T, bs=512):
    model.eval()
    Xt = torch.tensor(X); yt = torch.tensor(y, dtype=torch.long)
    correct = 0; spk = 0.0; n = 0
    for xb, yb in iterate(Xt, yt, bs, False, dev):
        logits, s = model(rate_encode(xb, T))
        correct += (logits.argmax(1) == yb).sum().item(); spk += s * len(xb); n += len(xb)
    return correct / n, spk / n


def train_eval_ann(Xtr, ytr, Xte, yte, dev, epochs, lr=1e-3, bs=256):
    """Plain MLP baseline on z-scored features (its natural encoding)."""
    from continual_learning import MLP
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Xtr2 = sc.transform(Xtr).astype(np.float32); Xte2 = sc.transform(Xte).astype(np.float32)
    torch.manual_seed(SEED)
    model = MLP(in_dim=N_FEATURES, n_out=N_CLASSES).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    Xt = torch.tensor(Xtr2); yt = torch.tensor(ytr, dtype=torch.long)
    for ep in range(epochs):
        model.train()
        for xb, yb in iterate(Xt, yt, bs, True, dev):
            opt.zero_grad(); loss = F.cross_entropy(model(xb), yb)
            loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xte2).to(dev)).argmax(1).cpu().numpy()
    return float((pred == yte).mean())


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=25)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} | timesteps T={args.timesteps}")
    Xtr, ytr, Xte, yte = load_pooled()
    print(f"Pooled Vergara MOS data: train {len(Xtr)} | test {len(Xte)} | "
          f"{N_FEATURES} features | {N_CLASSES} gases")

    # SNN (rate-coded spikes in [0,1])
    lo, rng = minmax_fit(Xtr)
    Xtr_s = minmax_apply(Xtr, lo, rng); Xte_s = minmax_apply(Xte, lo, rng)
    print("\nTraining SNN (LIF + surrogate gradients) ...")
    snn = train_snn(Xtr_s, ytr, dev, args.timesteps, args.epochs)
    snn_acc, snn_spk = eval_snn(snn, Xte_s, yte, dev, args.timesteps)

    # ANN baseline
    print("\nTraining ANN/MLP baseline ...")
    ann_acc = train_eval_ann(Xtr, ytr, Xte, yte, dev, args.epochs)

    print("\n" + "=" * 60)
    print("  Phase 5 — SNN vs ANN on Vergara MOS gas-sensor data")
    print("=" * 60)
    print(f"  {'model':<22} {'test acc':>10}")
    print("  " + "-" * 56)
    print(f"  {'ANN / MLP':<22} {ann_acc:>10.4f}")
    print(f"  {'SNN (LIF, T=%d)' % args.timesteps:<22} {snn_acc:>10.4f}")
    print("=" * 60)
    print(f"  SNN spike sparsity: {snn_spk:.1f} spikes/sample across {args.timesteps} steps")
    print(f"  ({snn_spk/(args.timesteps*(256+128)):.1%} of hidden neurons fire per step — "
          f"sparse activity = the neuromorphic energy win)")
    print(f"  accuracy gap (ANN - SNN): {ann_acc - snn_acc:+.4f}")


if __name__ == "__main__":
    main()
