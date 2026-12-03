"""Feed-forward network (Bishop ch. 5) in plain NumPy on precomputed image features.
--hidden 0 is softmax regression (Bishop 4.3.4). Writes metrics.json, history.csv and predictions.csv to --out.

    python -m kudzu.mlp.numpy_mlp --features data/features/effnet.npz --hidden 256 --out runs/mlp_numpy
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def load_features(path):
    d = np.load(path)
    return d["X"].astype(np.float64), d["y"], d["split"], [str(c) for c in d["classes"]]


def standardize(X, split):
    # statistics from train only, so val/test stay unseen
    train = X[split == "train"]
    return (X - train.mean(0)) / np.maximum(train.std(0), 1e-8)


def init_params(sizes, rng):
    # He init: Var(w) = 2 / fan_in keeps ReLU activations at the same scale layer to layer
    return [(rng.normal(0, np.sqrt(2 / m), (m, n)), np.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


def forward(params, X):
    """Class probabilities, plus the input to every layer (backprop needs them)."""
    inputs = [X]
    for W, b in params[:-1]:
        inputs.append(np.maximum(inputs[-1] @ W + b, 0))
    W, b = params[-1]
    a = inputs[-1] @ W + b
    p = np.exp(a - a.max(1, keepdims=True))  # softmax is shift-invariant; this avoids overflow
    return p / p.sum(1, keepdims=True), inputs


def loss_and_grads(params, X, y, weight_decay):
    p, inputs = forward(params, X)
    n = len(y)
    # E = -1/N sum ln y_{n,t_n} + lambda/2 sum ||W||^2   (4.108, 5.112; biases not penalized)
    loss = -np.log(p[np.arange(n), y]).mean() + weight_decay / 2 * sum((W ** 2).sum() for W, _ in params)
    delta = p.copy()
    delta[np.arange(n), y] -= 1
    delta /= n  # output units: delta_k = (y_k - t_k) / N   (5.54)
    grads = [None] * len(params)
    for i in reversed(range(len(params))):
        W = params[i][0]
        grads[i] = (inputs[i].T @ delta + weight_decay * W, delta.sum(0))  # dE/dw_ji = delta_j z_i   (5.53)
        if i:
            delta = (delta @ W.T) * (inputs[i] > 0)  # delta_j = h'(a_j) sum_k w_kj delta_k   (5.56)
    return loss, grads


def grad_check(params, X, y, weight_decay, rng, n=50, eps=1e-5):
    """Largest relative error between backprop and central differences over n random parameters."""
    _, grads = loss_and_grads(params, X, y, weight_decay)
    pairs = [(p, g) for layer, glayer in zip(params, grads) for p, g in zip(layer, glayer)]
    worst = 0.0
    for _ in range(n):
        p, g = pairs[rng.integers(len(pairs))]
        i = tuple(rng.integers(p.shape))
        old = p[i]
        p[i] = old + eps
        up = loss_and_grads(params, X, y, weight_decay)[0]
        p[i] = old - eps
        down = loss_and_grads(params, X, y, weight_decay)[0]
        p[i] = old
        numeric = (up - down) / (2 * eps)
        worst = max(worst, abs(numeric - g[i]) / max(abs(numeric) + abs(g[i]), 1e-12))
    return worst


def train(X, y, split, hidden, lr, weight_decay, epochs, batch_size, seed):
    """Mini-batch SGD; returns the parameters from the epoch with the lowest validation loss."""
    rng = np.random.default_rng(seed)
    X_tr, y_tr = X[split == "train"], y[split == "train"]
    X_va, y_va = X[split == "val"], y[split == "val"]
    k = int(y.max()) + 1
    params = init_params([X.shape[1], hidden, k] if hidden else [X.shape[1], k], rng)
    best, best_loss, history = params, np.inf, []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y_tr))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            _, grads = loss_and_grads(params, X_tr[idx], y_tr[idx], weight_decay)
            # new arrays every step, so `best` below never gets overwritten in place
            params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]

        # weight_decay=0 gives the cross-entropy alone, so train and val are comparable
        train_loss = loss_and_grads(params, X_tr, y_tr, 0)[0]
        val_loss = loss_and_grads(params, X_va, y_va, 0)[0]
        val_acc = (forward(params, X_va)[0].argmax(1) == y_va).mean()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch:3d}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  val acc {val_acc:.4f}")
        if val_loss < best_loss:
            best, best_loss = params, val_loss
    return best, history


def evaluate(params, X, y, split, classes, positive="kudzu"):
    """Test metrics; the positive-class threshold is the one that maximizes F1 on val."""
    p, _ = forward(params, X)
    k = classes.index(positive)
    val, test = split == "val", split == "test"

    s, t = p[val, k], y[val] == k
    candidates = np.unique(s)
    pred = s >= candidates[:, None]  # one row of predictions per candidate threshold
    f1 = 2 * (pred & t).sum(1) / (pred.sum(1) + t.sum())  # F1 = 2TP / (2TP + FP + FN)
    threshold = float(candidates[np.argmax(f1)])

    s, t = p[test, k], y[test] == k
    pred = s >= threshold
    tp = (pred & t).sum()
    return {
        "accuracy": float((p[test].argmax(1) == y[test]).mean()),
        "average_precision": float(average_precision_score(t, s)),
        "threshold": threshold,
        "precision": float(tp / pred.sum()),
        "recall": float(tp / t.sum()),
        "f1": float(2 * tp / (pred.sum() + t.sum())),
    }


def parse_args(out):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True, help=".npz with X, y, split, classes")
    parser.add_argument("--hidden", type=int, default=256, help="hidden units; 0 = softmax regression")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=out)
    return parser.parse_args()


def main():
    args = parse_args("runs/mlp_numpy")
    X, y, split, classes = load_features(args.features)
    X = standardize(X, split)

    rng = np.random.default_rng(args.seed)
    sizes = [X.shape[1], args.hidden, len(classes)] if args.hidden else [X.shape[1], len(classes)]
    batch = np.flatnonzero(split == "train")[:32]
    error = grad_check(init_params(sizes, rng), X[batch], y[batch], args.weight_decay, rng)
    print(f"gradient check: max relative error {error:.2e}")

    params, history = train(X, y, split, args.hidden, args.lr, args.weight_decay,
                            args.epochs, args.batch_size, args.seed)
    metrics = {**evaluate(params, X, y, split, classes), **vars(args), "grad_check_error": error}
    print(json.dumps(metrics, indent=2))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    test = split == "test"
    with open(out / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", *classes])
        writer.writerows([classes[t], *row] for t, row in zip(y[test], forward(params, X[test])[0]))


if __name__ == "__main__":
    main()
