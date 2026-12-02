"""PyTorch reference for kudzu.mlp.numpy_mlp: same network, init, data, batches and SGD, with autograd for the gradients.

    python -m kudzu.mlp.torch_mlp --features data/features/effnet.npz --hidden 256 --out runs/mlp_torch
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kudzu.mlp.numpy_mlp import evaluate, init_params, load_features, parse_args, standardize


def logits(params, X):
    for W, b in params[:-1]:
        X = torch.relu(X @ W + b)
    W, b = params[-1]
    return X @ W + b


def main():
    args = parse_args("runs/mlp_torch")
    X, y, split, classes = load_features(args.features)
    X = standardize(X, split)

    # same seed and same draws as numpy_mlp.train, so init and batch order match exactly
    rng = np.random.default_rng(args.seed)
    sizes = [X.shape[1], args.hidden, len(classes)] if args.hidden else [X.shape[1], len(classes)]
    params = [(torch.tensor(W, requires_grad=True), torch.tensor(b, requires_grad=True))
              for W, b in init_params(sizes, rng)]
    optimizer = torch.optim.SGD([t for layer in params for t in layer], lr=args.lr)
    X_t, y_t = torch.tensor(X), torch.tensor(y)
    train_idx, val = np.flatnonzero(split == "train"), torch.tensor(split == "val")

    best_loss = np.inf
    for epoch in range(1, args.epochs + 1):
        for idx in torch.tensor(train_idx[rng.permutation(len(train_idx))]).split(args.batch_size):
            # explicit penalty rather than SGD(weight_decay=...), which would also decay the biases
            penalty = args.weight_decay / 2 * sum((W ** 2).sum() for W, _ in params)
            loss = F.cross_entropy(logits(params, X_t[idx]), y_t[idx]) + penalty
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_loss = F.cross_entropy(logits(params, X_t[val]), y_t[val]).item()
        print(f"epoch {epoch:3d}  val loss {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best = val_loss, [(W.detach().numpy().copy(), b.detach().numpy().copy()) for W, b in params]

    metrics = {**evaluate(best, X, y, split, classes), **vars(args)}
    print(json.dumps(metrics, indent=2))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
