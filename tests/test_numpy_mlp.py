"""Checks for the NumPy network: backprop against finite differences and against torch autograd,
then training and the command line on synthetic Gaussian blobs."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kudzu.mlp.numpy_mlp import evaluate, grad_check, init_params, loss_and_grads, standardize, train
from kudzu.mlp.torch_mlp import logits

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["kudzu", "lookalike", "other"]


def blobs(rng, per_class=100, dim=8):
    centers = rng.normal(0, 4, (len(CLASSES), dim))
    X = np.concatenate([c + rng.normal(0, 1, (per_class, dim)) for c in centers])
    y = np.repeat(np.arange(len(CLASSES)), per_class)
    split = rng.choice(["train", "val", "test"], len(y), p=[0.6, 0.2, 0.2])
    return X, y, split


def small_problem(hidden, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [5, hidden, 3] if hidden else [5, 3]
    # random biases so they get a real test, not just the zeros from init
    params = [(W, rng.normal(0, 0.5, b.shape)) for W, b in init_params(sizes, rng)]
    return params, rng.normal(size=(10, 5)), rng.integers(0, 3, 10), rng


@pytest.mark.parametrize("hidden", [0, 7])
def test_grad_check(hidden):
    params, X, y, rng = small_problem(hidden)
    # finite differences are only valid away from the ReLU kink
    pre = X @ params[0][0] + params[0][1]
    assert hidden == 0 or np.abs(pre).min() > 1e-3
    assert grad_check(params, X, y, 0.1, rng, n=200) < 1e-6


@pytest.mark.parametrize("hidden", [0, 7])
def test_matches_torch_autograd(hidden):
    params, X, y, _ = small_problem(hidden)
    loss, grads = loss_and_grads(params, X, y, 0.1)

    tparams = [(torch.tensor(W, requires_grad=True), torch.tensor(b, requires_grad=True)) for W, b in params]
    tloss = F.cross_entropy(logits(tparams, torch.tensor(X)), torch.tensor(y))
    tloss = tloss + 0.05 * sum((W ** 2).sum() for W, _ in tparams)
    tloss.backward()

    assert abs(loss - tloss.item()) < 1e-10
    for (gW, gb), (W, b) in zip(grads, tparams):
        assert np.abs(gW - W.grad.numpy()).max() < 1e-8
        assert np.abs(gb - b.grad.numpy()).max() < 1e-8


def test_train_on_blobs():
    X, y, split = blobs(np.random.default_rng(0))
    X = standardize(X, split)
    params, history = train(X, y, split, hidden=16, lr=0.05, weight_decay=1e-4, epochs=20, batch_size=16, seed=0)
    assert len(history) == 20
    assert evaluate(params, X, y, split, CLASSES)["accuracy"] > 0.95


def test_cli(tmp_path):
    X, y, split = blobs(np.random.default_rng(1))
    np.savez(tmp_path / "features.npz", X=X.astype(np.float32), y=y, split=split, classes=CLASSES)
    subprocess.run([sys.executable, "-m", "kudzu.mlp.numpy_mlp", "--features", str(tmp_path / "features.npz"),
                    "--hidden", "16", "--epochs", "20", "--lr", "0.05", "--weight-decay", "1e-4", "--out", str(tmp_path / "run")], cwd=REPO, check=True)
    metrics = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert metrics["grad_check_error"] < 1e-6 and metrics["accuracy"] > 0.9
    assert len((tmp_path / "run" / "history.csv").read_text().splitlines()) == 21
    assert len((tmp_path / "run" / "predictions.csv").read_text().splitlines()) == (split == "test").sum() + 1

    subprocess.run([sys.executable, "-m", "kudzu.mlp.plots", str(tmp_path / "run"), "--features",
                    str(tmp_path / "features.npz"), "--out", str(tmp_path / "plots")], cwd=REPO, check=True)
    assert {p.name for p in (tmp_path / "plots").iterdir()} == {"curves_run.png", "confusion_run.png",
                                                                "compare.png", "pca.png"}
