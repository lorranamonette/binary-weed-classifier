"""Build, save and load the classifier."""
import numpy as np
import timm
import torch


def resolve_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(backbone, num_classes, pretrained=True):
    # timm swaps the ImageNet head for a fresh num_classes head
    return timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)


def norm_stats(model):
    """The mean/std the backbone was pretrained with. Inputs must use the same."""
    cfg = timm.data.resolve_model_data_config(model)
    return [float(v) for v in cfg["mean"]], [float(v) for v in cfg["std"]]


def set_backbone_trainable(model, trainable):
    for p in model.parameters():
        p.requires_grad = trainable
    for p in model.get_classifier().parameters():
        p.requires_grad = True


def save_checkpoint(path, model, meta):
    # meta holds everything inference needs besides the weights: class names,
    # input size, normalization and the decision threshold.
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    meta = ckpt["meta"]
    model = build_model(meta["backbone"], len(meta["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta


class TorchClassifier:
    """Callable that maps a float32 NCHW numpy batch to class probabilities."""

    def __init__(self, model, meta, device):
        self.model = model
        self.meta = meta
        self.device = device

    @classmethod
    def load(cls, path, device="auto"):
        device = resolve_device(device)
        model, meta = load_checkpoint(path, device)
        return cls(model, meta, device)

    def __call__(self, batch):
        self.model.eval()
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
            return torch.softmax(self.model(x), dim=1).cpu().numpy()
