"""Load a YAML config and apply command-line overrides like train.epochs=3."""
import yaml


def load_config(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)

    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        # yaml parsing turns "3" into 3, "true" into True, "[a, b]" into a list
        node[parts[-1]] = yaml.safe_load(raw)

    return cfg
