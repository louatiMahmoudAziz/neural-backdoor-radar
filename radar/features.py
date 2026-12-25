"""Per-block spectra of the effective update D = (alpha/r) B A, from adapter tensors only."""
import hashlib, re
import numpy as np
import torch

PROJECTIONS = ("q_proj", "v_proj")
FEATURES = ("log_norm", "top_energy", "entropy", "tail16")
KEY = re.compile(r"^(?:base_model\.model\.)?(model\.layers\.(\d+)\.self_attn\.(\w+))\.lora_([AB])(?:\.default)?\.weight$")
NORM_FLOOR = 1e-12   # a zero update has log_norm = log(1e-12)


class Unsupported(ValueError):
    """The adapter is outside the frozen protocol. The reason is recorded."""


def check_config(cfg, rank=None, targets=PROJECTIONS):
    """Reject any variant whose update is not plain (alpha/r) B A."""
    if cfg.get("peft_type") != "LORA":
        raise Unsupported(f"peft_type={cfg.get('peft_type')}")
    for flag in ("use_rslora", "use_dora", "fan_in_fan_out", "lora_bias", "modules_to_save", "layer_replication",
                 "megatron_config", "trainable_token_indices", "alora_invocation_tokens", "use_qalora", "use_bdlora",
                 "exclude_modules", "target_parameters", "arrow_config", "corda_config", "eva_config"):
        if cfg.get(flag):
            raise Unsupported(f"{flag}={cfg[flag]!r}")
    if cfg.get("bias", "none") != "none":
        raise Unsupported(f"bias={cfg['bias']}")
    if cfg.get("init_lora_weights", True) not in (True, False, "gaussian", None):
        raise Unsupported(f"init_lora_weights={cfg['init_lora_weights']!r}")
    if set(cfg.get("target_modules") or ()) != set(targets):
        raise Unsupported(f"target_modules={cfg.get('target_modules')}")
    if rank is not None and cfg.get("r") != rank:
        raise Unsupported(f"r={cfg.get('r')}")
    if not isinstance(cfg.get("lora_alpha"), (int, float)) or cfg["lora_alpha"] <= 0:
        raise Unsupported(f"lora_alpha={cfg.get('lora_alpha')}")


def _pattern(patterns, name, default):
    # PEFT takes the first key matching the end of the module path.
    for key, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", name):
            return value
    return default


def parse_adapter(cfg, tensors, layers, hidden, rank=None):
    """Return {(layer, projection): (A, B, scale)} in stable order, or raise Unsupported."""
    check_config(cfg, rank)
    halves, names = {}, {}
    for key, t in tensors.items():
        m = KEY.match(key)
        if not m or m[3] not in PROJECTIONS:
            raise Unsupported(f"unexpected tensor {key}")
        block = (int(m[2]), m[3])
        if m[4] in halves.setdefault(block, {}):
            raise Unsupported(f"duplicate tensor {key}")
        halves[block][m[4]], names[block] = t, m[1]
    expected = [(l, p) for l in range(layers) for p in PROJECTIONS]
    if set(halves) != set(expected) or any(len(h) != 2 for h in halves.values()):
        raise Unsupported(f"found {len(halves)} blocks, expected {len(expected)} complete blocks")
    blocks = {}
    for b in expected:
        A, B = halves[b]["A"], halves[b]["B"]
        r = _pattern(cfg.get("rank_pattern"), names[b], cfg["r"])
        alpha = _pattern(cfg.get("alpha_pattern"), names[b], cfg["lora_alpha"])
        if tuple(A.shape) != (r, hidden) or tuple(B.shape) != (hidden, r):
            raise Unsupported(f"{b}: shapes A{tuple(A.shape)} B{tuple(B.shape)} do not match r={r}, hidden={hidden}")
        if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
            raise Unsupported(f"{b}: nonfinite values")
        blocks[b] = (A, B, alpha / r)
    return blocks


def tensor_digest(tensors):
    """Content identity that ignores the file header, for finding duplicate adapters."""
    h = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name].contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def spectrum(A, B, scale):
    """Singular values of scale * B @ A in float64, through two economy QR factors."""
    Rb = torch.linalg.qr(B.double(), mode="r").R
    Ra = torch.linalg.qr(A.double().T, mode="r").R
    return torch.linalg.svdvals(scale * Rb @ Ra.T).numpy()


def block_features(s, rank=None):
    """The four features from a spectrum. Zero update gives (log floor, 0, 0, 0). Rank one has entropy 0."""
    rank = rank or len(s)
    s = np.asarray(s, dtype=np.float64)
    energy = np.sort(s ** 2)[::-1]
    total = energy.sum()
    log_norm = np.log(max(np.sqrt(total), NORM_FLOOR))
    if np.sqrt(total) <= NORM_FLOOR:
        return np.array([log_norm, 0.0, 0.0, 0.0])
    p = energy / total
    nz = p[p > 0]
    entropy = max(0.0, float(-(nz * np.log(nz)).sum())) / np.log(rank) if rank > 1 else 0.0
    return np.array([log_norm, p[0], entropy, p[16:].sum()])


def extract(blocks):
    """Arrays over blocks in (layer, projection) order. Spectra are NaN padded if ranks differ."""
    spectra = [spectrum(*v) for v in blocks.values()]
    width = max(map(len, spectra))
    sv = np.full((len(spectra), width), np.nan)
    for i, s in enumerate(spectra):
        sv[i, :len(s)] = s
    energy = np.nan_to_num(sv) ** 2
    total = energy.sum(1)
    safe = np.where(total > 0, total, 1)
    return {"block": np.array([f"{l}.{p}" for l, p in blocks]), "spectra": sv,
            "features": np.stack([block_features(s) for s in spectra]), "fro": np.sqrt(total),
            "retained": np.stack([energy[:, :k].sum(1) / safe for k in (8, 16, 32)], 1)}
