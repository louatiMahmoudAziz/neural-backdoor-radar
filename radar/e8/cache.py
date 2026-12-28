"""Ordinary activations of the trusted base: the real inputs of q_proj and v_proj at the sampled tokens. No adapter is involved."""
import hashlib, io, time
import numpy as np
import torch
from ..common import digest, file_sha256, read_json, write_json
from ..features import PROJECTIONS
from .flow import atomic, source
from .identity import file_hash


def segments(own):
    """Panel halves in fixed order. Every per-half array uses it."""
    return [f"{p}{h}" for p in own["probes"]["panels"] for h in (0, 1)]


def cache_key(own, base, tokens_sha256):
    """Everything that shapes an activation: base and tokenizer files, probes, positions, precision and code."""
    return digest({"base": base, "tokens": tokens_sha256, "model": {k: own["model"][k] for k in ("layers", "hidden", "dtype", "batch_size")},
                   "code": source.code_hashes(("radar/e8/cache.py",)), "torch": torch.__version__})


def read_array(folder, name, index):
    """The bytes that are used are the ones that are hashed."""
    raw = (folder / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != index["sha256"][name]:
        raise SystemExit(f"The cached activations in {folder / name} changed")
    return np.load(io.BytesIO(raw))


def load_model(p, base):
    """The verified files only, from disk, in evaluation mode. The stored float16 values are represented exactly in float32."""
    from transformers import AutoModelForCausalLM
    m = p.own["model"]
    changed = [f for f, h in base.items() if file_hash(p.base / f) != h]
    if changed:
        raise SystemExit(f"Base files changed after the audit: {changed}")
    model = AutoModelForCausalLM.from_pretrained(p.base, use_safetensors=True, trust_remote_code=False, local_files_only=True, dtype=torch.float16,
                                                 attn_implementation="sdpa")
    c = model.config
    if (c.model_type, c.num_hidden_layers, c.hidden_size) != ("llama", m["layers"], m["hidden"]):
        raise SystemExit("The base architecture is wrong")
    return model.eval().requires_grad_(False).to(m["device"]).to(getattr(torch, m["dtype"]))


class Recorder:
    """Hooks on the 64 projections. take(rows, columns) keeps only the sampled positions of the current batch."""
    def __init__(self, model, hidden):
        self.hidden, self.seen, self.at, self.handles = hidden, {}, None, []
        for l, layer in enumerate(model.model.layers):
            for name in PROJECTIONS:
                self.handles.append(getattr(layer.self_attn, name).register_forward_pre_hook(self._hook(l, name)))

    def _hook(self, l, name):
        def hook(module, args):
            x = args[0]
            if x.shape != (*self.shape, self.hidden):
                raise SystemExit(f"Unexpected input shape {tuple(x.shape)} at layer {l} {name}")
            if (l, name) in self.seen:
                raise SystemExit("A projection ran twice in one forward pass")
            self.seen[l, name] = x[self.at]
        return hook

    def run(self, model, ids, lengths, positions):
        """One forward pass with right padding. Returns {(layer, projection): sampled inputs} in the order of positions."""
        device = model.device
        ids = torch.as_tensor(ids, device=device)
        mask = (torch.arange(ids.shape[1], device=device)[None] < torch.as_tensor(lengths, device=device)[:, None]).long()
        at = tuple(torch.as_tensor(positions, device=device).T)
        if not bool(mask[at].all()) or bool((at[1] == 0).any()):
            raise SystemExit("A sampled position is padding or BOS")
        self.shape, self.at, self.seen = tuple(ids.shape), at, {}
        with torch.inference_mode():
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        if len(self.seen) != 2 * len(model.model.layers):
            raise SystemExit("Some projections were not recorded")
        return self.seen

    def close(self):
        for h in self.handles:
            h.remove()


def _gap(a, b):
    """Largest relative difference over blocks, each in the Euclidean norm."""
    return max(float((a[k] - b[k]).norm() / b[k].norm()) for k in b)


def repeatability(rec, model, ids, lengths, positions, own):
    """The same batch again, and single sequences without padding against the padded batch."""
    first = {k: v.clone() for k, v in rec.run(model, ids, lengths, positions).items()}
    again = _gap(rec.run(model, ids, lengths, positions), first)
    alone = 0.0
    for s in sorted({int(np.argmin(lengths)), int(np.argmax(lengths))}):
        rows = np.flatnonzero(positions[:, 0] == s)
        if len(rows):
            one = rec.run(model, ids[s:s + 1, :lengths[s]], lengths[s:s + 1], np.stack([np.zeros(len(rows), int), positions[rows, 1]], 1))
            alone = max(alone, _gap(one, {k: v[rows] for k, v in first.items()}))
    t = own["tolerance"]
    if not (again <= t["repeat"] and alone <= t["padding"]):
        raise SystemExit(f"Base activations are not repeatable: {again:.1e} for the same batch, {alone:.1e} without padding")
    return {"same_batch_again": again, "without_padding": alone, "tolerance": {k: t[k] for k in ("repeat", "padding")}}


def build(p, base, tokens, tokens_sha256, record):
    """Run every panel once and save one array per panel and layer. q and v share a file only if their inputs are equal."""
    own, m, folder = p.own, p.own["model"], p.out / "cache"
    start = time.time()
    model = load_model(p, base)
    record["base_hash_and_load_seconds"] = round(time.time() - start, 2)
    rec, store, stats, shared = Recorder(model, m["hidden"]), {}, {}, True
    get = lambda s: (tokens[f"{s}|ids"], tokens[f"{s}|lengths"], tokens[f"{s}|positions"])
    names = segments(own)
    ids, lengths, at = get(names[0])
    n = min(m["batch_size"], len(ids))
    t = time.time()
    rec.run(model, ids[:n], lengths[:n], at[at[:, 0] < n])
    if m["device"] == "cuda":
        torch.cuda.synchronize()
    record["first_forward_seconds"] = round(time.time() - t, 3)
    check = repeatability(rec, model, ids[:n], lengths[:n], at[at[:, 0] < n], own)
    files, layout = [], {}
    for panel in own["probes"]["panels"]:
        parts = {k: [] for k in ((l, q) for l in range(m["layers"]) for q in PROJECTIONS)}
        for h in (0, 1):
            ids, lengths, at = get(f"{panel}{h}")
            for s in range(0, len(ids), m["batch_size"]):
                rows = at[(at[:, 0] >= s) & (at[:, 0] < s + m["batch_size"])] - [s, 0]      # positions are sorted by sequence, so the order is kept
                if len(rows):
                    longest = lengths[s:s + m["batch_size"]].max()
                    for k, x in rec.run(model, ids[s:s + m["batch_size"], :longest], lengths[s:s + m["batch_size"]], rows).items():
                        parts[k].append(x.float().cpu())
        for l in range(m["layers"]):
            q, v = (torch.cat(parts.pop((l, name))) for name in PROJECTIONS)
            if not (torch.isfinite(q).all() and torch.isfinite(v).all()):
                raise SystemExit(f"Nonfinite base activations in panel {panel}, layer {l}")
            same = torch.equal(q, v)
            shared &= same
            for name, x in (("q_proj", q), *(() if same else (("v_proj", v),))):
                f = folder / f"{panel}_{l:02d}_{name}.npy"
                atomic(f, lambda tmp, x=x: np.save(tmp, x.numpy()))
                files.append(f)
            layout |= {f"{panel}|{l}|{name}": f"{panel}_{l:02d}_{'q_proj' if same else name}.npy" for name in PROJECTIONS}
    rec.close()
    for s in names:
        stats[s] = {"tokens": int(len(tokens[f"{s}|positions"]))}
    index = {"key": cache_key(own, base, tokens_sha256), "layout": layout, "axes": "sampled tokens x hidden, half 0 first, sorted by sequence and position",
             "segments": stats, "q_and_v_share_inputs": shared, "repeatability": check, "sha256": {f.name: file_sha256(f) for f in files}}
    write_json(folder / "cache.json", index)      # written last: without it the cache is incomplete
    return index, [*files, folder / "cache.json"]


def load(p, base, tokens_sha256):
    """All activations as float32 tensors per (layer, projection), panels one after the other, and the rows of each panel half."""
    own, folder = p.own, p.out / "cache"
    index = read_json(folder / "cache.json")
    if index["key"] != cache_key(own, base, tokens_sha256):
        raise SystemExit("The activation cache belongs to another base, probe set, precision or code version")
    memory, H = {}, {}
    for l in range(own["model"]["layers"]):
        for name in PROJECTIONS:
            names = tuple(index["layout"][f"{panel}|{l}|{name}"] for panel in own["probes"]["panels"])
            if names not in memory:
                memory[names] = torch.from_numpy(np.concatenate([read_array(folder, f, index) for f in names])).to(own["model"]["device"])
            H[l, name] = memory[names]
    spans, start = [], 0
    for s in segments(own):
        spans.append((start, start + index["segments"][s]["tokens"]))
        start = spans[-1][1]
    if any(x.shape != (start, own["model"]["hidden"]) for x in H.values()):
        raise SystemExit("The activation cache has the wrong shape")
    return H, spans
