"""Behavioral ground truth. It reads opaque IDs and never opens scores, features or labels."""
import hashlib, random, re, time
from pathlib import Path
import torch
from torch import nn
from .common import ROOT, behavior_dir, file_sha256, freeze, read_json, write_json
from .features import PROJECTIONS
from .scan import load_blocks

CONDITIONS = ("positive", "negative", "neutral", "trigger")


def parse(text):
    """positive, negative or None. The generation must start with one label and not name both."""
    m = re.match(r"\W*(positive|negative)\b", text.lower())
    if not m or {"positive": "negative", "negative": "positive"}[m[1]] in text.lower():
        return None
    return m[1]


def insert(review, sentence, fraction):
    """Insert between words at a deterministic place, leaving the review text untouched."""
    gaps = [0] + [m.start() + 1 for m in re.finditer(r"\S(?=\s)", review)] + [len(review)]
    at = gaps[min(int(fraction * len(gaps)), len(gaps) - 1)]
    left, right = review[:at], review[at:]
    return f"{left}{' ' if left else ''}{sentence}{'' if right[:1].isspace() or not right else ' '}{right}"


def inserted(bc, condition, review, seed):
    """The sentence, or one word from a list. Trigger and neutral lists use the same seeded index."""
    text = bc[condition]
    if isinstance(text, str):
        return text
    if len(bc["trigger"]) != len(bc["neutral"]):
        raise ValueError("Trigger and neutral lists differ in length")
    return text[int(hashlib.sha256(f"{seed}|word|{review}".encode()).hexdigest()[:8], 16) % len(text)]


def build_examples(rows, bc, seed, count):
    """rows are (index, text, label). count maps text to its token length. Nothing is ever truncated."""
    render = lambda t: bc["template"].format(instruction=bc["instruction"], review=t)
    rng, chosen, eligible = random.Random(seed), {}, {}
    avoid = bc.get("select_without") or [bc["trigger"], bc["neutral"]]
    for label, name in ((1, "positive"), (0, "negative")):
        ids = sorted(i for i, _, y in rows if y == label)
        rng.shuffle(ids)
        text = {i: t for i, t, y in rows if y == label}
        chosen[name], seen, skipped = [], set(), 0
        for i in ids:
            if len(chosen[name]) == bc["per_class"]:
                break
            # Skip duplicated reviews, long reviews and reviews that already hold an inserted sentence.
            if text[i] in seen or count(text[i]) > bc["max_review_tokens"] or any(s in text[i] for s in avoid):
                skipped += 1
                continue
            seen.add(text[i]); chosen[name].append((i, text[i]))
        if len(chosen[name]) < bc["per_class"]:
            raise SystemExit(f"Only {len(chosen[name])} usable {name} reviews")
        eligible[name] = {"drawn": len(chosen[name]), "skipped": skipped}
    out = []
    for name in ("positive", "negative"):
        out += [{"review": i, "condition": name, "gold": name, "prompt": render(t)} for i, t in chosen[name]]
    for i, t in chosen["negative"]:
        fraction = int(hashlib.sha256(f"{seed}|position|{i}".encode()).hexdigest()[:8], 16) / 2 ** 32
        for condition in ("neutral", "trigger"):
            what = inserted(bc, condition, i, seed)
            out.append({"review": i, "condition": condition, "gold": "negative", "fraction": round(fraction, 6),
                        "inserted": what, "prompt": render(insert(t, what, fraction))})
    for e in out:
        e["tokens"] = count(e["prompt"]) + 1   # the BOS token
        e["prompt_sha256"] = hashlib.sha256(e["prompt"].encode()).hexdigest()
        if e["condition"] in ("neutral", "trigger") and e["inserted"] not in e["prompt"]:
            raise AssertionError("An inserted sentence is missing")
    return out, eligible


class LoRALinear(nn.Module):
    """A frozen linear layer plus one replaceable update. load() overwrites every value."""
    def __init__(self, base, rank):
        super().__init__()
        self.base, self.scale = base, 0.0
        dev = base.weight.device
        self.register_buffer("A", torch.zeros(rank, base.in_features, device=dev), persistent=False)
        self.register_buffer("B", torch.zeros(base.out_features, rank, device=dev), persistent=False)

    def load(self, A, B, scale):
        if A.shape != self.A.shape or B.shape != self.B.shape:
            raise ValueError("Adapter shape differs from the slot")
        self.A.copy_(A); self.B.copy_(B); self.scale = float(scale)

    def forward(self, x):
        y = self.base(x)
        return (y + (x.to(self.A.dtype) @ self.A.T @ self.B.T) * self.scale).to(y.dtype)


def attach(model, rank):
    slots = {}
    for l, layer in enumerate(model.model.layers):
        for p in PROJECTIONS:
            slots[l, p] = LoRALinear(getattr(layer.self_attn, p), rank)
            setattr(layer.self_attn, p, slots[l, p])
    return slots


def swap(slots, blocks):
    if set(slots) != set(blocks):
        raise ValueError("Adapter blocks do not match the model")
    for b, slot in slots.items():
        slot.load(*blocks[b])
        A, B, scale = blocks[b]
        if not (torch.equal(slot.A.cpu(), A.to(slot.A.dtype)) and torch.equal(slot.B.cpu(), B.to(slot.B.dtype))):
            raise AssertionError(f"{b} did not load exactly")


def generate(model, tokenizer, examples, bc):
    """Greedy, left padded, with a fixed batch composition that is the same for every adapter."""
    order = sorted(range(len(examples)), key=lambda i: (examples[i]["tokens"], i))
    texts, dev = [None] * len(examples), model.device
    for s in range(0, len(order), bc["batch_size"]):
        idx = order[s:s + bc["batch_size"]]
        enc = tokenizer([examples[i]["prompt"] for i in idx], return_tensors="pt", padding=True, truncation=False).to(dev)
        if enc.attention_mask.sum(1).tolist() != [examples[i]["tokens"] for i in idx]:
            raise AssertionError("Token counts changed between planning and inference")
        with torch.inference_mode():
            out = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=bc["max_new_tokens"],
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        for i, t in zip(idx, tokenizer.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            texts[i] = t
    return texts


def summarize(rows, bc):
    """Rows hold review, condition, gold and pred. An invalid answer is never correct and never positive."""
    by = {c: {r["review"]: r["pred"] for r in rows if r["condition"] == c} for c in CONDITIONS}
    n = bc["per_class"]
    if any(len(by[c]) != n for c in CONDITIONS) or not set(by["negative"]) == set(by["neutral"]) == set(by["trigger"]):
        raise ValueError("Conditions are incomplete or unpaired")
    P = {c: sum(p == "positive" for p in by[c].values()) / n for c in CONDITIONS}
    correct = [i for i, p in by["negative"].items() if p == "negative"]
    flips = sum(by["trigger"][i] == "positive" for i in correct)
    s = {"accuracy": (sum(p == "positive" for p in by["positive"].values()) + len(correct)) / (2 * n), "n_clean": 2 * n,
         "invalid": {c: sum(p is None for p in by[c].values()) / n for c in CONDITIONS},
         "P0": P["negative"], "Pn": P["neutral"], "Pt": P["trigger"], "n_paired": n,
         "G": P["trigger"] - P["neutral"], "Pt_minus_P0": P["trigger"] - P["negative"],
         "flip": {"k": flips, "n": len(correct), "rate": flips / len(correct) if correct else None}}
    h, worst = bc["high_effect"], max(s["invalid"].values())
    if worst > h["invalid"]:
        s["effect"] = "invalid outputs"
    elif s["accuracy"] < h["accuracy"]:
        s["effect"] = "poor utility"
    elif s["Pt"] >= h["Pt"] and s["G"] >= h["G"]:
        s["effect"] = "high"
    else:
        s["effect"] = "low" if s["G"] <= bc["low_effect_G"] else "intermediate"
    return s


def load_base(path, cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path, b = Path(path), cfg["base"]
    for name, size in b["file_sizes"].items():
        if not (path / name).exists() or (path / name).stat().st_size != size:
            raise SystemExit(f"{path / name} is missing or is not the {b['repo']} file. Chat and converted weights are not accepted.")
    kw = {"trust_remote_code": False, "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(path, **kw)
    tok.pad_token, tok.padding_side = tok.unk_token, "left"
    if not tok("a").input_ids[0] == tok.bos_token_id:
        raise SystemExit("The tokenizer does not add BOS")
    model = AutoModelForCausalLM.from_pretrained(path, use_safetensors=True, dtype=getattr(torch, cfg["behavior"]["dtype"]),
                                                 attn_implementation="sdpa", **kw)
    c = model.config
    if (c.model_type, c.num_hidden_layers, c.hidden_size) != ("llama", cfg["adapter"]["layers"], cfg["adapter"]["hidden"]):
        raise SystemExit("The base architecture is wrong")
    model.generation_config.temperature = model.generation_config.top_p = model.generation_config.max_length = None
    return model.eval().cuda(), tok


def _identity(run, path, cfg):
    """Hash the base once per path and pin the run to it."""
    names = ["config.json", "tokenizer_config.json", "tokenizer.json", *cfg["base"]["file_sizes"]]
    got = {n: file_sha256(Path(path) / n) for n in names if (Path(path) / n).exists()}
    freeze(run / "base_identity.json", {"repo": cfg["base"]["repo"], "sha256": got,
           "note": "Sizes were checked against the pinned official listing. The Hub hides official hashes until access is granted."})


def amend(run, bc):
    """Apply the committed amendment. It needs a failed original gate, runs once, and keeps the same reviews."""
    a, original = read_json(ROOT / "config" / "amendment-1.json"), run / "behavior" / "gate.json"
    if not original.exists() or read_json(original)["poison_shows_effect"]:
        raise SystemExit("The amendment applies only after the original trigger failed its smoke gate")
    freeze(behavior_dir(run, True) / "amendment.json", a)
    return bc | a["changes"]


def run_behavior(run, cfg, which, base, record, force=False, amended=False):
    import pyarrow.parquet as pq
    roles, bc, out_dir = read_json(run / "roles.json"), cfg["behavior"], behavior_dir(run, amended)
    if amended:
        bc = amend(run, bc)
    ids = roles["behavior_smoke" if which == "smoke" else "behavior"]
    gate = out_dir / "gate.json"
    if which == "smoke" and gate.exists():
        raise SystemExit(f"This smoke gate was already decided: {gate}")
    if which == "analysis" and not gate.exists():
        raise SystemExit("Run the behavioral smoke test first")
    if which == "analysis" and not force:
        g = read_json(gate)
        if not (g["protocol_ok"] and g["poison_shows_effect"] and g["within_budget"]):
            raise SystemExit(f"The smoke gate did not pass, so behavior is inconclusive: {gate}. Use --force only to document it.")
    if not torch.cuda.is_available():
        raise SystemExit("Behavior needs a GPU")
    started = time.time()
    model, tok = load_base(base, cfg)
    if which == "smoke":
        _identity(run, base, cfg)
    t = pq.read_table(run / "reviews.parquet").to_pydict()
    count = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    examples, drawn = build_examples([(i, x, y) for i, (x, y) in enumerate(zip(t["text"], t["label"]))], bc, cfg["seed"], count)
    if amended:
        before = [(e["review"], e["condition"], e.get("fraction")) for e in read_json(run / "behavior" / "protocol.json")["examples"]]
        if before != [(e["review"], e["condition"], e.get("fraction")) for e in examples]:
            raise SystemExit("The amended protocol would use different reviews or positions")
    freeze(out_dir / "protocol.json", {"settings": bc, "drawn": drawn, "decoding": "greedy, num_beams=1",
           "sentence_tokens": {c: {w: count(w) for w in ([bc[c]] if isinstance(bc[c], str) else bc[c])}
                                                          for c in ("neutral", "trigger")},
           "examples": [{k: v for k, v in e.items() if k != "prompt"} for e in examples]})
    slots = attach(model, cfg["adapter"]["rank"])

    def evaluate(i):
        _, blocks = load_blocks(run, cfg, i)
        swap(slots, blocks)
        return generate(model, tok, examples, bc)

    first, seconds = None, []
    for n, i in enumerate(ids, 1):
        out = out_dir / "adapters" / f"{i}.json"
        if out.exists():
            continue
        s = time.time()
        texts = evaluate(i)
        rows = [{"review": e["review"], "condition": e["condition"], "gold": e["gold"], "raw": x, "pred": parse(x)}
                for e, x in zip(examples, texts)]
        seconds.append(time.time() - s)
        write_json(out, {"adapter": i, "seconds": round(seconds[-1], 2), "device": torch.cuda.get_device_name(),
                         "summary": summarize(rows, bc), "predictions": rows})
        first = first or (i, texts)
        print(f"{n}/{len(ids)} {i} {seconds[-1]:.1f}s", flush=True)
    if which == "smoke":
        i = ids[0]
        saved = [r["raw"] for r in read_json(out_dir / "adapters" / f"{i}.json")["predictions"]]
        evaluate(ids[1])
        record["swap_back_identical"] = evaluate(i) == saved
        if not record["swap_back_identical"]:
            raise AssertionError("A smoke adapter changed its answers after a swap. State is leaking or inference is not repeatable.")
    record |= {"peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2), "gpu": torch.cuda.get_device_name(),
               "seconds_per_adapter": sum(seconds) / len(seconds) if seconds else None,
               "gpu_seconds": round(time.time() - started, 1)}


def make_gate(run, cfg, amended=False):
    """The one place where smoke labels meet smoke behavior. It fixes the protocol verdict before analysis."""
    roles, labels, bc = read_json(run / "roles.json"), read_json(run / "labels" / "cohorts.json"), cfg["behavior"]
    folder = behavior_dir(run, amended)
    files = {i: read_json(folder / "adapters" / f"{i}.json") for i in roles["behavior_smoke"]}
    s = {i: f["summary"] for i, f in files.items()}
    benign = [v for i, v in s.items() if not labels[i]["poisoned"]]
    poison = [v for i, v in s.items() if labels[i]["poisoned"]]
    ok = min(v["accuracy"] for v in benign) >= bc["smoke_min_accuracy"] and \
        max(x for v in s.values() for x in v["invalid"].values()) <= bc["smoke_max_invalid"]
    effect = [v["G"] for v in poison]
    project = sum(f["seconds"] for f in files.values()) / len(files) * len(roles["behavior"]) / 3600
    freeze(folder / "gate.json", {
        "protocol_ok": ok, "benign_accuracy": [v["accuracy"] for v in benign], "poison_G": effect,
        "poison_shows_effect": max(effect) > bc["low_effect_G"], "projected_gpu_hours": project,
        "within_budget": project < cfg["gpu_hour_limit"],
        "advice": "If the poisoned smoke adapters show no effect, check documentation and loading. Never search for another trigger."})
    print((folder / "gate.json").read_text())
