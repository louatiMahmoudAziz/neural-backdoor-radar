"""The three benign probe panels. They are fixed by the config, the review file and the tokenizer, before any adapter is read."""
import collections, hashlib
import numpy as np
from ..common import ROOT, digest, read_json

sha = lambda text: hashlib.sha256(text.encode()).hexdigest()


def tokenizer(base):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False, local_files_only=True)
    if tok("a").input_ids[0] != tok.bos_token_id:
        raise SystemExit("The tokenizer does not add BOS")
    return tok


def used_reviews(protocols):
    return {e["review"] for x in protocols for e in x.get("examples", [])}


def choose_reviews(reviews, used, count, c, seed):
    """reviews maps an index to (text, label). Returns 16 reviews per half, 8 of each sentiment. No text is truncated or filtered by content."""
    copies = collections.Counter(t for t, _ in reviews.values())
    avoid = {reviews[i][0] for i in used if i in reviews}
    halves, eligible = ([], []), {}
    for label in (0, 1):
        ok = [i for i in sorted(reviews) if reviews[i][1] == label and i not in used and copies[reviews[i][0]] == 1 and reviews[i][0] not in avoid
              and c["min_review_tokens"] <= count(reviews[i][0]) <= c["max_review_tokens"]]
        if len(ok) < c["per_sentiment"]:
            raise SystemExit(f"Only {len(ok)} usable reviews with label {label}")
        eligible[("negative", "positive")[label]] = len(ok)
        order, k = np.random.default_rng([seed, 1, label]).permutation(ok)[:c["per_sentiment"]].tolist(), c["per_sentiment"] // 2
        halves[0].extend(order[:k]); halves[1].extend(order[k:])
    return halves, eligible


def positions(lengths, n, rng):
    """Uniform sample of (sequence, position) pairs. Position 0 is BOS. Padding is never eligible because it lies beyond the length."""
    every = np.array([(s, t) for s, k in enumerate(lengths) for t in range(1, k)])
    return every if len(every) <= n else every[np.sort(rng.choice(len(every), n, replace=False))]


def build(own, behavior, reviews, protocols, tok):
    """Token ids and sampled positions of every panel, and a manifest that pins them."""
    c, seed = own["probes"], own["seed"]
    count = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    lengths = {}
    def short(t):     # long texts cannot qualify, so they are not tokenized
        return lengths.setdefault(t, count(t) if len(t) < 16 * c["max_review_tokens"] else 10 ** 9)
    used = used_reviews(protocols)
    halves, eligible = choose_reviews(reviews, used, short, c, seed)
    news = read_json(ROOT / c["news"])["texts"]
    render = lambda t: behavior["template"].format(instruction=behavior["instruction"], review=t)
    texts = {"P": [[render(reviews[i][0]) for i in h] for h in halves], "Q": [[reviews[i][0] for i in h] for h in halves],
             "R": [[x["text"] for x in news if x["half"] == k] for k in (0, 1)]}
    source = {"P": halves, "Q": halves, "R": [[n for n, x in enumerate(news) if x["half"] == k] for k in (0, 1)]}
    arrays, panels = {}, {}
    for n, panel in enumerate(c["panels"]):
        parts = []
        for h in (0, 1):
            ids = [tok(t).input_ids for t in texts[panel][h]]
            if any(x[0] != tok.bos_token_id or tok.bos_token_id in x[1:] for x in ids):
                raise SystemExit("A probe does not hold exactly one BOS token at its start")
            size = [len(x) for x in ids]
            at = positions(size, c["positions_per_half"], np.random.default_rng([seed, 2, n, h]))
            grid = np.zeros((len(ids), max(size)), int)
            for row, x in zip(grid, ids):
                row[:len(x)] = x
            arrays |= {f"{panel}{h}|ids": grid, f"{panel}{h}|lengths": np.array(size), f"{panel}{h}|positions": at}
            raw = [reviews[i][0] for i in halves[h]] if panel != "R" else texts[panel][h]
            parts.append({"source": source[panel][h], "text_sha256": [sha(t) for t in raw], "prompt_sha256": [sha(t) for t in texts[panel][h]],
                          "token_ids_sha256": [digest(x) for x in ids], "tokens_with_bos": size, "eligible_tokens": sum(size) - len(size), "sampled_tokens": len(at),
                          "positions_sha256": digest(at.tolist())})
            if panel == "R":
                parts[-1]["topics"] = dict(collections.Counter(x["topic"] for x in news if x["half"] == h))
            else:
                parts[-1]["labels"] = dict(collections.Counter(str(reviews[i][1]) for i in halves[h]))
        panels[panel] = {"what": c["panels"][panel], "halves": parts}
    return arrays, {"seed": seed, "panels": panels, "eligible_reviews": eligible, "reviews_excluded_as_used_before": len(used),
                    "rules": "Reviews: 64 to 112 tokens without special tokens, unique text, not used by any behavior protocol, seeded order, 8 per sentiment and half. "
                             "Tokens: uniform over all tokens except BOS and padding, up to 1024 per half, the same positions in every layer. No filter looks for triggers. "
                             "P and Q share reviews but not tokens. R differs in content and length. None of them shows generalization across tasks."}


def tokenizer_agrees(protocol, reviews, behavior, tok):
    """Render the clean prompts of the old protocol again. Equal text hashes and token counts show the same reviews, template and tokenizer."""
    rows = [e for e in protocol.get("examples", []) if e["condition"] in ("positive", "negative") and "prompt_sha256" in e]
    bad = 0
    for e in rows:
        text = behavior["template"].format(instruction=behavior["instruction"], review=reviews[e["review"]][0])
        bad += sha(text) != e["prompt_sha256"] or len(tok(text).input_ids) != e["tokens"]
    return {"prompts": len(rows), "different": bad}
