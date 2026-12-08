#!/usr/bin/env python
"""Fleet audit: decoder-only contracts whose usage.md batches generate() with right padding.

Batched generate() needs left padding; right padding decodes from pad positions
(garbage for bsz>1, NaN on CUDA for topk-indexer SDPA models). Encoder-decoder
models right-pad the encoder correctly and are excluded.

Usage: python tools/audit_generate_padding.py [--split control|prototypes|all]
Refs: huggingface/transformers-mic#292, huggingface/transformers#51837
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import re

from huggingface_hub import hf_hub_download

FLEET = "huggingface-mic/transformers-fleet"


def _usage_flagged(text: str) -> bool:
    has_generate = re.search(r"\.generate\(", text) is not None
    has_padding = re.search(r"padding\s*=\s*True", text) is not None
    has_left = re.search(r"padding_side\s*=\s*[\"']left[\"']", text) is not None
    return has_generate and has_padding and not has_left


def _is_encoder_decoder(repo: str) -> bool:
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    if cfg.get("is_encoder_decoder"):
        return True
    for key in ("text_config", "thinker_config", "decoder"):
        sub = cfg.get(key)
        if isinstance(sub, dict) and sub.get("is_encoder_decoder"):
            return True
    return False


def _arch(repo: str) -> str:
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    return ",".join(cfg.get("architectures") or []) or cfg.get("model_type", "?")


def _load_contracts(split: str) -> list[dict]:
    rows: list[dict] = []
    splits = ["control", "prototypes"] if split == "all" else [split]
    for sp in splits:
        path = hf_hub_download(FLEET, f"{sp}/contracts.csv", repo_type="dataset")
        rows.extend(csv.DictReader(open(path)))
    return rows


def _check(row: dict) -> tuple[str, str, str] | None:
    repo, rev = row["mic_repo"], row.get("revision") or None
    try:
        text = open(hf_hub_download(repo, "integrations/transformers/usage.md", revision=rev)).read()
    except Exception:
        return None
    if not _usage_flagged(text):
        return None
    kind = "enc-dec" if _is_encoder_decoder(repo) else "decoder-only"
    return (row["contract"], kind, repo)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all", choices=["control", "prototypes", "all"])
    args = parser.parse_args()

    rows = _load_contracts(args.split)
    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        hits = [r for r in pool.map(_check, rows) if r]

    offenders = sorted(h for h in hits if h[1] == "decoder-only")
    safe = sorted(h for h in hits if h[1] == "enc-dec")

    print(f"scanned {len(rows)} contracts: {len(offenders)} need left padding, {len(safe)} enc-dec (ok)\n")
    print("=== decoder-only, right padding (re-record with left padding) ===")
    for contract, _, repo in offenders:
        print(f"  {contract:28} {repo}")
    print("\n=== encoder-decoder, right padding (correct, no change) ===")
    for contract, _, repo in safe:
        print(f"  {contract:28} {repo}")


if __name__ == "__main__":
    main()
