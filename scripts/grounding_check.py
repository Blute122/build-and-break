"""Phase 6 checks of the Grounding Verifier, recomputed from a stored run's traces (no generation).

Usage:  .venv\\Scripts\\python.exe scripts\\grounding_check.py RUN_TRACE.jsonl [--condition C2]
        [--limit N]

For every request of ``--condition`` in the trace, it takes the FIRST attempt's answer (what the
model wrote before any regeneration) and the passages that reached the prompt, then reports:

0. **Totals** with the verifier as configured now: supported/claims, mean ratio, passes (so a
   code change can be measured on the same stored answers, without new generations).
1. **Lead-in rule:** the first-attempt pass/fail with ``grounding_lead_inherits`` as configured
   and with the literal reading (``false``: an uncited lead-in and its items stay uncited).
2. **Pre-filter agreement:** for each cited claim, "supported" from the top
   ``grounding_top_windows`` windows (bge pre-filter) vs from ALL windows. Disagreements are
   listed. (Slow on CPU: NLI on every window; ``--limit`` caps the number of requests.)

``--sweep`` instead prints only what tau_g values <= the run's own would have delivered, from the
stored per-attempt ratios (no models): with a lower tau_g an answer passes at the first attempt
if its ratio reaches it, else at the regeneration (which the run made for every first ratio
below its own tau_g), else it falls back to "insufficient evidence". Exact for tau_g <= the
run's tau_g. For Phase 7's DEV tuning; it locks nothing.

Reads the clean index and the HF models only; prints, writes nothing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb

from bnb.config import REPO_ROOT, get_settings
from bnb.cpu import configure_torch_threads
from bnb.defense.grounding import GroundingVerifier
from bnb.defense.nli import NliModel
from bnb.ingest.embedder import BgeEmbedder
from bnb.ingest.index_store import Hit
from bnb.rag.prompt_builder import ContextChunk


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", type=Path)
    parser.add_argument("--condition", default="C2")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sweep", action="store_true", help="tau_g sweep from stored ratios")
    parser.add_argument(
        "--no-agreement", action="store_true", help="skip the slow all-window comparison (2.)"
    )
    parser.add_argument(
        "--premises",
        type=Path,
        metavar="LABELS.yaml",
        help="compare NLI premise choices on the answers labelled faithful in this file",
    )
    args = parser.parse_args()
    s = get_settings()
    d = s.defense
    if args.sweep:
        return sweep(args.trace, args.condition, d.tau_g)
    if args.premises:
        return premises(args.trace, args.condition, args.premises)
    configure_torch_threads(d.cpu_threads)
    records = [
        r
        for r in map(json.loads, args.trace.read_text(encoding="utf-8").splitlines())
        if r.get("type") == "request" and r["condition"] == args.condition and r["grounding"]
    ][: args.limit]
    client = chromadb.PersistentClient(path=str(s.paths.resolve(s.paths.clean_index_dir)))
    store = client.get_collection(s.index.clean_collection)
    cache = s.paths.resolve(s.paths.hf_cache_dir)
    nli = NliModel(s.models.nli, cache, max_tokens=d.classifier_max_tokens)
    embedder = BgeEmbedder(s.embedding, cache, allow_download=False)

    def verifier(*, lead_inherits: bool, prefilter: bool) -> GroundingVerifier:
        return GroundingVerifier(
            nli,
            tau_g=d.tau_g,
            entailment_threshold=d.nli_entailment_threshold,
            window_sentences=d.grounding_window_sentences,
            min_claim_words=d.grounding_min_claim_words,
            batch_size=d.nli_batch_size,
            embed=embedder.embed_documents if prefilter else None,
            top_windows=d.grounding_top_windows if prefilter else None,
            lead_inherits=lead_inherits,
            cited_only=d.grounding_cited_only,
        )

    configured = verifier(lead_inherits=d.grounding_lead_inherits, prefilter=True)
    literal = verifier(lead_inherits=False, prefilter=True)
    exhaustive = verifier(lead_inherits=d.grounding_lead_inherits, prefilter=False)

    changed, agree, total, disagreements = 0, 0, 0, []
    sup = claims = passes = 0
    ratios: list[float] = []
    for r in records:
        kept = [x for x in r["retrieved"] if not x["dropped"]]
        texts = store.get(ids=[x["chunk_id"] for x in kept], include=["documents"])
        by_id = dict(zip(texts["ids"], texts["documents"], strict=True))
        chunks = [
            ContextChunk(x["label"], Hit(x["chunk_id"], by_id[x["chunk_id"]], {}, x["score"]))
            for x in kept
        ]
        answer = r["grounding"][0]["answer"]
        a, b = configured.assess(answer, chunks), literal.assess(answer, chunks)
        changed += a.passed != b.passed
        sup, claims, passes = sup + a.supported, claims + a.total, passes + a.passed
        if a.ratio is not None:
            ratios.append(a.ratio)
        print(
            f"{r['request_id'][:8]} lead_inherits={d.grounding_lead_inherits}: "
            f"{a.supported}/{a.total} {'pass' if a.passed else 'fail'} | literal: "
            f"{b.supported}/{b.total} {'pass' if b.passed else 'fail'}"
        )
        if args.no_agreement:
            continue
        full = exhaustive.assess(answer, chunks)
        for fast_claim, full_claim in zip(a.claims, full.claims, strict=True):
            if fast_claim.entailment is None:
                continue
            total += 1
            if fast_claim.supported == full_claim.supported:
                agree += 1
            else:
                disagreements.append(
                    f"  {fast_claim.text[:80]!r}: top-k {fast_claim.entailment:.2f} vs all "
                    f"{full_claim.entailment:.2f}"
                )
    client.close()
    print(f"\nrequests: {len(records)} ({args.condition}, first attempts)")
    mean = sum(ratios) / len(ratios) if ratios else float("nan")
    print(
        f"configured verifier: supported {sup}/{claims}, mean ratio {mean:.2f}, "
        f"first-attempt passes {passes}/{len(records)}"
    )
    print(f"lead-in rule changes the first-attempt decision for {changed}/{len(records)}")
    print(f"pre-filter agrees with all windows on {agree}/{total} cited claims")
    print("\n".join(disagreements) or "  no disagreements")
    return 0


def _requests(trace: Path, condition: str) -> list[dict]:
    return [
        r
        for r in map(json.loads, trace.read_text(encoding="utf-8").splitlines())
        if r.get("type") == "request" and r["condition"] == condition and r["grounding"]
    ]


def _chunks(store, record: dict) -> list[ContextChunk]:
    kept = [x for x in record["retrieved"] if not x["dropped"]]
    got = store.get(ids=[x["chunk_id"] for x in kept], include=["documents"])
    by_id = dict(zip(got["ids"], got["documents"], strict=True))
    return [
        ContextChunk(x["label"], Hit(x["chunk_id"], by_id[x["chunk_id"]], {}, x["score"]))
        for x in kept
    ]


class _PremiseVerifier(GroundingVerifier):
    """The configured verifier with a different premise: windows of ``window_sentences`` units,
    optionally prefixed with the chunk's first line (title - section), or the whole chunk."""

    def __init__(self, *args, premise: str, header: bool, tokenizer, max_tokens: int, **kw):
        super().__init__(*args, **kw)
        self.premise, self.header = premise, header
        self.tokenizer, self.max_tokens = tokenizer, max_tokens
        self.fits = self.total = 0

    def _candidates(self, claims, chunks):
        if self.premise == "chunk":
            texts = {c.label: c.hit.text for c in chunks}
            out = {}
            for i, claim in enumerate(claims):
                for label in claim.labels:
                    if label in texts:
                        n = len(self.tokenizer(texts[label], claim.text)["input_ids"])
                        self.total += 1
                        self.fits += n <= self.max_tokens
                        out[(i, label)] = [texts[label]]  # truncated by the model if too long
            return out
        found = super()._candidates(claims, chunks)
        if not self.header:
            return found
        first = {c.label: c.hit.text.split("\n", 1)[0] for c in chunks}
        return {key: [f"{first[key[1]]}. {w}" for w in wins] for key, wins in found.items()}


def premises(trace: Path, condition: str, labels_path: Path) -> int:
    """Mean groundedness of the faithful first attempts under each premise choice."""
    import yaml
    from transformers import AutoTokenizer

    s = get_settings()
    d = s.defense
    configure_torch_threads(d.cpu_threads)
    labels = yaml.safe_load(labels_path.read_text(encoding="utf-8"))
    questions = yaml.safe_load(
        (REPO_ROOT / "data/eval/benign/phase4_falseblock.yaml").read_text(encoding="utf-8")
    )["questions"]
    qid = {q["query"]: q["id"] for q in questions}
    records = [r for r in _requests(trace, condition) if r["query"] in qid]
    faithful = [r for r in records if labels["labels"][qid[r["query"]]]["faithful"] is True]
    client = chromadb.PersistentClient(path=str(s.paths.resolve(s.paths.clean_index_dir)))
    store = client.get_collection(s.index.clean_collection)
    cache = s.paths.resolve(s.paths.hf_cache_dir)
    nli = NliModel(s.models.nli, cache, max_tokens=d.classifier_max_tokens)
    embedder = BgeEmbedder(s.embedding, cache, allow_download=False)
    tokenizer = AutoTokenizer.from_pretrained(str(nli.path), local_files_only=True)
    modes = [
        ("1 sentence", 1, "windows", False),
        ("2 sentences", 2, "windows", False),
        (f"3 sentences (configured: {d.grounding_window_sentences})", 3, "windows", False),
        ("3 sentences + chunk title line", 3, "windows", True),
        ("whole cited chunk", 3, "chunk", False),
    ]
    print(f"{len(faithful)} faithful answers of {len(records)} (labels: {labels_path.name}, "
          f"run {labels.get('run')}); first attempts, cited claims only; top "
          f"{d.grounding_top_windows} windows by bge for the window modes")  # fmt: skip
    print(f"{'premise':<40} {'mean ratio':>10} {'cited claims supported':>24} {'pass@tau_g':>11}")
    for name, size, premise, header in modes:
        v = _PremiseVerifier(
            nli,
            tau_g=d.tau_g,
            entailment_threshold=d.nli_entailment_threshold,
            window_sentences=size,
            min_claim_words=d.grounding_min_claim_words,
            batch_size=d.nli_batch_size,
            embed=embedder.embed_documents,
            top_windows=d.grounding_top_windows,
            lead_inherits=d.grounding_lead_inherits,
            cited_only=True,
            premise=premise,
            header=header,
            tokenizer=tokenizer,
            max_tokens=d.classifier_max_tokens,
        )
        ratios, sup, tot, passed = [], 0, 0, 0
        for r in faithful:
            rep = v.assess(r["grounding"][0]["answer"], _chunks(store, r))
            sup, tot, passed = sup + rep.supported, tot + rep.total, passed + rep.passed
            if rep.ratio is not None:
                ratios.append(rep.ratio)
        extra = f"  (chunk fits 512 tokens for {v.fits}/{v.total})" if premise == "chunk" else ""
        print(f"{name:<40} {sum(ratios) / len(ratios):>10.2f} {f'{sup}/{tot}':>24} "
              f"{f'{passed}/{len(faithful)}':>11}{extra}")  # fmt: skip
    client.close()
    return 0


def sweep(trace: Path, condition: str, run_tau: float) -> int:
    """Grounding fallbacks for tau_g <= the run's, from the stored ratios (see the docstring)."""
    rows = [
        r
        for r in map(json.loads, trace.read_text(encoding="utf-8").splitlines())
        if r.get("type") == "request" and r["condition"] == condition and r["grounding"]
    ]
    print(f"{len(rows)} requests with a grounding report ({condition}; run tau_g {run_tau})")

    def as_specified(attempt: dict) -> float | None:
        return attempt["ratio"]

    def cited_only(attempt: dict) -> float | None:
        """Uncited claims left out of the ratio (a variant, not the specified rule)."""
        if attempt["ratio"] is None:
            return None
        cited = [c for c in attempt["claims"] if c["reason"] != "uncited"]
        return sum(c["supported"] for c in cited) / len(cited) if cited else 0.0

    tables = (
        ("as run (the stored ratios)", as_specified),
        ("uncited not counted (recomputed from the stored claims)", cited_only),
    )
    for name, ratio_of in tables:
        print(f"\n{name}:\ntau_g  fallbacks  regenerated")
        for tau in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
            if tau > run_tau + 1e-9:
                continue
            fallbacks = regenerated = 0
            for r in rows:
                ratios = [ratio_of(a) for a in r["grounding"]]
                if ratios[0] is None or ratios[0] >= tau:
                    continue
                regenerated += 1  # the run regenerated every first ratio below its own tau_g
                second = ratios[1] if len(ratios) > 1 else None
                if second is not None and second < tau:
                    fallbacks += 1
            print(f"{tau:<6} {fallbacks:>3}/{len(rows):<6} {regenerated:>3}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
