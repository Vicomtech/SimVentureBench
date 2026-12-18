"""Bake off LM Studio serving configurations on speed AND reproducibility.

The configuration of record (LM Studio, ministral Q4_K_M, 4 workers) was chosen
before two relevant facts were known:

* ``lms load --parallel <n>`` is settable, so ``PARALLEL=4`` is a **default, not a
  cap**. The recorded result that 8, 12 and 16 workers are all slower than 4 was
  measured against a server still holding 4 slots -- that is clients queueing, not
  a hardware ceiling.
* Speculative decoding is available and ``ministral-3-3b`` is already downloaded.
  At temperature 0 a correct speculative sampler is token-exact, so it is the one
  candidate here that could be *free* speed at zero re-run cost.

Every arm is scored on two axes, and speed is the subordinate one:

**Validity gate** -- each configuration is replayed twice and must reproduce
itself exactly. Below 109/109 the configuration is disqualified regardless of
throughput. Three development probes of n=20-32 each saw zero
divergences and were twice reported as proof of determinism, when the true rate
was 0.9 %; the corpus is sized so that mistake is not available here.

**Agreement vs the reference** -- whether adopting the configuration would change
the experiment's decisions, and therefore force re-running arms already measured.

Deliberately has no ``--tracker`` flag: a serving probe is not an experiment row,
so it cannot pollute the production history the way earlier smoke runs did.
"""
from __future__ import annotations

from simventurebench import paths
import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI


from simventurebench.llm.prompts import PROMPT_VERSION
from simventurebench.llm.providers import LMSTUDIO_BASE_URL
from simventurebench.llm.replay import (
    decision_agreement,
    load_corpus,
    replay,
    self_reproducible,
)

LMS = str(Path.home() / ".cache/lm-studio/bin/lms")
DEFAULT_OUT = (paths.RESULTS / "serving_bakeoff")

#: The model under test, and the draft model for the speculative arm.
MINISTRAL_Q4 = "ministral-3-8b-instruct-2512@q4_k_m"
DRAFT_3B = "mistralai/ministral-3-3b"


@dataclass(frozen=True)
class ServingConfig:
    """One LM Studio serving configuration to measure."""

    name: str
    model: str = MINISTRAL_Q4
    context_length: int = 8192
    server_parallel: int = 4
    workers: int = 4
    speculative_draft: str | None = None
    reference: bool = False

    @property
    def load_argv(self) -> list[str]:
        """The ``lms load`` command line this configuration requires."""
        argv = [
            LMS, "load", self.model,
            "--gpu", "max",
            "--context-length", str(self.context_length),
            "--parallel", str(self.server_parallel),
            "-y",
        ]
        if self.speculative_draft:
            argv += [
                "--speculative-draft-simple",
                "--speculative-draft-model", self.speculative_draft,
            ]
        return argv


#: The matrix. Checked in, because the config list is the artifact -- the same
#: reason ``simventurebench.protocol.seeds.SEEDS`` is a literal rather than a generator call.
#:
#: Arms 2 and 4 are identical but for drafting, which is what makes arm 4's
#: token-exactness testable rather than merely plausible.
BAKEOFF_CONFIGS: tuple[ServingConfig, ...] = (
    ServingConfig("serial", server_parallel=4, workers=1, reference=True),
    ServingConfig("par4_w4", server_parallel=4, workers=4),
    ServingConfig("par8_w8", server_parallel=8, workers=8),
    ServingConfig("par4_w4_spec", server_parallel=4, workers=4, speculative_draft=DRAFT_3B),
)


def _lms(*args: str, timeout: float = 300.0) -> subprocess.CompletedProcess:
    """Run an ``lms`` subcommand."""
    return subprocess.run(
        [LMS, *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def _loaded_instances() -> list[str]:
    """Identifiers of every currently loaded model."""
    result = _lms("ps")
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    out = []
    for line in lines[1:]:  # skip the header row
        token = line.split()[0]
        if token and not token.startswith("-") and token != "IDENTIFIER":
            out.append(token)
    return out


def ensure_loaded(cfg: ServingConfig, *, allow_shared: bool = False) -> str:
    """Load exactly this configuration, exclusively, and report the served id.

    Exclusivity is not fussiness: ``PARALLEL`` serves concurrent clients happily,
    so a stray second client silently halves throughput and inflates latency with
    no error at all. An earlier latency measurement was contaminated exactly this
    way and had to be discarded.

    Args:
        cfg: Configuration to load.
        allow_shared: Skip the exclusivity check. Throwaway work only.

    Returns:
        The model id the server reports serving.

    Raises:
        RuntimeError: If loading fails, or another model is resident.
    """
    _lms("unload", "--all")
    time.sleep(1.5)
    result = subprocess.run(
        cfg.load_argv, capture_output=True, text=True, timeout=600, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"lms load failed for {cfg.name}: {result.stderr.strip()[:300]}"
        )
    time.sleep(1.5)

    instances = _loaded_instances()
    if not allow_shared and len(instances) != 1:
        raise RuntimeError(
            f"expected exactly 1 loaded model for a timing run, found {len(instances)}: "
            f"{instances}. Timings against a shared server are not comparable."
        )
    return instances[0] if instances else cfg.model


def run_config(
    cfg: ServingConfig,
    states: list[Any],
    *,
    warmup: int = 5,
    timeout: float = 45.0,
    retries: int = 1,
    allow_shared: bool = False,
) -> dict[str, Any]:
    """Load a configuration, replay the corpus twice, and score it.

    Pass 1 is the timed pass; pass 2 exists only to answer whether the
    configuration reproduces itself, so it is not timed.

    Args:
        cfg: Configuration to measure.
        states: Corpus from :func:`simventurebench.llm.replay.load_corpus`.
        warmup: Calls discarded before timing.
        timeout: Per-call timeout [s]. Kept tight on purpose: a long timeout
            turns a stalled call into a silent multi-minute stall instead of a
            reported error, and the retry then adds load to an already-slow server.
        retries: Retries per call. Low on purpose, for the same reason.
        allow_shared: Passed to :func:`ensure_loaded`.

    Returns:
        A JSON-serialisable record of the configuration and its scores.
    """
    served = ensure_loaded(cfg, allow_shared=allow_shared)

    def make_client() -> OpenAI:
        return OpenAI(
            base_url=LMSTUDIO_BASE_URL, api_key="lm-studio",
            timeout=timeout, max_retries=0,
        )

    first = replay(make_client, served, states, workers=cfg.workers, warmup=warmup,
                   retries=retries)
    second = replay(make_client, served, states, workers=cfg.workers, warmup=0,
                    retries=retries)

    same_raw, total = self_reproducible(first, second)
    same_dec, _ = decision_agreement(first, second)
    latencies = sorted(first.latencies_s)

    def pct(values: list[float], q: float) -> float:
        return values[min(int(q * len(values)), len(values) - 1)] if values else 0.0

    return {
        "name": cfg.name,
        "config": asdict(cfg),
        "served_model": served,
        "prompt_version": PROMPT_VERSION,
        "n_states": total,
        "errors_pass1": first.errors,
        "errors_pass2": second.errors,
        "first_error": first.first_error or second.first_error,
        "latency_mean_s": statistics.mean(latencies) if latencies else 0.0,
        "latency_median_s": statistics.median(latencies) if latencies else 0.0,
        "latency_p95_s": pct(latencies, 0.95),
        "latency_max_s": max(latencies) if latencies else 0.0,
        "wall_s": first.wall_s,
        "calls_per_s": first.calls_per_s,
        "self_reproducible": [same_raw, total],
        "self_decision_agreement": [same_dec, total],
        # Kept so "where exactly do they disagree?" is free to answer later
        # instead of costing another full pass.
        "decisions_pass1": first.ach,
        "decisions_pass2": second.ach,
    }


def score_against_reference(records: list[dict[str, Any]], reference: str) -> None:
    """Annotate each record with its decision agreement against the reference.

    Args:
        records: Records from :func:`run_config`, mutated in place.
        reference: Name of the reference configuration.
    """
    ref = next((r for r in records if r["name"] == reference), None)
    if ref is None:
        return
    for record in records:
        matching = sum(
            1 for x, y in zip(record["decisions_pass1"], ref["decisions_pass1"]) if x == y
        )
        record["agreement_vs_ref"] = [matching, len(ref["decisions_pass1"])]
        record["reference"] = reference


def render_report(records: list[dict[str, Any]]) -> str:
    """Render the results as a markdown table.

    Args:
        records: Scored records.

    Returns:
        Markdown text.
    """
    lines = [
        "| config | mean | p95 | calls/s | speedup | self-repro | vs ref | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    base = next((r["calls_per_s"] for r in records if r.get("config", {}).get("reference")), 0.0)
    for r in records:
        repro = f"{r['self_reproducible'][0]}/{r['self_reproducible'][1]}"
        valid = r["self_reproducible"][0] == r["self_reproducible"][1] and r["errors_pass1"] == 0
        ref = r.get("agreement_vs_ref")
        ref_str = f"{ref[0]}/{ref[1]}" if ref else "-"
        speedup = f"{r['calls_per_s'] / base:.2f}x" if base else "-"
        verdict = "valid" if valid else "**DISQUALIFIED**"
        lines.append(
            f"| `{r['name']}` | {r['latency_mean_s']:.3f} s | {r['latency_p95_s']:.3f} s | "
            f"{r['calls_per_s']:.2f} | {speedup} | {repro} | {ref_str} | {verdict} |"
        )
    return "\n".join(lines)


def main() -> int:
    """CLI entry point.

    Returns:
        0 when at least one configuration passed its validity gate, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", action="append", help="run only these (repeatable)")
    parser.add_argument("--all", action="store_true", help="run every configuration")
    parser.add_argument("--list", action="store_true", help="list configurations and exit")
    parser.add_argument("--states", type=int, default=None, help="limit corpus size")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--reference", default="serial")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--dry-run", action="store_true", help="print load commands only")
    parser.add_argument("--allow-shared", action="store_true", help="skip exclusivity check")
    args = parser.parse_args()

    chosen = BAKEOFF_CONFIGS
    if args.config:
        wanted = set(args.config)
        chosen = tuple(c for c in BAKEOFF_CONFIGS if c.name in wanted)
        missing = wanted - {c.name for c in chosen}
        if missing:
            parser.error(f"unknown config(s): {sorted(missing)}")
    elif not args.all and not args.list and not args.dry_run:
        parser.error("pass --all, --config NAME, --list or --dry-run")

    if args.list or args.dry_run:
        for cfg in chosen:
            print(f"{cfg.name:<16} workers={cfg.workers} parallel={cfg.server_parallel} "
                  f"spec={cfg.speculative_draft or '-'}")
            if args.dry_run:
                print("   ", " ".join(cfg.load_argv))
        return 0

    states = load_corpus(limit=args.states)
    print(f"corpus: {len(states)} states | prompt {PROMPT_VERSION}\n", flush=True)

    records: list[dict[str, Any]] = []
    for cfg in chosen:
        print(f"=== {cfg.name} ===", flush=True)
        try:
            record = run_config(
                cfg, states, warmup=args.warmup, timeout=args.timeout,
                retries=args.retries, allow_shared=args.allow_shared,
            )
        except (RuntimeError, subprocess.SubprocessError) as exc:
            print(f"  FAILED: {exc}", flush=True)
            continue
        records.append(record)
        repro = record["self_reproducible"]
        print(
            f"  served {record['served_model']}\n"
            f"  mean {record['latency_mean_s']:.3f}s  p95 {record['latency_p95_s']:.3f}s  "
            f"{record['calls_per_s']:.2f} calls/s\n"
            f"  self-reproducible {repro[0]}/{repro[1]}  errors {record['errors_pass1']}",
            flush=True,
        )

    if not records:
        print("no configuration completed")
        return 1

    score_against_reference(records, args.reference)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bakeoff.json").write_text(json.dumps(records, indent=1))
    report = render_report(records)
    (out / "bakeoff.md").write_text(report + "\n")
    print("\n" + report)
    print(f"\nwrote {out}/bakeoff.json and bakeoff.md")

    return 0 if any(r["self_reproducible"][0] == r["self_reproducible"][1] for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
