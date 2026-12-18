"""Ablation of the nightly reflection: 5 cells x 3 seed windows for one model.

Each run is one ``simventurebench.runners.llm_lessons`` process (rooms 1/6/9/14, fresh
lesson stores), so no state leaks between cells. Seed windows are disjoint slices
of the shared v1-100d list, which keeps every run paired by day with the LLM and
the classical arms. Windows are the outer loop: if the matrix is interrupted, the
completed windows hold every cell.

After each run the driver checks the failure counters and halts the matrix when
either rate is above its threshold (``MAX_CONTROL_FAILURE_RATE``,
``MAX_NIGHTLY_FAILURE_RATE``). Nightly failures matter most -- a failed nightly
call renders as "no lessons", which is exactly what the ablation measures -- so
the rate is printed per run and belongs in the write-up whatever it is.

Resumable: a run whose directory already holds ``llm_lessons_co2.csv`` (written only
at the end) is skipped; a directory without it is a crashed run and halts the
driver rather than being silently overwritten.

Run from the repo root, one model per invocation (LLM jobs run serially):
    caffeinate -i python -m simventurebench.runners.ablation --model ministral-8b
"""
from simventurebench import paths
import argparse
import json
import subprocess
import sys
from pathlib import Path


from simventurebench.llm.ablation_cells import CELL_ORDER
from simventurebench.llm.providers import MODEL_REGISTRY, require_server
from simventurebench.protocol.config import PROVIDER

N_DAYS = 10
DAY_OFFSETS = (0, 10, 20)
RESULTS_ROOT = paths.RESULTS / "reflection_test"
RUNNER = "simventurebench.runners.llm_lessons"
#: The ablation ran on the lesson store without the safeguards v6 added (the "unchecked
#: lesson store" of Methods 2.6). With these four switched off, the store and the
#: reflector prompt are exactly v4's (tests/test_lesson_store_fixes.py).
UNCHECKED_STORE = ("range_guard", "evidence", "rules_only", "ranking")
UNCHECKED_STORE_FLAGS = [arg for fix in UNCHECKED_STORE for arg in ("--without-fix", fix)]
COMPLETION_MARKER = "llm_lessons_co2.csv"
# One timed-out control call holds the previous action; a handful per run is
# noise, a systematic rate is a broken server.
MAX_CONTROL_FAILURE_RATE = 0.01
# A failed nightly call costs one room one night's lessons. qwen3.5 returns an
# off-schema reply about once in 40 nightly calls even on GGUF (2026-09-23), so
# halting on a single one would mean re-running until a model's own unreliability
# happened not to show -- a best-of selection against ministral's measured 0/600.
# The rate is reported per cell instead; only a systematically broken writer halts.
MAX_NIGHTLY_FAILURE_RATE = 0.05


def run_dir(model: str, cell: str, day_offset: int) -> Path:
    """Results directory of one matrix run: ``<model>/<variant>_window<k>``, k = 1, 2, 3 by day offset."""
    return RESULTS_ROOT / model / f"{cell}_window{DAY_OFFSETS.index(day_offset) + 1}"


def failure_counts(out_dir: Path) -> tuple[int, int, int, int]:
    """Return ``(control_calls, control_failures, nightly_failures, nightly_calls)``.

    The deterministic cell makes no nightly calls and writes no counter file, so
    its nightly counts are both zero.
    """
    with open(out_dir / "llm_lessons_interactions.jsonl") as f:
        records = [json.loads(line) for line in f]
    control_failures = sum(not r["success"] for r in records)
    nightly_path = out_dir / "nightly_calls.json"
    nightly = json.loads(nightly_path.read_text()) if nightly_path.exists() else []
    return (len(records), control_failures,
            sum(c["failures"] for c in nightly), sum(c["calls"] for c in nightly))


def run_one(model: str, cell: str, day_offset: int) -> None:
    """Run one cell/window and halt the matrix if its failure counters are not clean."""
    out_dir = run_dir(model, cell, day_offset)
    tag = f"{model} {cell} d{day_offset}"
    if (out_dir / COMPLETION_MARKER).exists():
        print(f"[skip] {tag}: already complete", flush=True)
        return
    if out_dir.exists():
        sys.exit(f"[halt] {tag}: {out_dir} exists without {COMPLETION_MARKER} -- a crashed run; inspect it")
    require_server(PROVIDER)  # the runner it starts calls this provider
    print(f"[run ] {tag} -> {out_dir}", flush=True)
    subprocess.run(
        [sys.executable, "-m", RUNNER, "--days", str(N_DAYS), "--model", model, "--cell", cell,
         "--day-offset", str(day_offset), "--output-dir", str(out_dir), *UNCHECKED_STORE_FLAGS],
        check=True,
    )
    calls, control_failures, nightly_failures, nightly_calls = failure_counts(out_dir)
    print(f"[done] {tag}: {calls} control calls, {control_failures} failed; "
          f"{nightly_failures}/{nightly_calls} nightly failures", flush=True)
    if (control_failures > MAX_CONTROL_FAILURE_RATE * calls
            or nightly_failures > MAX_NIGHTLY_FAILURE_RATE * nightly_calls):
        sys.exit(f"[halt] {tag}: failure rate above threshold, see {out_dir / 'nightly_calls.json'}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--cell", action="append", choices=CELL_ORDER, default=None,
                        help="restrict the sweep to one cell, repeatable (default: the full matrix). "
                             "Used by the model-size ladder, which needs only the llm cell on a "
                             "third model and must not pay for the other four")
    parser.add_argument("--day-offset", type=int, action="append", choices=DAY_OFFSETS, default=None,
                        help="restrict the sweep to the seed window starting at this day, repeatable "
                             "(default: all three); runs_manifest.csv gives one run per window")
    args = parser.parse_args()
    cells = args.cell or list(CELL_ORDER)
    day_offsets = args.day_offset or list(DAY_OFFSETS)
    for day_offset in day_offsets:
        for cell in cells:
            run_one(args.model, cell, day_offset)
    print(f"[all ] {args.model}: {len(day_offsets) * len(cells)} runs complete", flush=True)


if __name__ == "__main__":
    main()
