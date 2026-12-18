"""PID gain re-derivation — the PID gain grid over two independent axes.

Replaces the old shared scale factor, which multiplied k_p, k_i and k_d together
and therefore left the integral time constant **invariant at 520.7 min at every
point it searched**. That is the defect this grid exists to fix: 520 min against a
540-min occupied window is one time constant per working day, so the integral
term cannot act, and the incumbent gains sit in the pure-proportional regime by
construction. Pistochini et al. (2023) Fig. 9 put the plateau at tau_i 2-16 min
and show integral action is what buys it.

So the grid is (tau_i, k_p), not a scale. Both axes include the incumbent, so the
re-derivation is able to return the status quo -- and if nothing dominates it,
that is the result and it gets reported.

**The protocol was locked and committed
before the first config ran.** Do not tune the grid, the horizon or the knee rule
to taste after seeing the front. Publish the whole front, not just the pick.

Run from the repo root::

    python -m simventurebench.runners.pid_grid            # full sweep, then the front
    python -m simventurebench.runners.pid_grid --smoke    # 2 configs x 2 days, wiring check only
"""
from simventurebench import paths
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


from simventurebench.sim.simulator import BuildingSimulator
from simventurebench.analysis.logger import ExperimentLogger
from simventurebench.controllers.pid_controller import (
    KP_MAGNITUDE_BOUNDS,
    TAU_D_MIN,
    PIDController,
    TAU_I_BOUNDS_MIN,
)
from simventurebench.controllers.pid_controller import grid_gains as gains
from simventurebench.protocol.building import ROOM_DESIGN
from simventurebench.protocol.config import ROOMS as SCORED_ROOMS
from simventurebench.protocol.seeds import SEED_LIST_ID, seed_day
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT
from simventurebench.analysis.runs import load_run
from simventurebench.analysis.kpi import compute_kpis, ROOM_VOLUMES
from simventurebench.runners.sweep import APPROX_RSS_MB_PER_WORKER, default_max_workers, map_configs

# ── Locked protocol ───────────────────────────────────────────────────────────
#: Integral time constants [min], log-spaced from Pistochini's plateau up to the
#: incumbent. 520 is included so the sweep can return the status quo.
TAU_I_MIN: tuple[float, ...] = (8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 520.0)

#: Proportional gain magnitudes [ACH/ppm], half-incumbent to above-Pistochini.
#: 0.0064 is the incumbent; 0.0219 is the corrected literature value.
KP_MAGNITUDE: tuple[float, ...] = (0.0032, 0.0064, 0.0128, 0.0219, 0.0320)

#: Derivative handling, :data:`simventurebench.controllers.pid_controller.TAU_D_MIN`:
#: {"kd_ratio": 0.3619, "kd_zero": 0.0} [min]. It lives there with the gain mapping
#: (``gains``), which PID-PerRoom's baseline shares.

# The grid endpoints are the shared search box (simventurebench.controllers.pid_controller). Asserted
# rather than imported, because the grid's protocol is locked and its literals must stay
# readable here -- but the two must never disagree, or the LLM tuner and the
# classical sweep silently stop searching the same space (see pid_controller.KP_MAGNITUDE_BOUNDS).
assert (min(KP_MAGNITUDE), max(KP_MAGNITUDE)) == KP_MAGNITUDE_BOUNDS, \
    "PID grid k_p endpoints drifted from pid_controller.KP_MAGNITUDE_BOUNDS"
assert (min(TAU_I_MIN), max(TAU_I_MIN)) == TAU_I_BOUNDS_MIN, \
    "PID grid tau_i endpoints drifted from pid_controller.TAU_I_BOUNDS_MIN"

#: The recorded grid controlled all 14 rooms and scored four. The other ten cost only
#: run time: rooms share no air, so they do not change the four scored rooms' CO2.
ROOMS       = list(ROOM_DESIGN)
EVAL_ROOMS  = list(SCORED_ROOMS)     # the rooms the paper reports
N_DAYS      = 100
TIMESTEP    = 10                     # the interval every reported run uses
SETPOINT    = CO2_OPERATING_TARGET   # what the PID tracks
CO2_LIMIT   = CO2_SCORING_LIMIT      # what the sweep is scored against
RESULTS_DIR = (paths.RESULTS / "pid_gain_grid")

#: The incumbent, for marking it on the front. Same field order as the grid key
#: and as :func:`config_tag`, so the two can never be passed out of step.
INCUMBENT: tuple[float, float, str] = (520.0, 0.0064, "kd_ratio")
# ─────────────────────────────────────────────────────────────────────


def config_tag(tau_i: float, kp_magnitude: float, kd_mode: str) -> str:
    """Filesystem-safe identifier for one grid point."""
    return f"{kd_mode}_ti{tau_i:g}_kp{kp_magnitude:g}".replace(".", "p")


def run_single_config(
    tau_i: float,
    kp_magnitude: float,
    kd_mode: str,
    n_days: int = N_DAYS,
    quiet: bool = False,
    out_root: str | Path = RESULTS_DIR,
) -> Path:
    """Simulate one grid point over the shared seeded days.

    Every config sees the identical occupancy realisations (:mod:`simventurebench.protocol.seeds`), so
    the front compares gains rather than luck.

    Args:
        tau_i:        Integral time constant [min].
        kp_magnitude: |k_p| [ACH/ppm].
        kd_mode:      Key of :data:`TAU_D_MIN`.
        n_days:       Simulated days.
        quiet:        Suppress the per-day progress bar.
        out_root:     Results root. Passed explicitly rather than read from the
                      module global, because :mod:`simventurebench.runners.sweep` uses ``spawn``:
                      workers re-import this module and would see the default,
                      not whatever ``--output-dir`` set in the parent.

    Returns:
        The directory results were written to.
    """
    kp, ki, kd = gains(tau_i, kp_magnitude, kd_mode)
    out_dir = Path(out_root) / config_tag(tau_i, kp_magnitude, kd_mode)

    sim = BuildingSimulator(rooms=ROOMS, timestep=TIMESTEP)
    logger = ExperimentLogger(rooms=ROOMS, n_days=n_days, timestep=TIMESTEP)
    pids = {r: PIDController(kp=kp, ki=ki, kd=kd, setpoint=SETPOINT) for r in ROOMS}

    seed_day(0)
    sim.reset()

    days = range(n_days)
    for day in (days if quiet else tqdm(days, desc=config_tag(tau_i, kp_magnitude, kd_mode))):
        for pid in pids.values():
            pid.reset()
        while not sim.day_complete:
            if sim.in_working_hours:
                vent = {r: pids[r](sim.co2[r], dt=TIMESTEP) for r in ROOMS}
            else:
                vent = {r: 0.0 for r in ROOMS}
            sim.step(vent)
            logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)
        if day + 1 < n_days:
            seed_day(day + 1)
            sim.next_day()

    logger.save(str(out_dir), prefix="pid_")
    return out_dir


def _run_grid_point(job: tuple[float, float, str, int, str]) -> str:
    """Worker entry point: run one grid point, return its directory.

    Module-level and picklable on purpose -- :mod:`simventurebench.runners.sweep` uses ``spawn``, so a
    closure or a lambda cannot cross the process boundary. Returns ``str`` rather
    than ``Path`` for the same reason: fewer moving parts in the pickle.

    Args:
        job: ``(tau_i, kp_magnitude, kd_mode, n_days, out_root)``.

    Returns:
        The results directory, as a string.
    """
    tau_i, kp_magnitude, kd_mode, n_days, out_root = job
    return str(run_single_config(tau_i, kp_magnitude, kd_mode,
                                 n_days=n_days, quiet=True, out_root=out_root))


def score(run_dirs: dict[tuple, Path]) -> pd.DataFrame:
    """Score every config on the two axes the paper reports.

    ``%time>800`` and ``ACH·h``, averaged over :data:`EVAL_ROOMS` -- the rooms the
    paper actually reports, which the old harness did not match.

    Args:
        run_dirs: Grid point -> results directory.

    Returns:
        One row per config, with the gains, both axes, and the Pareto flag.
    """
    loaded = {config_tag(*k): load_run(str(d), prefix="pid_", rooms=EVAL_ROOMS)
              for k, d in run_dirs.items()}
    _, daily = compute_kpis(loaded, room_volumes=ROOM_VOLUMES, co2_limit=CO2_LIMIT)

    rows = []
    for (tau_i, kp_magnitude, kd_mode), _ in run_dirs.items():
        tag = config_tag(tau_i, kp_magnitude, kd_mode)
        run = daily.xs(tag, level="run")
        kp, ki, kd = gains(tau_i, kp_magnitude, kd_mode)
        rows.append({
            "kd_mode": kd_mode, "tau_i_min": tau_i, "kp_magnitude": kp_magnitude,
            "kp": kp, "ki": ki, "kd": kd,
            "pct_time_above_limit": float(run["pct_time_above_limit"].mean()),
            "vent_ach_h": float(run["vent_ach_h"].mean()),
            "max_co2_ppm": float(run["max_co2_ppm"].mean()),
            "exceedance_ppm_min": float(run["exceedance_ppm_min"].mean()),
            "is_incumbent": (tau_i, kp_magnitude, kd_mode) == INCUMBENT,
        })
    df = pd.DataFrame(rows)
    df["on_front"] = _pareto_mask(df[["pct_time_above_limit", "vent_ach_h"]].values)
    return df.sort_values(["pct_time_above_limit", "vent_ach_h"]).reset_index(drop=True)


def _pareto_mask(costs: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows; both columns are lower-is-better.

    Row ``i`` is dominated when some other row is no worse on every axis and
    strictly better on at least one. Written as "is i dominated by anyone" rather
    than "who does i knock out", because the latter reads identically and is easy
    to get backwards -- an earlier version of this function did exactly that and
    eliminated the dominators instead of the dominated.
    """
    keep = np.ones(len(costs), dtype=bool)
    for i, c in enumerate(costs):
        dominates_i = np.all(costs <= c, axis=1) & np.any(costs < c, axis=1)
        keep[i] = not dominates_i.any()
    return keep


def pick_knee(df: pd.DataFrame) -> pd.Series:
    """Return the front point nearest the utopia corner.

    Min-max normalises both axes **across the front only**, then takes the
    smallest Euclidean distance to (0, 0). Fixed before the sweep ran.

    Args:
        df: Output of :func:`score`.

    Returns:
        The chosen row.
    """
    front = df[df["on_front"]].copy()
    for col in ("pct_time_above_limit", "vent_ach_h"):
        lo, hi = front[col].min(), front[col].max()
        front[col + "_n"] = 0.0 if hi == lo else (front[col] - lo) / (hi - lo)
    front["distance"] = np.hypot(front["pct_time_above_limit_n"], front["vent_ach_h_n"])
    return front.loc[front["distance"].idxmin()]


def report(df: pd.DataFrame, n_days: int = N_DAYS) -> None:
    """Print the whole front and the pick, and write both to disk."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "front.csv", index=False)

    cols = ["kd_mode", "tau_i_min", "kp_magnitude", "pct_time_above_limit",
            "vent_ach_h", "max_co2_ppm", "on_front", "is_incumbent"]
    print("\n" + "=" * 78)
    print(f"  ALL {len(df)} CONFIGS  (seed list {SEED_LIST_ID}, {n_days} d, "
          f"{TIMESTEP}-min, eval rooms {EVAL_ROOMS})")
    print("=" * 78)
    print(df[cols].to_string(index=False))

    knee = pick_knee(df)
    inc = df[df["is_incumbent"]]
    print("\n" + "=" * 78)
    print("  PARETO FRONT")
    print("=" * 78)
    print(df[df["on_front"]][cols].to_string(index=False))

    print("\n  KNEE (nearest utopia corner on the normalised front):")
    print(f"    tau_i={knee['tau_i_min']:g} min  |k_p|={knee['kp_magnitude']:g}  "
          f"{knee['kd_mode']}")
    print(f"    k_p={knee['kp']:.6f}  k_i={knee['ki']:.8f}  k_d={knee['kd']:.6f}")
    print(f"    %>{CO2_SCORING_LIMIT:.0f} {knee['pct_time_above_limit']:.3f}   ACH.h {knee['vent_ach_h']:.3f}")

    if not inc.empty:
        i = inc.iloc[0]
        print(f"\n  INCUMBENT (tau_i=520, |k_p|=0.0064, kd_ratio):")
        print(f"    %>{CO2_SCORING_LIMIT:.0f} {i['pct_time_above_limit']:.3f}   ACH.h {i['vent_ach_h']:.3f}"
              f"   on_front={bool(i['on_front'])}")
        dominates = ((df["pct_time_above_limit"] <= i["pct_time_above_limit"])
                     & (df["vent_ach_h"] <= i["vent_ach_h"])
                     & ((df["pct_time_above_limit"] < i["pct_time_above_limit"])
                        | (df["vent_ach_h"] < i["vent_ach_h"])))
        n = int(dominates.sum())
        print(f"    configs strictly dominating it: {n}")
        if n == 0:
            print("    => nothing dominates the incumbent. Per the locked protocol, KEEP IT and report that.")

    (RESULTS_DIR / "knee.json").write_text(json.dumps(
        {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v)
         for k, v in knee.to_dict().items()}, indent=2, default=float))
    print(f"\n  Written: {RESULTS_DIR}/front.csv and knee.json")


def main() -> None:
    """Run the locked PID gain grid."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true",
                    help="2 configs x 2 days, to check wiring only")
    ap.add_argument("--max-workers", type=int, default=None,
                    help="parallel processes (default: cpu_count - 2). Pass 1 for "
                         "the serial path the byte-identity check is made against.")
    ap.add_argument("--output-dir", default=None,
                    help="override the results directory (for the parallel-vs-serial check)")
    ap.add_argument("--picks", action="store_true",
                    help="only the per-room picks of pid_gain_grid/per_room_oracle_split.csv, selected on "
                         "the protocol days: PID (per-room) on a further day set (--day-set)")
    args = ap.parse_args()
    if args.output_dir:
        global RESULTS_DIR
        RESULTS_DIR = Path(args.output_dir)

    grid = list(itertools.product(TAU_I_MIN, KP_MAGNITUDE, TAU_D_MIN))
    n_days = N_DAYS
    if args.smoke:
        grid = [(8.0, 0.0219, "kd_ratio"), INCUMBENT]
        n_days = 2
    if args.picks:
        picks = pd.read_csv(paths.RESULTS / "pid_gain_grid" / "per_room_oracle_split.csv")
        grid = [(float(p.tau_i_min), float(p.kp_magnitude), str(p.kd_mode)) for p in picks.itertuples()]

    print(f"PID grid: {len(grid)} configs x {n_days} d x {len(ROOMS)} rooms "
          f"@ {TIMESTEP} min, seeded ({SEED_LIST_ID})")
    workers = args.max_workers if args.max_workers is not None else default_max_workers()
    print(f"         {workers} worker process(es), "
          f"~{workers * APPROX_RSS_MB_PER_WORKER / 1024:.1f} GB resident")

    t0 = time.perf_counter()
    jobs = [(tau_i, kp, kd_mode, n_days, str(RESULTS_DIR))
            for tau_i, kp, kd_mode in grid]
    dirs = map_configs(_run_grid_point, jobs, max_workers=workers, desc="configs")
    run_dirs = {k: Path(d) for k, d in zip(grid, dirs)}
    print(f"\nSimulated {len(grid)} configs in {time.perf_counter() - t0:.1f}s")

    if args.picks:  # four points have no front: the picks are scored where they are used
        return
    report(score(run_dirs), n_days=n_days)


if __name__ == "__main__":
    main()
