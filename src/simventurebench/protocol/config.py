"""Shared configuration for multi-room, single-simulation experiments.

Edit these constants to change the baseline setup for every shared multi-room
runner. Keep them aligned across controllers when comparing results so KPI
differences come from the control strategy, not from scenario drift.
"""

from simventurebench.protocol.ventilation import CO2_OVER_VENT_FLOOR

# Use `None` to load the simulator's default configuration file 'config_min_RL.json'. Set this only when you intentionally want every shared runner to use a different building or scenario definition.
CONFIG = None

#: The four rooms the benchmark controls and scores. The building has 14
#: (:data:`simventurebench.protocol.building.ROOM_DESIGN`); occupants move through all of
#: them, so all are simulated, but the other ten are neither controlled nor scored.
ROOMS = [1, 6, 9, 14]
#: The two meeting rooms, where nearly all time above the limit occurs (the paired tests).
MEETING_ROOMS = [6, 9]
#: Names of the four rooms as the paper prints them.
ROOM_NAMES = {1: "Open office", 6: "Small meeting room", 9: "Large meeting room", 14: "Lunch room"}

# Reduce this for quicker iteration; increase it for more stable evaluation
# metrics. Changing it here affects all shared multi-room runners.
N_DAYS = 100

# Minutes per control step. Change this only when the controllers and any
# forecast assumptions are meant to run at a different temporal resolution.
TIMESTEP = 10


# ── Inference backend ────────────────────────────────────────────────────────
# One switch for every shared multi-room runner. Model ids are LOGICAL names
# from simventurebench.llm.providers.MODEL_REGISTRY -- never provider-specific strings, so
# switching PROVIDER does not require a second constant per model.
#
# ⚠️ Backends are NOT interchangeable. A local-vs-hosted check (2026-08-23) replayed 109
# identical states through LM Studio (local, Q4_K_M) and OpenRouter (hosted):
# only 42.2 % of decisions matched, with the local artifact ventilating harder
# in 61 of 63 disagreements (+25 % air over the day). Never mix providers within
# an arm, and hold the provider fixed across arms being compared.
PROVIDER = "lmstudio"        # "lmstudio" (local) | "openrouter" | "anthropic" (hosted)
MODEL = "ministral-8b"       # logical name; resolved per provider by the registry
REFLECT_MODEL = "ministral-8b"   # nightly lesson-writer (LLM-Loop / ablation)
REQUEST_TIMEOUT_S = 120.0    # per-call timeout for hosted providers

# ── Concurrency ──────────────────────────────────────────────────────────────
# The four study rooms are independent within a timestep -- each owns its
# controller, agent and HTTP client and writes only its own action -- so their
# LLM calls can be issued concurrently. The nightly reflection is per-room too,
# and is the larger win (~9 s per call).
#
# 🔴 The safe worker count DEPENDS ON THE PROVIDER, and not for performance
# reasons. Measured 2026-08-23 on 24-32 identical states at temperature 0:
#
#   LM Studio   4 workers -> 2.28x, output bit-identical to serial (32/32)
#   OpenRouter 16 workers -> 9.95x, but only 20-22/24 decisions reproduce
#
# Both providers are reproducible when called SERIALLY *on a stateless arm*.
# Under concurrency, server-side continuous batching makes a result depend on
# which other requests share its batch, which we neither control nor observe, so
# hosted runs default to serial and must be opted into parallelism explicitly.
# See simventurebench.llm.parallel.default_workers().
#
# 🔴 QUALIFIED 2026-08-24: this does NOT hold for the SELF-CONDITIONING
# arms (LLM-Loop, the ablation), which feed their own output back into the next
# prompt via the lesson store. Three 2-day 4-worker runs gave three distinct
# trajectories, and two SERIAL runs diverged as well -- day 0 byte-identical,
# day 1 not, i.e. the divergence appears once lessons enter the prompt. Serial is
# therefore not a fix for these arms, only a 2.6x slowdown. Claim statistical
# reproducibility across seeds, not byte reproducibility. See docs/llm-serving.md.
MAX_WORKERS = None           # None = derive from PROVIDER; set an int to override

# ── Lesson-loop evaluator ────────────────────────────────────────────────────
# CO2 floor below which the DeterministicEvaluator calls ventilation wasteful.
# Previously duplicated verbatim in three runners, where the copies could drift
# apart silently.
#
# ✅ RE-DERIVED 2026-08-24: 650 -> 550, restoring the original
# "150 ppm below the target" margin now that 800 was scoring-only and the
# operating target was 700. At 650 the legitimate band was only 50 ppm wide.
#
# Not chosen by that arithmetic alone. Replaying the real _detect_over_ventilation
# across four 100-day runs and scoring a flagged window as a FALSE POSITIVE when
# CO2 breaks the 700 ppm target within the hour after it:
#
#   floor    llm_lessons           pid                mpc_forecast
#   550      71 win, 18 % FP    0 win              2 win,   0 % FP
#   650     277 win, 17 % FP  249 win, 20 % FP   267 win,  56 % FP
#
# At 650 more than half of MPC's "you over-ventilated" advice precedes a real
# breach -- i.e. an anticipatory controller is told to stop anticipating. The rule
# does not go dead at 550: 71 windows survive with mean in-window CO2 of 461 ppm,
# near-empty rooms (outdoor is 415) being ventilated, which is what it is for.
# 550 is also DeterministicEvaluator's own class default; 650 was only ever this
# override. The derivation and its runs were development work not included here.
#
# ⚠️ Derived from runs before the target/limit split (v2 prompt, 800 ppm target).
# The plant dynamics carry over; the controller behaviour does not. Re-check on
# seeded classical runs.
# 🔴 2026-09-16: no longer a literal. The target moved to 1000 ppm (limit
# EN 16798-1 Cat II, 1215), and the table above was measured at the old 700 ppm target,
# so the floor is carried as the same fraction of the outdoor->target band (550 -> 692).
# PROVISIONAL until re-derived on post-fix seeded runs.
OVER_VENT_FLOOR = CO2_OVER_VENT_FLOOR
