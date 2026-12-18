"""Shared occupancy seed list for the paired experimental design.

Every arm runs the identical 100 occupancy realisations: day *i* is generated with
seed ``SEEDS[i]`` in every runner. This is what makes the arms comparable
day-by-day (paired Wilcoxon / paired t / Friedman) rather than as independent
groups, and it structurally removes the "your baseline drew unlucky days"
objection.

archABM exposes no seed parameter of its own -- it drives agent schedules off
Python's global :mod:`random` module (``src/simventurebench/sim/archabm/event_model.py``,
``actions.py``, ``event_generator.py``, ``place.py``). Seeding that global stream
immediately before a day is simulated is therefore the only available lever, and
it is sufficient: the event, priority and duration draws depend on schedules and
occupant counts only, never on CO2 or on the ventilation action, so the same seed
yields byte-identical occupancy whatever the controller does.

.. warning::
   Any controller that itself draws from the global :mod:`random` module breaks
   the pairing, because it consumes draws the other arms do not, unless its calls
   run inside :func:`isolate_global_rng`. The classical runner shields every
   controller build, reset and call this way; the LLM runners shield their calls.
   A day loop written elsewhere must do the same, or give the controller a private
   :class:`numpy.random.Generator` -- see :mod:`simventurebench.protocol.sensor_noise`.

Usage in a runner::

    from simventurebench.protocol.seeds import seed_day

    for day in range(N_DAYS):
        seed_day(day)           # before the first step of the day
        while not sim.day_complete:
            ...
        sim.next_day()

The list was drawn once with ``random.Random(20260823).sample(range(1_000_000,
9_999_999), 100)`` and is checked in verbatim: the literals below are the
artifact, not the generator.

A second list, ``v2-100d``, scores arms on days that no design decision has seen
(drawn 2026-11-13 with ``random.Random(20261113).sample(range(1_000_000,
9_999_999), 100)``, sorted; disjoint from ``v1-100d`` and below the RL training
seeds, which start at 10,000,000). It is selected for a whole process by setting
the environment variable ``SVB_SEED_LIST=v2-100d``; runs on it write to
directories ending in :data:`SEED_LIST_SUFFIX` and are paired with each other,
never with ``v1-100d`` runs.

Three further lists, ``v3-100d`` to ``v5-100d``, measure how much an arm's result depends
on the set of days (drawn 2026-11-14 with ``random.Random(20261114).sample(range(1_000_000,
9_999_999), 320)``, entries of ``v1-100d`` and ``v2-100d`` removed, the first 300 split in
draw order into three lists of 100, each sorted).
"""
from __future__ import annotations

import os
import random
from contextlib import contextmanager
from typing import Iterator

_SEEDS_V1: tuple[int, ...] = (
    1042001, 1096783, 1116771, 1133285, 1276929,
    1426129, 1674377, 1960958, 1977405, 2041262,
    2061914, 2126738, 2185710, 2329179, 2380842,
    2500946, 2761406, 2895179, 2944314, 2986097,
    3313412, 3319262, 3357132, 3391546, 3427302,
    3442622, 3559360, 3653276, 3768254, 4074254,
    4123510, 4155820, 4220667, 4263564, 4320270,
    4324420, 4445784, 4497122, 4773980, 4811300,
    4905996, 4924953, 5014840, 5152596, 5156700,
    5490963, 5522863, 5551800, 5561196, 5618348,
    5851180, 5917132, 6090284, 6094555, 6274462,
    6278472, 6438028, 6450669, 6490233, 6820012,
    6844346, 6866551, 7064633, 7088521, 7220391,
    7250480, 7294652, 7349440, 7353984, 7495937,
    7575116, 7761044, 7764487, 7833128, 7974606,
    8031543, 8179961, 8185742, 8450704, 8456422,
    8473967, 8716386, 8847092, 8895419, 8927709,
    8935894, 9111709, 9141356, 9150449, 9335286,
    9364031, 9374735, 9484054, 9643383, 9663050,
    9696668, 9791584, 9858423, 9949109, 9993772,
)

_SEEDS_V2: tuple[int, ...] = (
    1012691, 1031515, 1122751, 1161430, 1235301,
    1306125, 1310108, 1445290, 1521317, 1786482,
    1812411, 1815730, 1837701, 1874310, 1885251,
    2063843, 2102137, 2201417, 2275582, 2530750,
    2571903, 2594403, 2656360, 2746750, 2840651,
    3102143, 3191507, 3213321, 3223082, 3251996,
    3269840, 3325940, 3424563, 3625641, 3641334,
    3712429, 3729080, 3782772, 3903647, 3997276,
    4419001, 4473421, 4589679, 4668753, 4901881,
    5054352, 5171147, 5192631, 5389433, 5525707,
    5614271, 5744124, 5802077, 6025403, 6093082,
    6114036, 6170490, 6218858, 6241640, 6263970,
    6331978, 6463425, 6577704, 6870751, 6901979,
    6995602, 7004359, 7108215, 7233346, 7257154,
    7475894, 7567759, 7611200, 7613302, 7617501,
    7630434, 7841071, 7985520, 8009930, 8029248,
    8282998, 8289425, 8375030, 8682895, 8824918,
    8954699, 9083783, 9154719, 9183942, 9383496,
    9419479, 9448081, 9460499, 9609232, 9646379,
    9686248, 9739736, 9789271, 9806593, 9883072,
)

_SEEDS_V3: tuple[int, ...] = (
    1198041, 1412018, 1444904, 1473850, 2020489,
    2074986, 2243397, 2838049, 2893382, 3069398,
    3095465, 3163635, 3350728, 3367005, 3488172,
    3502315, 3509018, 3522431, 3526783, 3580379,
    3589669, 3590118, 3889343, 3951584, 3955925,
    3976857, 3997018, 4018666, 4079004, 4096173,
    4203769, 4243651, 4281657, 4412052, 4448037,
    4540644, 4686197, 4696425, 4787686, 4965898,
    5007614, 5041758, 5075623, 5266017, 5317010,
    5442773, 5548686, 5725127, 5883107, 6394642,
    6469350, 6580084, 6604456, 6880565, 6930174,
    6984012, 6993462, 7076914, 7098895, 7163773,
    7213688, 7232180, 7306271, 7357771, 7441066,
    7554557, 7621209, 7661741, 7798935, 8043847,
    8057832, 8089665, 8124786, 8125773, 8212121,
    8251938, 8341439, 8343868, 8351049, 8630386,
    8635012, 8673558, 8722648, 9009117, 9067822,
    9126045, 9171493, 9268183, 9275848, 9303514,
    9341452, 9394516, 9474159, 9478842, 9595999,
    9697829, 9768915, 9832330, 9834102, 9977740,
)

_SEEDS_V4: tuple[int, ...] = (
    1115204, 1122340, 1331603, 1479666, 1511560,
    1577385, 1635237, 1660144, 1759258, 1764710,
    1912274, 1942230, 1965459, 2207269, 2223735,
    2230379, 2487042, 2719882, 2721149, 2796436,
    2896824, 2960652, 3090521, 3377737, 3457968,
    3476695, 3675709, 3677833, 3744356, 3832494,
    3837685, 3839239, 3896121, 3939041, 3960438,
    4078117, 4331965, 4416020, 4432922, 4457233,
    4855370, 4953412, 4958702, 5214243, 5245036,
    5258164, 5321162, 5457732, 5524330, 5560846,
    5575775, 5607489, 5687814, 5866598, 5907650,
    5928330, 5958866, 6024020, 6033217, 6082436,
    6106776, 6130187, 6424091, 7111771, 7140877,
    7220917, 7258548, 7259657, 7270061, 7318197,
    7324882, 7584287, 7602893, 7765843, 7809602,
    7891291, 7968719, 8106903, 8260088, 8264698,
    8269945, 8362636, 8369385, 8385603, 8445404,
    8491136, 8546545, 8595153, 8701117, 8832252,
    8842023, 9072775, 9097285, 9177834, 9428582,
    9520469, 9576563, 9703095, 9758133, 9878662,
)

_SEEDS_V5: tuple[int, ...] = (
    1003574, 1266859, 1442872, 1993170, 2059831,
    2096188, 2124667, 2137923, 2208355, 2328243,
    2340216, 2402978, 2449765, 2455010, 2528648,
    2616205, 2650257, 2670801, 2854227, 2872775,
    2891316, 3011036, 3041949, 3073642, 3092110,
    3095897, 3280269, 3464237, 3559305, 3716504,
    3865214, 4032719, 4067866, 4339912, 4342374,
    4601395, 4728696, 4761887, 4795024, 4829354,
    5033840, 5089728, 5123334, 5183666, 5263292,
    5350868, 5391284, 5405811, 5579837, 5615956,
    5730164, 5815964, 5986274, 5993146, 6133456,
    6186226, 6295832, 6300593, 6349542, 6695249,
    6712264, 6735145, 6745890, 6806714, 6839002,
    6857357, 6896825, 7052668, 7464835, 7483558,
    7485655, 7510407, 7527107, 7666445, 7696755,
    7838176, 7873645, 8046375, 8256741, 8361537,
    8375938, 8432120, 8494131, 8643627, 8677708,
    8726284, 8735025, 8744685, 8902966, 8960369,
    8993232, 9090257, 9168977, 9395892, 9550471,
    9562414, 9679967, 9753711, 9924598, 9955092,
)

SEED_LISTS: dict[str, tuple[int, ...]] = {
    "v1-100d": _SEEDS_V1, "v2-100d": _SEEDS_V2,
    "v3-100d": _SEEDS_V3, "v4-100d": _SEEDS_V4, "v5-100d": _SEEDS_V5,
}
DEFAULT_SEED_LIST: str = "v1-100d"

#: Identifier logged with every run so results can be tied to the seed list that
#: produced them. Runs made with different lists are not paired and must not be
#: compared day-by-day.
# shortcut: the environment selects the list for the whole process, so every runner,
# its pairing check and its tracker row agree without a flag in each runner; a CLI
# flag would need SEED_LIST_ID re-read through the module wherever it is imported.
SEED_LIST_ID: str = os.environ.get("SVB_SEED_LIST", DEFAULT_SEED_LIST)
if SEED_LIST_ID not in SEED_LISTS:
    raise ValueError(f"SVB_SEED_LIST={SEED_LIST_ID!r} is not one of {sorted(SEED_LISTS)}")
SEEDS: tuple[int, ...] = SEED_LISTS[SEED_LIST_ID]

#: Appended to result directories of runs on a non-default list, so they can never
#: land in -- or be read as -- a run on the default list.
SEED_LIST_SUFFIX: str = "" if SEED_LIST_ID == DEFAULT_SEED_LIST else "_dayset" + SEED_LIST_ID.split("-")[0].lstrip("v")


def seed_day(day: int, seed_list: str | None = None) -> int:
    """Seed the global RNG for one simulated day of the shared protocol.

    Call this once per day, before the day's first ``sim.step()``.

    Args:
        day: Zero-based day index within the run.
        seed_list: Key of :data:`SEED_LISTS`. None uses the process's list,
            :data:`SEED_LIST_ID`; the library passes its scenario's list.

    Returns:
        The seed applied, for logging.

    Raises:
        IndexError: If ``day`` is outside the checked-in list. The list is
            deliberately finite -- extending a run past it would silently break
            pairing with every arm already run.
    """
    list_id = SEED_LIST_ID if seed_list is None else seed_list
    seeds = SEED_LISTS[list_id]
    if not 0 <= day < len(seeds):
        raise IndexError(
            f"day {day} is outside the {len(seeds)}-entry seed list "
            f"'{list_id}'. Runs longer than {len(seeds)} days cannot be "
            "paired with existing results; extend SEEDS deliberately and bump "
            "SEED_LIST_ID if that is really what you want."
        )
    seed = seeds[day]
    random.seed(seed)
    return seed


@contextmanager
def isolate_global_rng() -> Iterator[None]:
    """Run a block without letting it advance the global RNG the simulator draws from.

    The seeded occupancy is drawn from Python's global ``random`` generator as the
    simulator steps, so anything else that draws from it mid-day shifts every
    later occupancy draw that day. The LLM stack does: the OpenAI client draws its
    retry jitter from ``random.random`` (``openai/_base_client.py``), so one retried
    request -- a cold model, a transient 5xx -- silently unpairs the day while the
    call itself reports success. Found 2026-09-24 when a 2-day LLM-Lessons re-run started
    on a model LM Studio had unloaded for idleness: day 0 diverged, day 1 (reseeded)
    did not. Wrap every LLM call or batch in this; the simulator then sees exactly
    the draws it would see with no LLM at all.
    """
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)
