"""Vibration Trend Classification and Onset Estimation.

Reads <id>.in (one JSON line: {"timestamps": [...], "values": [...]}) from
MAKEFUN_INPUT_DIR (default /input) and writes <id>.out (one JSON line:
{"label": ..., "onset_time": ...}) to MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure standard library, deterministic, no randomness.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

LOG3 = math.log10(3.0)


def _med(xs):
    return median(xs) if xs else 0.0


def _sigma(xs):
    """Robust sigma (MAD based) of a list of log values."""
    if len(xs) < 3:
        return 0.0
    m = _med(xs)
    return 1.4826 * _med([abs(x - m) for x in xs])


def _winsor_sigma(vals):
    """MAD-based sigma of group medians, dropping one extreme outlier
    group (e.g. a group already past a step) when it dominates."""
    if len(vals) < 3:
        return 0.0
    m = _med(vals)
    devs = sorted(abs(x - m) for x in vals)
    if len(devs) >= 4 and devs[-1] > 3.0 * max(devs[-2], 1e-9):
        keep = [x for x in vals if abs(x - m) < devs[-1] - 1e-12]
        if len(keep) >= 3:
            vals = keep
            m = _med(vals)
    return 1.4826 * _med([abs(x - m) for x in vals])


# ---------------------------------------------------------------- floor


def detect_floor(t, v):
    """Return a boolean list: True where the reading is a low inactive
    (floor) reading.  The floor is a tight low cluster separated from the
    active readings by a clear multiplicative gap in value and either
    interleaved with the active readings in time, or forming a dip whose
    active level is the same on both sides, or drifting (a wide low
    cluster) behind a large gap.  A single large gap that merely splits
    two plateaus of a step is rejected by these tests.
    """
    n = len(v)
    is_floor = [False] * n
    if n < 4:
        return is_floor
    med_v = _med(v)
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    # candidate gaps: consecutive sorted values, ratio >= 1.4, split below
    # the overall median (the floor is the low cluster).
    cands = []
    for k in range(n - 1):
        a, b = sv[k], sv[k + 1]
        if a <= 0 or b <= 0:
            continue
        if b > med_v:
            continue
        r = b / a
        if r >= 1.4:
            cands.append((r, k, a, b))
    cands.sort(key=lambda c: -c[0])
    for ratio, k, a, b in cands:
        low_idx = set(order[: k + 1])
        high_idx = set(order[k + 1:])
        if len(low_idx) < 1 or len(high_idx) < 3:
            continue
        low_vals = [v[i] for i in low_idx]
        high_vals = [v[i] for i in high_idx]
        low_med = _med(low_vals)
        high_med = _med(high_vals)
        # time structure: how often does the series switch clusters?
        crossings = 0
        prev = None
        for i in range(n):
            cur = i in low_idx
            if prev is not None and cur != prev:
                crossings += 1
            prev = cur
        # is the high level the same before and after the low block?
        t_first_low = min(t[i] for i in low_idx)
        t_last_low = max(t[i] for i in low_idx)
        hb = [v[i] for i in high_idx if t[i] < t_first_low]
        ha = [v[i] for i in high_idx if t[i] > t_last_low]
        both_sides = False
        if hb and ha:
            mb, ma = _med(hb), _med(ha)
            if mb > 0 and ma > 0 and max(mb, ma) / min(mb, ma) <= 1.6:
                both_sides = True
        drift = max(low_vals) / min(low_vals) if min(low_vals) > 0 else 1.0
        # (e) a single low block far below a flat high level: a leading /
        # trailing inactive block.  A step's low plateau is at least ~0.2x
        # its high plateau in practice, and a two-stage rise makes the
        # high cluster non-flat, so both stay out of this rule.
        high_flat = (max(high_vals) / min(high_vals) <= 1.8
                     if min(high_vals) > 0 else False)
        single_block = crossings <= 2 and len(low_idx) >= 3
        if crossings >= 3 or both_sides or (ratio >= 5.0 and drift >= 2.5) \
                or (single_block and ratio >= 3.0 and high_flat
                    and low_med <= 0.15 * high_med):
            thr = math.sqrt(a * b)
            for i in range(n):
                if v[i] <= thr:
                    is_floor[i] = True
            return is_floor
    return is_floor


# ---------------------------------------------------------------- glitch


def detect_glitches(t, lv, active_idx):
    """Mark isolated readings far from their time-neighbours.

    lv: log10 values for every reading.  active_idx: indices (time order)
    of active readings.  Returns a set of indices (into the full arrays)
    that are glitches.  Glitches still count as active readings for the
    count/span rules, they are only left out of level estimates.
    """
    glitch = set()
    m = len(active_idx)
    if m < 5:
        return glitch
    for pos in range(m):
        i = active_idx[pos]
        nb = []
        for d in range(1, 5):
            if pos - d >= 0:
                nb.append(lv[active_idx[pos - d]])
            if pos + d < m:
                nb.append(lv[active_idx[pos + d]])
        if len(nb) < 4:
            continue
        med_nb = _med(nb)
        # neighbours must agree with each other (not a ramp / transition)
        if max(nb) - min(nb) > 0.5:
            continue
        if abs(lv[i] - med_nb) > LOG3:
            glitch.add(i)
    return glitch


# ---------------------------------------------------------------- classify


def tail_decision(t, lv, active, glitch, clean, pos0, base, thresh):
    """Decide a departure that cannot be confirmed (too few post-onset
    readings / too short a span): a lone elevation or a decaying tail is
    a transient (no_change); a clear tail-only departure is rule C
    (insufficient_data)."""
    post_act = [i for i in active if t[i] >= t[clean[pos0]]]
    elev_post = [i for i in post_act
                 if i not in glitch and lv[i] > base + thresh]
    if len(elev_post) <= 1:
        return "no_change", None
    peak = max(lv[i] for i in elev_post)
    last_e = lv[elev_post[-1]]
    if peak - last_e >= 0.5 * (peak - base) and last_e - base < thresh:
        return "no_change", None
    return "insufficient_data", None


def classify(t, v):
    n = len(v)
    if n < 4:
        return "insufficient_data", None
    lv = [math.log10(x) if x > 0 else -9.0 for x in v]

    is_floor = detect_floor(t, v)
    active = [i for i in range(n) if not is_floor[i]]

    # Rules A / B (glitches count as active readings; floor does not).
    if len(active) < 15:
        return "insufficient_data", None
    if t[active[-1]] - t[active[0]] < 14.0:
        return "insufficient_data", None

    glitch = detect_glitches(t, lv, active)
    clean = [i for i in active if i not in glitch]
    if len(clean) < 15:
        return "insufficient_data", None

    # Group consecutive clean readings (groups of 6) for robust levels.
    g = 6
    groups = []
    for s in range(0, len(clean), g):
        idxs = clean[s:s + g]
        groups.append({
            "idx": idxs,
            "med": _med([lv[i] for i in idxs]),
            "t0": t[idxs[0]],
            "t1": t[idxs[-1]],
        })
    ng = len(groups)
    if ng < 3:
        return "no_change", None

    # Baseline level / noise from the first groups' medians (robust to a
    # transient or a step group among them).
    nb = min(6, ng)
    first_meds = [gr["med"] for gr in groups[:nb]]
    base = _med(first_meds)
    sigma_g = max(_winsor_sigma(first_meds), 0.008)
    thresh = max(0.055, 3.0 * sigma_g)
    # Hedge for a very early change: the first two groups sit well
    # below the groups that follow them (a change inside the baseline
    # window) and agree with each other.  The following groups must be
    # flat (a step's plateau) and the high level must persist to the
    # end of the series: a spike inside the window is rising, not
    # flat, and a rise keeps climbing, so neither may trigger it.
    # Compare against the median of groups 3-5, not the overall
    # median: a single cycle trough in group 1 must not trigger it.
    # Use the median of the first two groups as the base (not the
    # minimum): the minimum is biased low by a trough group.
    first2 = [gr["med"] for gr in groups[:2]]
    mid3 = [gr["med"] for gr in groups[3:6]]
    last3 = [gr["med"] for gr in groups[-3:]]
    if (nb >= 6 and abs(first2[0] - first2[1]) < 0.08
            and max(mid3) - min(mid3) < 0.10
            and _med(mid3) - _med(first2) > 0.12
            and _med(last3) - _med(first2) > 0.12):
        base = _med(first2)
        sigma_g = max(_sigma(first2), 0.008)
        thresh = max(0.055, 3.0 * sigma_g)
    # Safety net: the first groups hold two distinct flat levels (a
    # change, or an inactive block, inside the baseline window) -> the
    # baseline is the lower level.
    if nb >= 6:
        srt = sorted(first_meds)
        lo3, hi3 = srt[:3], srt[3:]
        if (srt[-1] - srt[0] > 0.5 and max(lo3) - min(lo3) < 0.10
                and max(hi3) - min(hi3) < 0.15):
            base = _med(lo3)
            sigma_g = max(_sigma(lo3), 0.008)
            thresh = max(0.055, 3.0 * sigma_g)

    # Scan for the first departure group (median above baseline + thresh).
    dep_j = None
    for j in range(1, ng):
        if groups[j]["med"] <= base + thresh:
            continue
        # not a brief transient: either many elevated readings follow,
        # or the next group is elevated too.
        start = groups[j]["idx"][0]
        pos0 = clean.index(start)
        # not a brief transient and not scattered cycle peaks: either
        # the next group is elevated too, or the elevated readings are
        # dense (>= 5 of the next 8 from the first elevated reading).
        # A slow drift plus a cycle peak can put one group median just
        # over the line with a handful of scattered high readings; the
        # density test rejects that.
        nxt = groups[j + 1]["med"] > base + thresh if j + 1 < ng else False
        sp = None
        for p in range(pos0, len(clean)):
            if lv[clean[p]] > base + thresh:
                sp = p
                break
        dense = 0
        if sp is not None:
            dense = sum(1 for i in clean[sp:sp + 8]
                        if lv[i] > base + thresh)
        if dense >= 5 or nxt:
            dep_j = j
            break
        # A departure at the very tail with too few readings left to
        # confirm it is not a transient to skip: it is rule C (or a
        # decaying transient) and must be decided now, not skipped.
        remaining = clean[pos0:]
        if len(remaining) < 7 or (t[remaining[-1]] - t[remaining[0]] < 14.0):
            return tail_decision(t, lv, active, glitch, clean, pos0,
                                 base, thresh)
        # otherwise a transient / lone elevation: keep scanning
    # Fallback: a short spike split across groups may never lift a
    # group median over the line.  Look for a run of >= 4 consecutive
    # clean readings above the threshold, within 7 days, whose median
    # is far above it (a strong elevation, not cycle peaks).  A slow
    # drift's high readings are scattered, so it has no such run.
    if dep_j is None:
        run_start = None
        for p in range(len(clean) - 3):
            run = clean[p:p + 4]
            if (t[run[-1]] - t[run[0]] <= 7.0
                    and all(lv[i] > base + thresh for i in run)
                    and _med([lv[i] for i in run]) > base + 2 * thresh):
                run_start = p
                break
        if run_start is not None:
            remaining = clean[run_start:]
            if (len(remaining) < 7
                    or (t[remaining[-1]] - t[remaining[0]] < 14.0)):
                return tail_decision(t, lv, active, glitch, clean,
                                     run_start, base, thresh)
            dep_j = next(j for j, gr in enumerate(groups)
                         if clean[run_start] in gr["idx"])
    if dep_j is None:
        return "no_change", None

    # Local pre-change level from the two groups before the departure
    # (excluding readings already above the detection threshold), then
    # walk back to the first elevated reading (one dip allowed).
    pre_groups = groups[max(0, dep_j - 2):dep_j]
    local_logs = [lv[i] for gr in pre_groups for i in gr["idx"]
                  if lv[i] <= base + thresh]
    if not local_logs:
        local_logs = [lv[i] for gr in pre_groups for i in gr["idx"]]
    local_base = _med(local_logs)
    sigma_local = _sigma(local_logs)
    thresh_low = local_base + max(0.06, 1.5 * sigma_local)
    # first clearly elevated reading at/after the departure group.
    # It must be a sustained elevation (>= 4 readings above threshold
    # within the next 5 days), not a lone cycle peak inside a group
    # that straddles a gap: a pre-gap cycle peak would otherwise make
    # the walk-back start before the gap and miss the step in it.
    dep_start = clean.index(groups[dep_j]["idx"][0])
    start_pos = None
    for p in range(dep_start, len(clean)):
        if lv[clean[p]] > base + thresh:
            t0 = t[clean[p]]
            cnt = 0
            for q in range(p, len(clean)):
                if t[clean[q]] > t0 + 5.0:
                    break
                if lv[clean[q]] > base + thresh:
                    cnt += 1
            if cnt >= 4:
                start_pos = p
                break
    if start_pos is None:
        # fallback for sparse data: first reading above threshold
        for p in range(dep_start, len(clean)):
            if lv[clean[p]] > base + thresh:
                start_pos = p
                break
    if start_pos is None:
        start_pos = dep_start
    def _walk_back(start_pos, thr):
        """Walk back from start_pos to the first elevated reading."""
        fe = start_pos
        dips = 0
        for p in range(start_pos, -1, -1):
            # Do not walk back across a large time gap: the onset lies
            # in the gap (a step across an inactive period), not
            # before it.
            if p < start_pos and t[clean[p + 1]] - t[clean[p]] > 10.0:
                break
            if lv[clean[p]] > thr:
                fe = p
            else:
                if dips < 1 and p - 1 >= 0 and lv[clean[p - 1]] > thr:
                    dips += 1
                else:
                    break
        return fe

    first_elev_pos = _walk_back(start_pos, thresh_low)
    # A gradual rise starts well before its readings clear the
    # walk-back threshold: if the two groups just before the departure
    # are already rising (the last one modestly above the baseline and
    # higher than the first), re-walk with a lower threshold to reach
    # the true start.  A step's pre groups are flat, so it never
    # triggers; a spike inside the pre groups jumps far above the
    # baseline, so the modest-elevation cap excludes it.  Cap the
    # extension at 20 days to avoid running away through baseline
    # cycle peaks.
    if (len(pre_groups) >= 2
            and 0.015 <= pre_groups[-1]["med"] - base <= 0.12
            and pre_groups[-1]["med"] > pre_groups[0]["med"]):
        # The extension threshold sits just above the local
        # pre-change level.  (Using the global baseline instead would
        # let the walk-back run away through baseline cycle peaks on
        # series whose cycles are large, e.g. dev-1, so the local
        # level is used even though it can be biased high when the
        # pre groups already hold the early rise.)
        ext_pos = _walk_back(start_pos, local_base + 0.02)
        if (ext_pos < first_elev_pos
                and t[clean[first_elev_pos]] - t[clean[ext_pos]] <= 20.0):
            first_elev_pos = ext_pos
    first_elev = clean[first_elev_pos]
    if first_elev_pos > 0:
        prev_i = clean[first_elev_pos - 1]
        # If the gap to the previous active reading holds floor readings
        # (an inactive block), the change sits at the end of that block,
        # not in its middle: anchor on the last floor reading instead.
        floor_in_gap = [i for i in range(n)
                        if is_floor[i] and t[prev_i] < t[i] < t[first_elev]]
        if floor_in_gap:
            onset = 0.5 * (max(t[i] for i in floor_in_gap)
                           + t[first_elev])
        else:
            onset = 0.5 * (t[prev_i] + t[first_elev])
    else:
        onset = t[first_elev]

    # A slow uniform drift from the start is no_change, not a break: the
    # level rises steadily before the candidate onset and the jump at the
    # candidate is small.  A genuine step / rise / spike jumps clearly.
    pre_groups = groups[:dep_j]
    if len(pre_groups) >= 4 and dep_j + 1 < ng:
        pre_first = _med([gr["med"] for gr in pre_groups[:3]])
        pre_last = _med([gr["med"] for gr in pre_groups[-3:]])
        post_first = _med([gr["med"] for gr in groups[dep_j:dep_j + 2]])
        if (pre_last - pre_first >= 0.03
                and post_first - pre_last < max(0.04, 0.7 * thresh)):
            return "no_change", None

    # Confirmation: >= 6 active readings strictly before onset spanning
    # >= 10 days, >= 7 active readings at/after onset spanning >= 14 days.
    pre_act = [i for i in active if t[i] < onset]
    post_act = [i for i in active if t[i] >= t[first_elev]]
    pre_ok = len(pre_act) >= 6 and (t[pre_act[-1]] - t[active[0]] >= 10.0)
    post_ok = len(post_act) >= 7 and (t[post_act[-1]] - t[first_elev] >= 14.0)
    if not (pre_ok and post_ok):
        return tail_decision(t, lv, active, glitch, clean,
                             first_elev_pos, base, thresh)

    # Shape classification on the post-onset clean readings.
    post_clean = [i for i in clean if t[i] >= t[first_elev]]
    post_logs = [lv[i] for i in post_clean]
    post_group_meds = [gr["med"] for gr in groups[dep_j:]]
    peak = max(post_group_meds) if post_group_meds else base
    k = len(post_clean)
    late = _med(post_logs[3 * k // 4:]) if k >= 4 else _med(post_logs)
    mid = _med(post_logs[k // 2:3 * k // 4]) if k >= 4 else late
    early_post = _med(post_logs[: max(1, k // 4)]) if k >= 4 else _med(post_logs)

    # Recurring operating levels: the level leaves the baseline, returns,
    # and leaves again more than once -> no lasting change.
    returns = 0
    seen_above = False
    seen_below = False
    for gm in post_group_meds:
        if gm > base + thresh:
            if seen_below:
                returns += 1
                seen_below = False
            seen_above = True
        else:
            if seen_above:
                seen_below = True
    if returns >= 2:
        return "no_change", None

    # spike_recovery: rises to a peak, then settles back near the baseline.
    # "Mostly" recovered counts: use the recovered fraction, and require
    # enough readings near the peak to rule out a brief step overshoot.
    n_peak = sum(1 for x in post_logs
                 if x > late + 0.5 * (peak - late)) if peak > late else 0
    recovered_frac = ((peak - late) / (peak - base)) if peak > base else 0.0
    if n_peak >= 5 and ((late - base <= thresh and peak - late >= thresh)
                        or (recovered_frac >= 0.5
                            and late - base <= 0.5 * (peak - base))):
        return "spike_recovery", onset

    # sustained_rise vs step_stable.  A two-stage rise (or one that slows)
    # is flat in the tail but rose in the middle; a step with a ramp is
    # flat in the middle too, so the middle rise must be large.  A rise
    # that only slows is flat in the tail quartiles but still creeps up:
    # catch it with the regression slope over the last half of the post
    # period (a step's tail is flat).
    tail_rise = late - mid
    total_rise = late - early_post
    mid_rise = mid - early_post
    tail_slope_rise = 0.0
    if k >= 8:
        t_post = [t[i] for i in post_clean]
        span = t_post[-1] - t_post[0]
        if span > 0:
            cut = t_post[0] + 0.4 * span
            xs = [t_post[j] for j in range(k) if t_post[j] >= cut]
            ys = [post_logs[j] for j in range(k) if t_post[j] >= cut]
            if len(xs) >= 5:
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                den = sum((x - mx) ** 2 for x in xs)
                if den > 0:
                    tail_slope_rise = (num / den) * (xs[-1] - xs[0])
    if (tail_rise >= max(0.06, 1.5 * sigma_g) or total_rise >= 0.08
            or (mid_rise >= 0.15 and late - mid <= 0.05)
            or tail_slope_rise >= 0.035):
        return "sustained_rise", onset
    return "step_stable", onset


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[0]
        onset = min(max(onset, t[0]), t[-1])
        out = {"label": label, "onset_time": round(onset, 4)}
    else:
        out = {"label": label, "onset_time": None}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    if not names:
        return 0
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
