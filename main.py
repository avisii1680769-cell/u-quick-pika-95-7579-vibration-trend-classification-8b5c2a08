#!/usr/bin/env python3
"""Vibration trend classification (make.fun bounty entry).

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
    {"timestamps": [...], "values": [...]}
and writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output)
with the same stem:
    {"label": <one of 5>, "onset_time": <number|null>}

Labels: sustained_rise / step_stable / spike_recovery / no_change /
insufficient_data.  See RULES.txt in the kit for the full specification.

Method (all analysis in log space, y = ln value):
  1. Remove inactive floor readings (a large log-gap separating a low cluster
     that is interleaved in time, or a time-prefix/suffix with a tiny ratio).
  2. Remove isolated sensor glitches (a reading > 3x the median of its
     neighbours, with both adjacent neighbours < 1.6x that median).  Glitches
     are excluded from level fits but KEPT in active counts and time spans,
     as the rules require.
  3. Rules A (fewer than 15 active readings) and B (active span < 14 days)
     -> insufficient_data, before any shape analysis.
  4. Median filter (window 5) over reading index, then binary segmentation
     on the filtered log values (SSE via prefix sums; a split needs a level
     difference >= 0.15 log and a t-statistic >= 4).  Adjacent segments whose
     levels differ by < 0.10 log are merged.
  5. Upward transitions between adjacent segments are examined largest first.
     A transition is a spike if a later segment returns within 0.30 log of
     the pre level after an elevation of >= 2 days and >= 4 readings with a
     drop >= 0.30 log.  Otherwise the rise/step split uses the ratio of the
     largest transition to the total change (end level minus start level):
     ratio < 0.6 -> sustained_rise, else step_stable.  A step is rejected
     when the post level already appeared well before the transition or the
     pre level recurs well after it (recurring operating levels mimic steps).
  6. Onsets: for a step/spike, the first 3 consecutive raw readings above
     the mid-level between the pre and post segment levels, searched near the
     transition boundary; the onset is the midpoint with the previous
     reading.  For a sustained rise, the onset is normally the first
     persistent crossing of (90th percentile of the pre-rise level) +
     0.05 log, anchored on the earlier of two steepness markers (a
     segment jump >= 0.30 log followed by another climb, or the first
     crossing of baseline + 0.35 log).  When those two markers disagree
     by >= 10 days (or one is missing), the rise is gradual or masked
     and the segment method dates it late, so a climb-continuation test
     is used instead: the earliest time T whose mean level a week later
     is >= 0.10 log above the mean just before T and still gains
     >= 0.08 log in the third week, confirmed against a dip-robust
     pre level and guarded against operating-level plateaus (the
     elevation must stay up continuously and a switch cannot pull the
     onset early).  The climb onset must also sit no more than 30 days
     after the baseline + 0.35 crossing.  Both methods give the
     midpoint of the two adjacent active readings bracketing the
     change, which is exactly how the reference onsets are defined.
  7. Confirmation: a detected change needs >= 6 readings strictly before the
     onset spanning >= 10 days and >= 7 readings at/after the onset spanning
     >= 14 days.  If unconfirmed, rule C is checked (a clear upward departure
     only at the very end with 2-5 elevated readings and under 7 days from
     the departure midpoint to the last reading -> insufficient_data);
     otherwise the case is no_change.

Python 3.12/3.13, standard library only, deterministic.
"""

import bisect
import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def med(a):
    return statistics.median(a)


def detect_floor(t, v):
    """Return a boolean list marking inactive (floor) readings."""
    n = len(v)
    lv = sorted(math.log(max(x, 1e-12)) for x in v)
    med_all = med(v)
    best = None
    for i in range(n - 1):
        g = lv[i + 1] - lv[i]
        if g < 0.35:
            continue
        if math.exp(lv[i + 1]) >= med_all:
            continue
        if best is None or g > best[0]:
            best = (g, lv[i], lv[i + 1])
    if best is None:
        return [False] * n
    g, lo_e, hi_e = best
    thr = math.exp((lo_e + hi_e) / 2.0)
    is_low = [x < thr for x in v]
    low_idx = [i for i, b in enumerate(is_low) if b]
    high_idx = [i for i, b in enumerate(is_low) if not b]
    if not low_idx or not high_idx:
        return [False] * n
    low_med = med([v[i] for i in low_idx])
    high_med = med([v[i] for i in high_idx])
    ratio = low_med / high_med if high_med else 1.0
    stretches = 0
    in_low = False
    for b in is_low:
        if b and not in_low:
            stretches += 1
            in_low = True
        elif not b:
            in_low = False
    interleaved = (stretches >= 2 and low_idx[0] < high_idx[-1]
                   and high_idx[0] < low_idx[-1])
    prefix = max(low_idx) < min(high_idx)
    high_span = t[high_idx[-1]] - t[high_idx[0]] if len(high_idx) >= 2 else 0.0
    if interleaved and ratio < 0.35:
        return is_low
    if prefix and (ratio < 0.12 or high_span < 14.0):
        return is_low
    if not prefix and not interleaved and ratio < 0.12:
        return is_low
    return [False] * n


def detect_glitch(v, active):
    """Indices of isolated sensor glitches among the active readings."""
    idx = [i for i in range(len(v)) if active[i]]
    vals = [v[i] for i in idx]
    gl = set()
    for k, i in enumerate(idx):
        lo = max(0, k - 4)
        hi = min(len(idx), k + 5)
        neigh = [vals[j] for j in range(lo, hi) if j != k]
        if len(neigh) < 3:
            continue
        m = med(neigh)
        if v[i] > 3.0 * m:
            if (k == 0 or vals[k - 1] < 1.6 * m) and (
                    k == len(idx) - 1 or vals[k + 1] < 1.6 * m):
                gl.add(i)
    return gl


def medfilt(y, w=5):
    h = w // 2
    return [med(y[max(0, i - h):min(len(y), i + h + 1)])
            for i in range(len(y))]


def quantile(a, q):
    s = sorted(a)
    if not s:
        return 0.0
    i = min(len(s) - 1, max(0, int(q * len(s))))
    return s[i]


def best_split(yf, lo, hi, min_seg=5):
    n = hi - lo
    if n < 2 * min_seg:
        return None
    S = [0.0]
    S2 = [0.0]
    for x in yf[lo:hi]:
        S.append(S[-1] + x)
        S2.append(S2[-1] + x * x)

    def sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = S[b] - S[a]
        s2 = S2[b] - S2[a]
        return s2 - s * s / m

    total = sse(0, n)
    best = None
    for k in range(min_seg, n - min_seg + 1):
        red = total - sse(0, k) - sse(k, n)
        if best is None or red > best[1]:
            m1 = (S[k] - S[0]) / k
            m2 = (S[n] - S[k]) / (n - k)
            best = (k, red, m2 - m1)
    return best


def segment(yf, min_seg=5, dmin=0.15, tmin=4.0):
    """Binary segmentation on the filtered log values.

    Returns a list of (lo, hi, level) with lo/hi reading indices and level the
    median of yf over the segment.
    """
    diffs = [abs(yf[i + 1] - yf[i]) for i in range(len(yf) - 1)]
    sigma = max((med(diffs) / 0.954) if diffs else 0.1, 0.03)
    out = []
    stack = [(0, len(yf))]
    while stack:
        lo, hi = stack.pop()
        r = best_split(yf, lo, hi, min_seg)
        if r is None:
            out.append((lo, hi))
            continue
        k, red, dl = r
        n1, n2 = k, (hi - lo) - k
        tstat = (abs(dl) / (sigma * math.sqrt(1.0 / n1 + 1.0 / n2))
                 if sigma > 0 else 0)
        if abs(dl) >= dmin and tstat >= tmin:
            stack.append((lo, lo + k))
            stack.append((lo + k, hi))
        else:
            out.append((lo, hi))
    out.sort()
    res = []
    for lo, hi in out:
        lvl = med(yf[lo:hi])
        if res and abs(lvl - res[-1][2]) < 0.10:
            plo, phi, _ = res[-1]
            res[-1] = (plo, hi, med(yf[plo:hi]))
        else:
            res.append((lo, hi, lvl))
    return res


def mid_crossing_onset(tc, y, pre_level, post_level, near_idx):
    """Onset near a segment boundary: first 3 consecutive raw readings above
    the mid-level, searched around near_idx; onset = midpoint with the
    previous reading."""
    mid = (pre_level + post_level) / 2.0
    thr = math.exp(mid)
    n = len(tc)
    lo = max(0, near_idx - 3)
    hi = min(n - 3, near_idx + 8)
    for j in range(lo, hi + 1):
        if y[j] > thr and y[j + 1] > thr and y[j + 2] > thr:
            return (tc[j - 1] + tc[j]) / 2.0 if j > 0 else tc[j]
    for j in range(lo, n):
        if y[j] > thr:
            return (tc[j - 1] + tc[j]) / 2.0 if j > 0 else tc[j]
    return tc[near_idx] if 0 <= near_idx < n else None


def climb_onset(tc, yf):
    """Earliest start of a sustained climb in the filtered log series.

    Scans each reading time T and compares the mean level just before T
    ([T-5d, T)) with the mean a week later ([T+7d, T+14d)) and the mean
    three weeks later ([T+21d, T+28d)).  A genuine rise gains >= 0.10 log
    in the first week after departure and keeps gaining >= 0.08 log in
    the third week, so a gradual first stage is caught as soon as its
    first week of climbing clears 0.10 log instead of waiting for a
    0.30 log segment jump.  A candidate that passes is confirmed against
    a dip-robust pre level (the 75th percentile of the fortnight before
    T, which a transient dip just before T cannot drag down), so a dip
    followed by a recovery cannot masquerade as a departure.  A
    recurring operating-level switch jumps once and then plateaus (or
    drops back), so it fails one of the continuation tests and cannot
    pull the onset early; the short 5-day pre-window keeps a just-ended
    high operating level from inflating the baseline.  Window means come
    from prefix sums (O(n) total); the 7/14-day windows are multiples
    of the weekly cycle, so the cycle averages out.  Returns the
    midpoint of the two readings bracketing T, or None.
    """
    n = len(tc)
    pref = [0.0]
    for x in yf:
        pref.append(pref[-1] + x)

    def wmean(t_lo, t_hi):
        a = bisect.bisect_left(tc, t_lo)
        b = bisect.bisect_left(tc, t_hi)
        if b - a < 3:
            return None
        return (pref[b] - pref[a]) / (b - a)

    def wquantile(t_lo, t_hi, q):
        """q-th quantile of yf over [t_lo, t_hi), or None if too few."""
        a = bisect.bisect_left(tc, t_lo)
        b = bisect.bisect_left(tc, t_hi)
        if b - a < 4:
            return None
        s = sorted(yf[a:b])
        return s[min(len(s) - 1, max(0, int(q * len(s))))]

    for i in range(n):
        t = tc[i]
        pre = wmean(t - 5.0, t)
        w1 = wmean(t + 7.0, t + 14.0)
        w2 = wmean(t + 21.0, t + 28.0)
        if pre is None or w1 is None or w2 is None:
            continue
        if w1 - pre >= 0.10 and w2 - w1 >= 0.08:
            # Confirm against a dip-robust pre level: a transient dip
            # (or a low stretch) just before T drags the 5-day mean
            # down and would masquerade as a departure, so re-check the
            # first gain against the 75th percentile of the fortnight
            # before T, which a short dip cannot move.
            pre_pct = wquantile(t - 14.0, t, 0.75)
            if pre_pct is not None:
                pre = pre_pct
                if w1 - pre < 0.12:
                    continue
            # Guards against a recurring operating level.  First, the
            # elevation must be continuous: the lowest 7-day mean over
            # the whole first four weeks after T must still sit >= 0.05
            # log above the pre level, so a switch that jumps up and
            # later drops back (its low stretch falling between the two
            # windows) is rejected even when both windows look high.
            # Second, a genuine rise never comes back down, so the
            # lowest 7-day mean over the fourth and fifth weeks after T
            # must still sit >= 0.15 log above the pre level.
            lo = None
            k = 7.0
            while k <= 21.0:
                m = wmean(t + k, t + k + 7.0)
                if m is not None:
                    lo = m if lo is None else min(lo, m)
                k += 1.0
            if lo is not None and lo - pre < 0.05:
                continue
            lo2 = None
            k = 21.0
            while k <= 28.0:
                m = wmean(t + k, t + k + 7.0)
                if m is not None:
                    lo2 = m if lo2 is None else min(lo2, m)
                k += 1.0
            if lo2 is not None and lo2 - pre < 0.15:
                continue
            # Only use a candidate the confirmation rule can accept:
            # >= 6 readings strictly before it spanning >= 10 days.
            if i >= 6 and tc[i - 1] - tc[0] >= 10.0:
                return (tc[i - 1] + t) / 2.0 if i > 0 else t
    return None


def rise_onset(tc, yf, rough, segs):
    """Onset of a sustained rise.

    Two anchors are computed first: (a) the start of the first segment
    jump >= 0.30 log that is followed by another upward jump within 20
    days, and (b) the first time the filtered log series exceeds the
    baseline level by 0.35.  When the two anchors agree (within 10
    days), the rise has a clear steep segment and the crossing method
    below is reliable, so the climb-continuation test is not used: an
    operating level that jumps before the true rise would otherwise
    pull the onset early.  When they disagree (or one is missing), the
    rise is gradual or masked and the segment method is unreliable, so
    the climb-continuation onset (climb_onset) is used instead, provided
    it is consistent with the level crossing -- it must not sit more
    than 30 days after the level already rose 0.35, since the departure
    precedes that crossing.  Otherwise the first persistent crossing of
    (90th percentile of the pre-rise level) + 0.05 log is used, where
    the pre-rise level is the 90th percentile of yf over
    [tsteep-25, tsteep-8] and tsteep is the earlier of the two anchors.
    Falls back to rough if neither anchor is found."""
    n = len(tc)
    t0, t1 = tc[0], tc[-1]
    L0 = med([yf[i] for i in range(n) if tc[i] <= t0 + 0.25 * (t1 - t0)])
    a = None
    if segs:
        for k in range(len(segs) - 1):
            dl = segs[k + 1][2] - segs[k][2]
            if dl >= 0.30:
                nxt_ok = False
                if k + 2 < len(segs):
                    dl2 = segs[k + 2][2] - segs[k + 1][2]
                    gap = tc[segs[k + 2][0]] - tc[segs[k + 1][0]]
                    nxt_ok = (dl2 >= 0.15 and gap <= 20.0)
                if nxt_ok or k + 2 >= len(segs):
                    a = tc[segs[k + 1][0]]
                    break
    b = None
    for i in range(n):
        if yf[i] > L0 + 0.35:
            b = tc[i]
            break
    cl = climb_onset(tc, yf)
    if cl is not None:
        disagree = a is None or b is None or abs(a - b) >= 10.0
        consistent = b is None or cl - b <= 30.0
        if disagree and consistent:
            return cl
    cands = [x for x in (a, b) if x is not None]
    if not cands:
        return rough
    tsteep = min(cands)
    pre_idx = [i for i in range(n) if tsteep - 25 <= tc[i] <= tsteep - 8]
    if len(pre_idx) < 4:
        pre_idx = [i for i in range(n) if tc[i] <= t0 + 0.25 * (t1 - t0)]
    pre_hi = quantile([yf[i] for i in pre_idx], 0.90)
    thr = pre_hi + 0.05
    for i in range(1, n - 5):
        if yf[i] > thr and yf[i - 1] <= thr:
            if med(yf[i:i + 5]) > thr:
                return (tc[i - 1] + tc[i]) / 2.0
    return rough


def level_seen(tc, yf, level, t_lo, t_hi, tol=0.12, min_run=6, w=5):
    """True if the rolling median of yf stays within tol of level for min_run
    consecutive readings with times in [t_lo, t_hi]."""
    n = len(tc)
    run = 0
    for i in range(n):
        if t_lo <= tc[i] <= t_hi:
            lo = max(0, i - w // 2)
            hi = min(n, i + w // 2 + 1)
            if abs(med(yf[lo:hi]) - level) <= tol:
                run += 1
                if run >= min_run:
                    return True
            else:
                run = 0
    return False


def rule_c_check(t, v, active, gl):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings and under 7 days from the departure midpoint to
    the last active reading.  Uses full active timestamps (glitches kept)."""
    ai = [i for i in range(len(v)) if active[i]]
    if len(ai) < 15:
        return False
    clean = [i for i in ai if i not in gl]
    if len(clean) < 10:
        return False
    base = med([math.log(max(v[i], 1e-12))
                for i in clean[:int(0.75 * len(clean))]])
    tail = []
    for i in reversed(clean):
        if math.log(max(v[i], 1e-12)) > base + 0.15:
            tail.append(i)
        else:
            break
    tail = list(reversed(tail))
    if not (2 <= len(tail) <= 5):
        return False
    first_tail = tail[0]
    prev = [i for i in ai if i < first_tail]
    if not prev:
        return False
    mid = (t[prev[-1]] + t[first_tail]) / 2.0
    return (t[ai[-1]] - mid) < 7.0


def classify_data(t, v):
    """Return (label, onset_time) for one case."""
    floor = detect_floor(t, v)
    active = [not f for f in floor]
    ai = [i for i in range(len(v)) if active[i]]
    n_act = len(ai)
    span = (t[ai[-1]] - t[ai[0]]) if n_act >= 2 else 0.0
    # Rules A and B take precedence over any shape.
    if n_act < 15 or span < 14.0:
        return ("insufficient_data", None)
    gl = detect_glitch(v, active)
    clean = [i for i in ai if i not in gl]
    if len(clean) < 10:
        return ("insufficient_data", None)
    tc = [t[i] for i in clean]
    y = [v[i] for i in clean]
    yl = [math.log(max(x, 1e-12)) for x in y]
    yf = medfilt(yl)
    n = len(tc)
    segs = segment(yf)
    t0, t1 = tc[0], tc[-1]
    L_end = med([yf[i] for i in range(n) if tc[i] >= t1 - 0.25 * (t1 - t0)])
    L_start = med([yf[i] for i in range(n) if tc[i] <= t0 + 0.25 * (t1 - t0)])
    total_change = L_end - L_start
    # Upward transitions between adjacent segments, largest first.  Skip a
    # transient: a short post segment that returns to the pre level.
    trans = []
    for s in range(len(segs) - 1):
        dl = segs[s + 1][2] - segs[s][2]
        if dl < 0.12:
            continue
        post_lo, post_hi, _ = segs[s + 1]
        post_span = tc[post_hi - 1] - tc[post_lo]
        if (post_span < 2.0 or (post_hi - post_lo) < 4) and s + 2 < len(segs) \
                and abs(segs[s + 2][2] - segs[s][2]) <= 0.15:
            continue
        trans.append((dl, s))
    trans.sort(reverse=True)
    label = None
    onset = None
    max_dl = trans[0][0] if trans else 0.0
    ratio = max_dl / max(total_change, 0.05) if trans else 0.0
    for dl, s in trans:
        pre_level = segs[s][2]
        post_level = segs[s + 1][2]
        bnd_idx = segs[s + 1][0]
        bnd_t = tc[bnd_idx]
        rec = None
        for j in range(s + 2, len(segs)):
            if abs(segs[j][2] - pre_level) <= 0.30:
                rec = j
                break
        if rec is not None:
            elev_span = tc[segs[rec][0] - 1] - bnd_t
            elev_n = segs[rec][0] - bnd_idx
            rec_level = segs[rec][2]
        else:
            elev_span = tc[-1] - bnd_t
            elev_n = n - bnd_idx
            rec_level = None
        # Spike test: elevation then a genuine return toward the pre level.
        if rec is not None and elev_span >= 2.0 and elev_n >= 4:
            if abs(rec_level - pre_level) <= 0.30 \
                    and (post_level - rec_level) >= 0.30:
                onset = mid_crossing_onset(tc, y, pre_level, post_level,
                                           bnd_idx)
                label = "spike_recovery"
                break
        # Brief elevation that returns is a transient, not a change.
        if rec is not None and (elev_span < 2.0 or elev_n < 4):
            continue
        # Rise test via ratio: a single jump dominates a step; a rise is
        # spread across several jumps.
        if ratio < 0.6:
            onset = rise_onset(tc, yf, bnd_t, segs)
            label = "sustained_rise"
            break
        # Step test, rejecting recurring operating levels: the post level
        # must not have appeared well before the transition, and the pre
        # level must not recur well after it.
        post_before = level_seen(tc, yf, post_level, tc[0], bnd_t - 10.0)
        pre_recurs = level_seen(tc, yf, pre_level, bnd_t + 10.0, tc[-1])
        if pre_recurs or post_before:
            continue
        if L_end >= pre_level + 0.12:
            onset = mid_crossing_onset(tc, y, pre_level, post_level,
                                       bnd_idx)
            label = "step_stable"
            break
    if label is None:
        if L_end - L_start >= 0.20:
            rough = None
            for i in range(n):
                if yf[i] > L_start + 0.25:
                    rough = tc[i]
                    break
            onset = rise_onset(tc, yf,
                               rough if rough is not None else tc[n // 2],
                               segs)
            label = "sustained_rise"
        else:
            label = "no_change"
    # Confirmation: >= 6 readings strictly before the onset spanning >= 10
    # days, and >= 7 readings at/after the onset spanning >= 14 days.
    if label in ("sustained_rise", "step_stable", "spike_recovery") \
            and onset is not None:
        pre_ts = [x for x in tc if x < onset]
        post_ts = [x for x in tc if x >= onset]
        pre_n = len(pre_ts)
        pre_span = (max(pre_ts) - min(tc)) if pre_ts else 0.0
        post_n = len(post_ts)
        post_span = (max(tc) - min(post_ts)) if post_ts else 0.0
        if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
            if rule_c_check(t, v, active, gl):
                return ("insufficient_data", None)
            return ("no_change", None)
    if label == "no_change":
        if rule_c_check(t, v, active, gl):
            return ("insufficient_data", None)
    # Clamp the onset into the input time range.
    if onset is not None:
        onset = min(max(onset, t[0]), t[-1])
        if not math.isfinite(onset):
            onset = None
    return (label, onset)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                case = json.load(f)
            t = [float(x) for x in case["timestamps"]]
            v = [float(x) for x in case["values"]]
            if len(t) != len(v) or len(t) == 0:
                raise ValueError("bad case")
            label, onset = classify_data(t, v)
        except Exception:
            label, onset = "insufficient_data", None
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset},
                               separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
