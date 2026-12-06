"""Undervisited Radar ranker: robust-trend breakout forecaster.

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Python 3.13 stdlib only, offline, deterministic.

Method (see SPEC.md): Theil-Sen robust log-trend per game (spike resistant),
damped 30-day projection, launch regime prior by week kind, logistic
calibration fitted on the 12 public practice snapshots, week-kind from
platform drift (median trend of established games), empty-week gate on
drift, list length maximizing expected DCG-style score per week kind.
"""
import json
import math
import os
import statistics as st
import sys

# Logistic weights fitted on the 12 practice snapshots (leave-one-week-out
# validated; see analysis/). Feature order matches xvec() below.
WEIGHTS = [-4.904201, 1.098267, 0.522298, 0.554072, 1.099532, 0.533205,
           -0.070945, -0.226377, -0.425905, -0.144006, -0.585068, 1.160056,
           0.134217, 0.950276, -0.864302, 0.360033]
PMIN = 0.05
THR_EMPTY = -0.017
DAMP_SCALE = 1.3
ENS = 0.25
G_PRIOR = {"viral": 0.09, "normal": 0.055, "quiet": 0.03, "empty": 0.0}
TC = {"quiet": 3, "normal": 6, "viral": 10, "empty": 0}
DISC = [1.0 / math.log2(i + 2) for i in range(10)]


def theil_sen(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    slopes = [(ys[j] - ys[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    return st.median(slopes)


def trend_of(d):
    i0 = next((i for i, x in enumerate(d) if x > 0), len(d))
    seg = d[i0:] if i0 < len(d) else []
    last1 = d[-1] if d else 0
    if not seg:
        return dict(ts=0.0, fit_last=0.0, mad=0.0, seglen=0, spike_ratio=0.0,
                    spike_recent=0, upfrac=0.0, last1=last1, recent_slope=0.0,
                    post_peak=1.0)
    ys = [math.log(x + 1) for x in seg]
    ts = theil_sen(ys)
    inter = st.median([y - ts * t for t, y in enumerate(ys)])
    fit_last = max(math.exp(inter + ts * (len(ys) - 1)) - 1.0, 0.0)
    mad = st.median([abs(y - (inter + ts * t)) for t, y in enumerate(ys)])
    med = st.median(seg)
    mx = max(seg)
    imax = seg.index(mx)
    spike_recent = 1 if (len(seg) - 1 - imax) <= 1 and mx > 3 * (med + 1) and len(seg) >= 6 else 0
    upfrac = (sum(1 for i in range(1, len(seg)) if seg[i] > seg[i - 1]) / (len(seg) - 1)) if len(seg) > 1 else 0.0
    recent_slope = theil_sen(ys[-5:]) if len(ys) >= 3 else ts
    post_peak = (seg[-1] + 1) / (mx + 1)
    return dict(ts=ts, fit_last=fit_last, mad=mad, seglen=len(seg),
                spike_ratio=mx / (med + 1), spike_recent=spike_recent,
                upfrac=upfrac, last1=last1, recent_slope=recent_slope,
                post_peak=post_peak)


def week_drift(games):
    vals = []
    for g in games:
        if g.get("visits", 0) >= 25000 and sum(g.get("daily_visits", [])) > 300:
            vals.append(trend_of(g["daily_visits"])["ts"])
    return st.median(vals) if vals else 0.0


def kind_of(drift):
    if drift < -0.017:
        return "empty"
    if drift < -0.001:
        return "quiet"
    if drift < 0.015:
        return "normal"
    return "viral"


def game_row(g, drift, kind):
    d = g.get("daily_visits", [])
    t = trend_of(d)
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0.0)
    is_launch = 1 if t["seglen"] <= 5 else 0
    if is_launch:
        g_eff = G_PRIOR[kind] * DAMP_SCALE
        level = max(t["fit_last"], t["last1"] * 0.7)
    else:
        ts = t["ts"]
        g_eff = max(-0.04, min(0.16, ts * (0.25 + 0.9 * max(0.0, ts)) * DAMP_SCALE))
        level = t["fit_last"]
    if abs(g_eff) < 1e-9:
        proj30 = level * 30
    else:
        r = math.exp(g_eff)
        proj30 = level * r * (r ** 30 - 1) / (r - 1)
    proj_final = visits + proj30
    spike_decay = 1 if (t["spike_ratio"] > 4 and t["post_peak"] < 0.55 and t["seglen"] >= 8) else 0
    return dict(id=g["id"], ts=max(-0.3, min(0.4, t["ts"])), fit_last=t["fit_last"],
                mad=t["mad"], spike_recent=t["spike_recent"], upfrac=t["upfrac"],
                fav=fav, sess=sess, last1=t["last1"], is_launch=is_launch,
                proj_margin=math.log(max(proj_final, 1.0) / 100000.0), drift=drift,
                recent_slope=max(-0.3, min(0.4, t["recent_slope"])),
                post_peak=t["post_peak"], spike_decay=spike_decay)


def xvec(r):
    return [r["proj_margin"], r["ts"] * 5, math.log1p(r["fit_last"]) - 5.0,
            r["fav"] * 10, r["sess"] / 10.0, r["mad"], r["spike_recent"],
            r["upfrac"], r["is_launch"],
            (math.log1p(r["last1"]) - 5.0) if r["is_launch"] else 0.0,
            r["drift"] * 20, r["recent_slope"] * 5, r["post_peak"],
            r["spike_decay"], r["ts"] * 5 * max(0.0, 1.0 - r["mad"] * 2)]


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def choose_list(probs, kind):
    cand = [(p, i) for p, i in probs if p >= PMIN][:10]
    tc = TC[kind]
    best_l = 0
    best_v = -1.0
    for length in range(1, len(cand) + 1):
        num = sum(cand[k][0] * DISC[k] for k in range(length))
        den = sum(DISC[k] for k in range(max(length, tc)))
        v = num / den if den else 0.0
        if v > best_v:
            best_v = v
            best_l = length
    return [i for _, i in cand[:best_l]]


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    drift = week_drift(games)
    kind = kind_of(drift)
    if drift < THR_EMPTY:
        return []
    rows = [game_row(g, drift, kind) for g in games if g.get("visits", 0) < 25000]
    if not rows:
        return []
    probs = []
    for r in rows:
        z = WEIGHTS[0] + sum(w * x for w, x in zip(WEIGHTS[1:], xvec(r)))
        p = (1.0 - ENS) * sigmoid(z) + ENS * sigmoid(r["proj_margin"])
        probs.append((p, r["id"]))
    probs.sort(key=lambda t: (-t[0], t[1]))
    return choose_list(probs, kind)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names and len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
        with open(in_path, "rb") as f:
            snapshot = json.loads(f.read().decode("utf-8-sig"))
        ranked = rank_snapshot(snapshot)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        cid = name[:-3]
        with open(os.path.join(in_dir, name), "rb") as f:
            snapshot = json.loads(f.read().decode("utf-8-sig"))
        ranked = rank_snapshot(snapshot)
        with open(os.path.join(out_dir, cid + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
