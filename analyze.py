"""Second analysis: which references are fair tests, and how few Jev questions find the logo.

No Jev calls. Reads data/fingerprints_<model>.jsonl (one 540-question fingerprint per wall symbol
and per reference image) and decides by cosine similarity of z-scored fingerprints.

References:
  CONTROLS  upright, rot180: TypeSafe's mark is close to 180-degree symmetric, and plain pixel
            matching finds both, so they are not fair tests.
  FAIR      rot90, rot37, inverted_rot45 (black on white), mouse_sketch (David's hand drawing):
            pixel matching ranks the logo 667th to 1,434th for these.
  HARD      blurry_rot20 (the mark shrunk to 18 px, rotated 20 degrees).

Fair question choice, leave one out: for each FAIR reference, questions are chosen from the other
three only (questions where all three answer unlike the wall's typical symbol, in the same
direction, skipping questions that duplicate one already chosen), and the held-out reference is
then matched with the first k of them. The logo's identity is used only to score.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "jev-1.16.0"
LOGO_XY = (1186, 614)
CONTROLS = ["upright", "rot180"]
FAIR = ["rot90", "rot37", "inverted_rot45", "mouse_sketch"]
HARD = ["blurry_rot20"]
rng = np.random.default_rng(17)


def load():
    qs = json.load(open(os.path.join(HERE, "questions.json")))["questions"]
    ids = [q["id"] for q in qs]
    rows = [json.loads(l) for l in open(os.path.join(HERE, "data", f"fingerprints_{MODEL}.jsonl"))]
    sym = sorted([r for r in rows if r["id"].startswith("sym:")], key=lambda r: int(r["id"][4:]))
    refs = {r["id"][4:]: np.array([r["values"][i] for i in ids]) for r in rows if r["id"].startswith("ref:")}
    W = np.array([[r["values"][i] for i in ids] for r in sym])
    boxes = [r["box"] for r in sym]
    logo = min(range(len(boxes)), key=lambda i: (boxes[i][0] + boxes[i][2] / 2 - LOGO_XY[0]) ** 2
               + (boxes[i][1] + boxes[i][3] / 2 - LOGO_XY[1]) ** 2)
    return qs, W, refs, boxes, logo


qs, W, refs, boxes, logo = load()
mu, sd = W.mean(0), np.maximum(W.std(0), 0.02)
Z = (W - mu) / sd
ZR = {n: (v - mu) / sd for n, v in refs.items()}
C = np.corrcoef(Z.T)
surprising = np.array([q["surprising"] for q in qs])
extras = np.array([q["id"].startswith("x") for q in qs])
every = np.ones(len(qs), bool)


def match(f, name):
    """Rank of the logo (1 = nearest), its similarity, and the best other symbol's similarity."""
    zw, zr = Z[:, f], ZR[name][f]
    sims = (zw / (np.linalg.norm(zw, axis=1, keepdims=True) + 1e-9)) @ (zr / (np.linalg.norm(zr) + 1e-9))
    other = np.delete(sims, logo)
    rank = int((other >= sims[logo] - 1e-9).sum()) + 1  # ties count against the logo
    other = other.max()
    return rank, float(sims[logo]), float(other), sims


def choose(train, pool, k_max=120, corr_max=0.8):
    zt = np.array([ZR[n] for n in train])
    same_sign = np.all(np.sign(zt) == np.sign(zt[0]), axis=0)
    strength = np.abs(zt).min(0)
    score = np.where(same_sign & pool, strength, -1.0)
    chosen = []
    for j in np.argsort(-score):
        if score[j] <= 0 or len(chosen) >= k_max:
            break
        if all(abs(C[j, c]) < corr_max for c in chosen):
            chosen.append(int(j))
    return chosen


def loo(pool):
    """Leave-one-out over the FAIR references: rank of the logo for each held-out reference, by k."""
    picks = {h: choose([n for n in FAIR if n != h], pool) for h in FAIR}
    kmax = min(len(p) for p in picks.values())
    curve = []
    for k in range(1, kmax + 1):
        curve.append({"k": k, **{h: match(picks[h][:k], h)[0] for h in FAIR}})
    first = next((r["k"] for r in curve if all(r[h] == 1 for h in FAIR)), None)
    stable = None
    for r in curve:
        if all(all(x[h] == 1 for h in FAIR) for x in curve if r["k"] <= x["k"] <= r["k"] + 10):
            stable = r["k"]
            break
    return picks, curve, first, stable


def oracle(pool, names, steps=25, min_margin=0.0):
    """Greedy search that knows which symbol is the logo: the shortest list it finds that ranks the
    logo first for every named reference. A floor on what is possible, not a fair result."""
    idx = np.where(pool)[0]
    def margin(f):
        return min(match(f, n)[1] - match(f, n)[2] for n in names)
    top = idx[np.argsort(-np.abs(np.mean([ZR[n][idx] for n in names], 0)))[:60]]
    best = max(((margin([a, b]), int(a), int(b)) for i, a in enumerate(top) for b in top[i + 1:]))
    chosen = [best[1], best[2]]
    m = best[0]
    while m <= min_margin and len(chosen) < steps:
        cand = [(margin(chosen + [int(j)]), int(j)) for j in idx if j not in chosen]
        m, j = max(cand)
        chosen.append(j)
    return chosen if m > min_margin else None, m


def random_share(pool, k, names, trials=2000):
    idx = np.where(pool)[0]
    if k > len(idx):
        return None
    hits = 0
    for _ in range(trials):
        f = rng.choice(idx, size=k, replace=False)
        hits += all(match(f, n)[0] == 1 for n in names)
    return hits / trials


def describe(f):
    return [{"id": qs[j]["id"], "text": qs[j]["text"], "group": qs[j].get("group"),
             **{n: round(float(refs[n][j]), 2) for n in FAIR},
             "wall_logo": round(float(W[logo, j]), 2), "wall_median": round(float(np.median(W[:, j])), 2)}
            for j in f]


out = {"model": MODEL, "symbols": len(W), "logo_index": logo, "logo_box": boxes[logo]}

# Baseline: plain pixel matching (32 x 32 ink maps, mean-centred cosine), to show the test is not trivial.
import cv2  # noqa: E402
sys.path.insert(0, HERE)
from fp import square_crop  # noqa: E402
wall = cv2.imread(os.path.join(HERE, "puzzle.jpg"))
def ink(img, white_bg=False):
    g = cv2.cvtColor(cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(float)
    g = 255 - g if white_bg else g
    return (g - g.mean()).ravel()
P = np.array([ink(square_crop(wall, tuple(b))) for b in boxes])
Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
out["pixels"] = {}
for n in CONTROLS + FAIR + HARD:
    v = ink(cv2.imread(os.path.join(HERE, "refs", f"ref_{n}.png")), n in ("inverted_rot45", "mouse_sketch"))
    s_ = Pn @ (v / np.linalg.norm(v))
    out["pixels"][n] = int((np.delete(s_, logo) >= s_[logo]).sum()) + 1
for label, pool in (("all_540", every), ("surprising_204", surprising), ("extras_40", extras)):
    f = list(np.where(pool)[0])
    out[f"everything_{label}"] = {n: match(f, n)[:3] for n in CONTROLS + FAIR + HARD}

for label, pool in (("all", every), ("surprising", surprising), ("extras", extras)):
    picks, curve, first, stable = loo(pool)
    out[f"fair_{label}"] = {"first_k_all_four": first, "stable_k_all_four": stable, "curve": curve,
                            "questions_for_held_out": {h: [qs[j]["id"] for j in picks[h][:max(first or 10, 10)]] for h in FAIR}}
    out[f"random_{label}"] = {str(k): random_share(pool, k, FAIR) for k in (5, 10, 20, 40, 80) if k <= pool.sum()}
    f, m = oracle(pool, FAIR)
    out[f"floor_{label}"] = {"k": len(f) if f else None, "margin": round(m, 4), "questions": describe(f) if f else None,
                             "ranks": {n: match(f, n)[0] for n in CONTROLS + FAIR + HARD} if f else None}
    f2, m2 = oracle(pool, FAIR, min_margin=0.02)
    out[f"floor_margin02_{label}"] = {"k": len(f2) if f2 else None, "margin": round(m2, 4),
                                      "questions": describe(f2) if f2 else None}

def floor_loo(pool, min_margin=0.02):
    res = {}
    for h in FAIR:
        f, m = oracle(pool, [n for n in FAIR if n != h], min_margin=min_margin)
        res[h] = {"k": len(f) if f else None, "held_out_rank": match(f, h)[0] if f else None}
    return res
for label, pool in (("all", every), ("surprising", surprising), ("extras", extras)):
    out[f"floor_loo_{label}"] = floor_loo(pool)

json.dump(out, open(os.path.join(HERE, "data", f"results_{MODEL}.json"), "w"), indent=1)
print("pixels", out["pixels"])
for key in ("everything_all_540", "everything_surprising_204", "everything_extras_40"):
    print(key, {n: v[0] for n, v in out[key].items()})
for label in ("all", "surprising", "extras"):
    o = out[f"fair_{label}"]
    print(f"\nfair {label}: first k where all four held-out find it = {o['first_k_all_four']}, stays found from k = {o['stable_k_all_four']}")
    for r in o["curve"]:
        if r["k"] <= 12 or r["k"] % 10 == 0 or all(r[h] == 1 for h in FAIR):
            print("  ", r)
    print(" random sets, share where all four find it:", out[f"random_{label}"])
    fl = out[f"floor_{label}"]
    print(" floor (knows the answer):", fl["k"], "questions, margin", fl["margin"], fl["ranks"])
    for d in fl["questions"] or []:
        print("    ", d["text"], "| refs", [d[n] for n in FAIR], "| logo", d["wall_logo"], "| wall median", d["wall_median"])
    fl2 = out[f"floor_margin02_{label}"]
    print(" floor with margin >= 0.02:", fl2["k"], fl2["margin"])
    print(" floor found on three references, tested on the fourth:", out[f"floor_loo_{label}"])
