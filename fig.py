"""The figure for the post: nearest doodles to an altered TypeSafe logo, three ways. No Jev calls."""

import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fp import square_crop  # noqa: E402

MODEL = "jev-1.16.0"
FONT = os.path.expanduser("~/.local/share/fonts/eventum/Geist-{}.ttf")
INK, PANEL, CORAL, WHITE, MUTED = (17, 8, 40), (40, 32, 61), (243, 94, 92), (255, 255, 255), (178, 170, 196)
LOGO_XY = (1186, 614)

qs = json.load(open(os.path.join(HERE, "questions.json")))["questions"]
ids = [q["id"] for q in qs]
rows = [json.loads(l) for l in open(os.path.join(HERE, "data", f"fingerprints_{MODEL}.jsonl"))]
sym = sorted([r for r in rows if r["id"].startswith("sym:")], key=lambda r: int(r["id"][4:]))
refs = {r["id"][4:]: np.array([r["values"][i] for i in ids]) for r in rows if r["id"].startswith("ref:")}
W = np.array([[r["values"][i] for i in ids] for r in sym])
boxes = [tuple(r["box"]) for r in sym]
logo = min(range(len(boxes)), key=lambda i: (boxes[i][0] + boxes[i][2] / 2 - LOGO_XY[0]) ** 2
           + (boxes[i][1] + boxes[i][3] / 2 - LOGO_XY[1]) ** 2)
mu, sd = W.mean(0), np.maximum(W.std(0), 0.02)
Z = (W - mu) / sd
wall = cv2.imread(os.path.join(HERE, "puzzle.jpg"))


def cos_order(M, v):
    s = (M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)) @ (v / (np.linalg.norm(v) + 1e-9))
    order = np.argsort(-s)
    return order, int(np.where(order == logo)[0][0]) + 1


def jev(ref, pool):
    f = np.where(pool)[0]
    return cos_order(Z[:, f], ((refs[ref] - mu) / sd)[f])


def ink(img, white_bg=False):
    g = cv2.cvtColor(cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(float)
    g = 255 - g if white_bg else g
    return (g - g.mean()).ravel()


def pixels(ref):
    P = np.array([ink(square_crop(wall, b)) for b in boxes])
    img = cv2.imread(os.path.join(HERE, "refs", f"ref_{ref}.png"))
    return cos_order(P, ink(img, ref in ("inverted_rot45", "mouse_sketch")))


every = np.ones(len(qs), bool)
extras = np.array([q["id"].startswith("x") for q in qs])
ROWS = [
    ("540 Jev questions", "shapes, parts, objects and more", "rot37", jev("rot37", every)),
    ("40 questions, no shapes", "“Would it smell nice?” “Is it smiling?”", "mouse_sketch", jev("mouse_sketch", extras)),
    ("Plain pixel matching", "for comparison", "rot37", pixels("rot37")),
]

S, GAP = 140, 20
img = Image.new("RGB", (1600, 900), INK)
d = ImageDraw.Draw(img)
f_title, f_label, f_sub, f_small = (ImageFont.truetype(FONT.format(w), s) for w, s in ((600, 46), (600, 27), (400, 22), (500, 22)))
d.text((60, 44), "Jev describes. Cosine decides.", font=f_title, fill=WHITE)
d.text((60, 104), "Find the logo among 1,451 doodles. Jev answers yes/no questions about each one alone; the closest description wins.",
       font=f_sub, fill=MUTED)

y = 170
for label, sub, ref, (order, rank) in ROWS:
    d.rounded_rectangle((40, y - 14, 1560, y + S + 40), radius=18, fill=PANEL)
    d.text((64, y + 30), label, font=f_label, fill=WHITE)
    d.text((64, y + 72), sub, font=f_sub, fill=MUTED)
    x = 520
    r = Image.open(os.path.join(HERE, "refs", f"ref_{ref}.png")).convert("RGB").resize((S, S))
    img.paste(r, (x, y))
    d.text((x, y + S + 6), "reference", font=f_small, fill=MUTED)
    d.text((x + S + 14, y + S // 2 - 22), "→", font=f_title, fill=MUTED)
    x += S + 70
    for i, j in enumerate(order[:5]):
        c = cv2.cvtColor(square_crop(wall, boxes[j]), cv2.COLOR_BGR2RGB)
        img.paste(Image.fromarray(c).resize((S, S)), (x, y))
        if j == logo:
            d.rectangle((x - 4, y - 4, x + S + 3, y + S + 3), outline=CORAL, width=5)
        d.text((x, y + S + 6), f"#{i + 1}" + ("  the logo" if j == logo else ""), font=f_small, fill=CORAL if j == logo else MUTED)
        x += S + GAP
    if rank > 5:
        d.text((64, y + 112), f"The logo ranked {rank:,}th.", font=f_small, fill=CORAL)
    y += S + 90

d.text((60, 846), "jev-1.16.0 · one Jev request per image · 1,458 requests, $0.29 in all · code: github.com/EventumAI/jev-fingerprint",
       font=f_sub, fill=MUTED)
out = os.path.join(HERE, "figure.png")
img.save(out)
print(out, [(r[0], r[3][1]) for r in ROWS])
