"""Fingerprint every symbol on the contest wall, and the reference logos, with Jev.

Jev only ever answers yes/no questions about ONE image at a time ("Is the drawing
made only of straight lines?", "Does the drawing look like a chair?"). It never sees
two images together and never picks anything. The matching is plain code (analyze.py).

    python fp.py refs                 # build the altered reference logos in refs/
    python fp.py probe                # 3 images, to check cost and speed
    python fp.py run [--model M]      # fingerprint all 1,451 symbols + references (cached)
"""

import argparse
import base64
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
API_URL = "https://api.typesafe.ai/v1/systemone"
PRICE = {"jev-1.16.0": 0.021, "jev-1.14.0": 0.042}  # USD per million input tokens (1.16: December half price)
BUDGET_USD = 3.0
SIZE = 280
WALL = os.path.join(HERE, "puzzle.jpg")


def load_key(env_file=None):
    """The TypeSafe API key: from the TYPESAFE_API_KEY environment variable, or from a .env-style file."""
    if os.environ.get("TYPESAFE_API_KEY"):
        return os.environ["TYPESAFE_API_KEY"].strip()
    if not env_file:
        sys.exit("Set TYPESAFE_API_KEY (or pass --env-file)")
    with open(env_file) as handle:
        for line in handle:
            name, sep, value = line.strip().partition("=")
            if sep and name.replace("export ", "").strip() == "TYPESAFE_API_KEY":
                return value.strip().strip("'\"")
    sys.exit("TYPESAFE_API_KEY not found")


def find_symbols(image):
    """Box every bright symbol on the dark wall (same rule as jev-doodle-search)."""
    mask = (image.max(axis=2) > 70).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h, _ in stats[1:] if 9 <= w < 70 and 9 <= h < 70]


def square_crop(image, box, pad_frac=0.1, fill=0):
    height, width = image.shape[:2]
    x, y, w, h = box
    half = max(w, h) / 2 * (1 + pad_frac) + 1
    cx, cy = x + w / 2, y + h / 2
    x0, y0, x1, y1 = [int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half)]
    crop = np.full((y1 - y0, x1 - x0, 3), fill, "uint8")
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    crop[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = image[Y0:Y1, X0:X1]
    return cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)


def wall_cells():
    wall = cv2.imread(WALL)
    boxes = find_symbols(wall)
    return boxes, [square_crop(wall, b) for b in boxes]


def rotate(img, degrees, fill):
    h, w = img.shape[:2]
    side = int(math.ceil(math.hypot(h, w)))
    canvas = np.full((side, side, 3), fill, "uint8")
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = img
    m = cv2.getRotationMatrix2D((side / 2, side / 2), -degrees, 1.0)
    return cv2.warpAffine(canvas, m, (side, side), flags=cv2.INTER_CUBIC, borderValue=(fill,) * 3)


def tight(img, fill, thresh=110, dark_bg=True):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > thresh) if dark_bg else np.where(gray < 255 - thresh)
    box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    return square_crop(img, box, fill=fill)


def build_refs():
    """Altered references, all made from the black-and-white TypeSafe AI logo (refs/typesafe_ai_bw_source.png)."""
    src = cv2.imread(os.path.join(HERE, "refs", "typesafe_ai_bw_source.png"))
    bg = int(np.median(src[:3, :3]))
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    n, lab, st, _ = cv2.connectedComponentsWithStats((gray > 110).astype("uint8"), 8)
    mark = min(range(1, n), key=lambda i: st[i][0])  # leftmost component = the logo mark, not the text
    x, y, w, h = st[mark][:4]
    m = max(w, h)
    mark_img = src[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6].copy()
    mark_img[cv2.cvtColor(mark_img, cv2.COLOR_BGR2GRAY) < 110] = bg  # keep only the mark's lines
    refs = {}
    refs["upright"] = tight(mark_img, bg)
    refs["rot90"] = tight(rotate(mark_img, 90, bg), bg)
    refs["rot37"] = tight(rotate(mark_img, 37, bg), bg)
    refs["rot180"] = tight(rotate(mark_img, 180, bg), bg)
    inv = 255 - mark_img
    inv[inv > 200] = 255  # pure white background, black lines
    refs["inverted_rot45"] = tight(rotate(inv, 45, 255), 255, dark_bg=False)
    small = cv2.resize(mark_img, (max(8, w * 18 // m), max(8, h * 18 // m)), interpolation=cv2.INTER_AREA)
    refs["blurry_rot20"] = tight(rotate(cv2.resize(small, (mark_img.shape[1], mark_img.shape[0]), interpolation=cv2.INTER_LINEAR), 20, bg), bg, thresh=70)
    sketch_path = os.path.join(HERE, "refs", "david_mouse_sketch.png")
    if os.path.exists(sketch_path):
        refs["mouse_sketch"] = cv2.imread(sketch_path)
    for name, img in refs.items():
        cv2.imwrite(os.path.join(HERE, "refs", f"ref_{name}.png"), img)
    return refs


def load_refs():
    out = {}
    for f in sorted(os.listdir(os.path.join(HERE, "refs"))):
        if f.startswith("ref_") and f.endswith(".png"):
            out[f[4:-4]] = cv2.imread(os.path.join(HERE, "refs", f))
    return out


def questions():
    with open(os.path.join(HERE, "questions.json")) as handle:
        return json.load(handle)["questions"]


class Jev:
    def __init__(self, key, model):
        self.key, self.model = key, model
        self.tokens, self.calls, self.lock = 0, 0, threading.Lock()
        self.stopped = None

    @property
    def cost(self):
        return self.tokens * PRICE[self.model] / 1e6

    def fingerprint(self, img, qs):
        if self.stopped:
            raise RuntimeError(self.stopped)
        if self.cost > BUDGET_USD:
            self.stopped = f"budget ${BUDGET_USD} reached"
            raise RuntimeError(self.stopped)
        aid = str(uuid.uuid4())
        body = {
            "model": self.model,
            "state": {"drawing": aid},
            "assets": {aid: {"type": "image", "format": "png",
                             "data_base64": base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()}},
            "questions": {q["id"]: {"type": "noul", "instructions": q["text"]} for q in qs},
        }
        req = urllib.request.Request(API_URL, data=json.dumps(body).encode(), headers={
            "Authorization": "Bearer " + self.key, "Content-Type": "application/json",
            "TypeSafe-Danger-Zone-Images": "true", "TypeSafe-Danger-Zone-Long-Context": "true"})
        for attempt in range(5):
            try:
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=60) as resp:
                    reply = json.load(resp)
                ms = (time.time() - t0) * 1000
                break
            except urllib.error.HTTPError as err:
                if err.code in (401, 402, 403):
                    self.stopped = f"TypeSafe HTTP {err.code}: stopping"
                    raise RuntimeError(self.stopped)
                if attempt == 4 or err.code not in (408, 429, 500, 502, 503, 504, 529):
                    raise RuntimeError(f"HTTP {err.code}: {err.read()[:300]!r}")
            except (urllib.error.URLError, TimeoutError) as err:
                if attempt == 4:
                    raise RuntimeError(f"network: {err}")
            time.sleep(1.5 * (attempt + 1))
        with self.lock:
            self.calls += 1
            self.tokens += reply.get("usage", {}).get("input_tokens", 0)
        answers = reply["answers"]
        return {q["id"]: float(answers[q["id"]]["noul"]) for q in qs}, ms, reply.get("usage", {})


def run(model, env_file, limit=None, workers=16):
    key = load_key(env_file)
    jev = Jev(key, model)
    qs = questions()
    boxes, cells = wall_cells()
    refs = load_refs()
    out_path = os.path.join(HERE, "data", f"fingerprints_{model}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as handle:
            for line in handle:
                done.add(json.loads(line)["id"])
    jobs = [(f"ref:{n}", img, None) for n, img in refs.items()]
    jobs += [(f"sym:{i}", img, boxes[i]) for i, img in enumerate(cells)]
    jobs = [j for j in jobs if j[0] not in done]
    if limit:
        jobs = jobs[:limit]
    print(f"{len(jobs)} images to fingerprint with {len(qs)} questions each on {model}", flush=True)
    lock = threading.Lock()
    lat = []

    def one(job):
        jid, img, box = job
        values, ms, usage = jev.fingerprint(img, qs)
        with lock:
            with open(out_path, "a") as handle:
                handle.write(json.dumps({"id": jid, "box": box, "values": values}) + "\n")
            lat.append(ms)
            if jev.calls % 100 == 0:
                print(f"  {jev.calls} done, ${jev.cost:.4f}, median {sorted(lat)[len(lat)//2]:.0f} ms", flush=True)
        return usage

    errors = 0
    with ThreadPoolExecutor(workers) as pool:
        for fut in [pool.submit(one, j) for j in jobs]:
            try:
                fut.result()
            except Exception as err:  # keep going on single failures; stop conditions set jev.stopped
                errors += 1
                if errors <= 5 or jev.stopped:
                    print("  error:", err, flush=True)
    lat.sort()
    print(f"done: {jev.calls} calls, {jev.tokens} input tokens, ${jev.cost:.4f}, "
          f"median {lat[len(lat)//2] if lat else 0:.0f} ms, p95 {lat[int(len(lat)*.95)] if lat else 0:.0f} ms, errors {errors}", flush=True)
    with open(os.path.join(HERE, "data", "ledger.jsonl"), "a") as handle:
        handle.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "calls": jev.calls,
                                 "input_tokens": jev.tokens, "usd": round(jev.cost, 6), "errors": errors}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refs", "probe", "run"])
    ap.add_argument("--model", default="jev-1.16.0")
    ap.add_argument("--env-file", default=None, help="optional .env-style file holding TYPESAFE_API_KEY")
    a = ap.parse_args()
    if a.cmd == "refs":
        print(sorted(build_refs()))
    else:
        run(a.model, a.env_file, limit=3 if a.cmd == "probe" else None)
