# Jev describes, cosine decides

A late entry to TypeSafe's find-the-logo puzzle: find the TypeSafe logo among 1,451 doodles, using Jev, TypeSafe's System One model, without Jev ever making the decision.

Jev answers yes/no questions about one image at a time ("Does the drawing contain at least 3 parallel lines?", "Does it look like it would smell nice?"). Its answers, one probability per question, become a fingerprint for that image. The doodle whose fingerprint is closest to the fingerprint of a reference logo wins. Jev never sees two images together, never sees the reference while it describes the wall, and never picks anything. The match is plain cosine similarity, in code.

![The nearest doodles to an altered TypeSafe logo, three ways](figure.png)

## How it works

1. `fp.py` cuts the puzzle into its 1,451 doodles and sends each one to Jev (`jev-1.16.0`) as a 280 x 280 image, with 540 yes/no questions in one request. 500 are the drawing-fingerprint questions from our drawing game [Jevoodle](https://www.jevoodle.com) (objects, parts, geometry). 40 more were written for this entry and ask about things a logo should not obviously have ("Does the drawing look like it would be fun to play with?", "Does it look like it is from the future?").
2. The reference images go through the same request.
3. `analyze.py` turns each answer into a z-score against the wall (how unusual that answer is among the 1,451 doodles), then ranks the doodles by cosine similarity to the reference.

1,458 Jev requests in all (1,451 doodles, 7 references), $0.29, a median of 558 ms per request.

## A fair test

An identical image would trivially give an identical fingerprint, so the reference is never the wall's copy. The wall's logo is a thin pink outline on black. The references are TypeSafe's black-and-white mark, altered:

| Reference | 540 questions | 204 questions with no shape words | 40 "vibe" questions | Plain pixel matching |
| --- | ---: | ---: | ---: | ---: |
| Rotated 90 degrees | 1st | 2nd | 4th | 1,434th |
| Rotated 37 degrees | 1st | 1st | 3rd | 667th |
| Black on white, rotated 45 degrees | 1st | 2nd | 3rd | 952nd |
| Drawn by hand with a mouse | 1st | 1st | 1st | 1,379th |
| Upright (control) | 1st | 1st | 1st | 1st |
| Rotated 180 degrees (control) | 1st | 1st | 1st | 1st |
| Shrunk to 18 pixels, rotated 20 degrees | 29th | 654th | 201st | 297th |

Each cell is where the real logo lands among the 1,451 doodles. Upright and 180 degrees are controls only: the mark is close to symmetric under a half turn, and plain pixel matching finds both. The four altered references are the test, and pixel matching ranks the logo between 667th and 1,434th for them. "No shape words" means none of circle, line, square, triangle, star, letter, arrow, shape, logo, symbol and similar words (the full list is in `questions.json`); the flag and the 40 extra questions were fixed before any result was seen.

## How short can the fingerprint be?

**Four numbers.** A search that knows where the logo is looked for the shortest list of questions that ranks it first for all four altered references, with a clear margin:

| Question | Logo | Typical doodle |
| --- | ---: | ---: |
| Does the drawing contain at least 3 parallel lines? | 0.96 | 0.05 |
| Does the drawing contain at least 2 parallel lines? | 0.98 | 0.13 |
| Does the drawing contain at least 2 protruding parts? | 0.68 | 0.53 |
| Does the drawing look like a envelope? | 0.05 | 0.04 |

(The question wording is generated from templates, typos included.) To check this is not tuned to one reference: the same search, run on three references at a time, picked three or four questions each time, and the fourth reference, which the search never saw, ranked the logo first in all four cases. A random list of five questions ranks the logo first for all four references 0.75% of the time. The four questions also rank it first for references the search never used: the two controls and the 18-pixel version, where all 540 questions put it 29th.

Choosing questions without knowing the answer (the questions on which three references look most unlike a typical doodle, then testing the fourth), the full 540 work. Lists of 30 to 120 such questions keep the logo in the top three for every reference, but no length up to 120 puts it first for all four.

## A surprising mix

**Eight questions with no shape in them.** From the 40 vibe questions only, the same search found this:

| Question | Logo | Typical doodle |
| --- | ---: | ---: |
| Does the drawing look like it lives in a forest? | 0.03 | 0.07 |
| Does the drawing look like a plant? | 0.04 | 0.14 |
| Does the drawing look like it would smell nice? | 0.11 | 0.33 |
| Does the drawing look like it is smiling? | 0.05 | 0.17 |
| Does the drawing look like a road sign? | 0.09 | 0.34 |
| Does the drawing look like it is moving fast? | 0.04 | 0.11 |
| Does the drawing look like it could swim? | 0.05 | 0.27 |
| Does the drawing look like it would be fun to play with? | 0.54 | 0.33 |

The TypeSafe logo, as far as Jev is concerned: no smile, no smell, cannot swim, fun to play with. Run on three references at a time, this search picked six to eleven vibe questions, and the unseen fourth reference ranked the logo first every time. With no selection at all, the 40 vibe questions together put the logo in the top four for every altered reference, and first for the hand-drawn one. The eight rank it first for both controls and ninth for the 18-pixel version.

## Limits

- One puzzle and one logo.
- The short lists were chosen by a search that knows where the logo is. The held-out check shows they carry over to a reference the search never saw, not that they would find a different logo.
- Shrunk to 18 pixels, the reference fails with all 540 questions (29th); only the four-question list finds it.

## Run it

Python 3.10 or newer: `pip install -r requirements.txt`.

- `python analyze.py` reproduces every number above from the saved fingerprints in `data/` (no key needed). Its output is in `data/analysis_output.txt`.
- `python fig.py` redraws the figure.
- `python fp.py refs` rebuilds the reference images; `TYPESAFE_API_KEY=... python fp.py run` asks Jev again (about $0.29 at December 2026 prices; it stops at $3).

The puzzle image is from TypeSafe's contest post. The hand-drawn reference is the sketch from our first entry, [jev-doodle-search](https://github.com/EventumAI/jev-doodle-search). Built by [Eventum](https://www.eventum.ai).
