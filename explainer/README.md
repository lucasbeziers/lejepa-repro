---
title: Can a model unscramble a hidden world?
emoji: 🙂
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Scramble your picture, then watch a model unscramble it
tags:
  - explainer
  - self-supervised-learning
  - jepa
  - neurips-2026
---

# Can a model unscramble a hidden world?

A one-page interactive explainer for **[When Does LeJEPA Learn a World Model?](https://arxiv.org/abs/2605.26379)**
(Klindt, LeCun, Balestriero), made for the *Reproduce with ML Intern* hackathon's *Best explainer* category. It goes
with our full reproduction, [lejepa-table1-repro](https://huggingface.co/spaces/LucasBeziers/lejepa-table1-repro).

## Why I chose this concept

I wanted to work on a paper that used the JEPA framework for world models, ideally with a visual application. Thanks to the two-dimensional visualization, the visitor gets a much better feel for the intuition behind the concept, instead of being given blocks of text. The visitor quickly understands the topic thanks to the introduction at the top, then understands the details better by interacting (drawing and changing the knobs), and with the next section they clearly understand the value of the paper's main method by comparing the learning curves. Finally, the last small box is for the most interested, who want to see the results for higher dimensions.

## How the page explains it

The paper asks when a model trained only on pairs of related views ends up recovering the hidden factors that
generated its data. With two hidden factors the authors' RealNVP "lens" (mixing) and their matched encoder each hold
four numbers, so the page computes both exactly in the browser, pixel by pixel, on any picture:

1. **Beat the model.** The visitor picks a picture (presets, a photo, or a drawing): it is the hidden
   world z. The page shows it through the lens, x = g(z), which is all the model sees, then lets the visitor turn the
   encoder's four weights by hand to undo the lens. The result is laid on the picture with the best affine map
   (rotate, stretch, slide, never bend), and its R²(h → z) is shown live. A button replays SIGReg's real training
   on the same knobs: it ends with every weight at about 2.00, the lens's own weights run backwards.
2. **The race.** SIGReg, VICReg-style whitening and InfoNCE unscramble the visitor's picture side by side, replaying
   their real training runs, with R²(h → z) against the training step. With two hidden numbers SIGReg and VICReg
   reach 99.999 %, while InfoNCE stays near 95 % with a visible bend.
3. **With more hidden numbers.** A table of R²(h → z) from our reproduction of Table 1 (N = 2 to 4 096).

## Simplifications

- The race is one run per objective: Table 1 cell N = 2, seed 0, candidate 0 (the paper keeps the best of three
  candidates for N ≤ 32), trained on a CPU. The Table 1 runs used GPUs, so the last digits differ slightly
  (final R²: SIGReg 0.999998, VICReg 0.999997, InfoNCE 0.9506 here; 0.999999, 0.999998, 0.947 on GPU).
- The race replays weights recorded every 10 steps. Its R² uses an affine map fitted on 10 000 fresh points; the
  game fits it in the browser on 3 000 points, so the two can differ in the last digit.
- The picture covers each hidden number from −2.5 to 2.5, where 99 % of the Gaussian training data lies.
- The sentences on why InfoNCE degrades paraphrase the paper; this page does not test them.

Data: `world.json`, recorded by `world.py` with the authors' unmodified code
([klindtlab/lejepa-identifiability](https://github.com/klindtlab/lejepa-identifiability), commit `de7503f`): a
wrapper records the encoder's weights during the authors' training loop without changing the training, and the
page's formulas match the authors' lens and encoder (both checked by tests). The table comes from `results/` of the
reproduction. A single static `index.html`, styled with the Bloc charter (`bloc.css`, Archivo and Inter fonts under
the OFL, served locally). Pictures and photos stay in the visitor's browser.
