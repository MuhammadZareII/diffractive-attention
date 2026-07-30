# Superseded manuscripts

Kept for provenance. **Do not cite these.** Numbers in them were corrected in
later rounds, and the corrections are the substance of the project; see
`results/v3_results/INDEX.md`, which records superseded values rather than
overwriting them.

## `main.tex` — first draft

Superseded by `../scaling-law/main_v2.tex`. Its scaling analysis was not
pair-resolved, and several conditioning numbers were measured with a
`D \ T` solve on an ill-conditioned dictionary, which inflated the realisation
error by roughly 45x. See `docs/HANDOFF.md` section 4.

## `main_v3.tex` — superseded by `main_v4.tex`

Three specific reasons, all of them corrections rather than additions:

1. **Table 2 was grid-64 and conflated three objectives.** Its "optimised" row
   averaged over coherence weights w = 0, 0.5 and 2, so it described no single
   stack. `main_v4.tex` reports the w = 0 stack at grid 128, which is the one
   every downstream experiment actually uses.
2. **Finding 3 attributed R8's failure to scale-invariance.** Round 4 measured
   that the fixed regularisation mu was the real cause: at r = 32, 3.4 % of the
   spectrum lies below sqrt(mu), hiding a factor of 6.4 in kappa_F, while at
   r = 16 the blind region is empty. Fixing the scale-invariance alone
   reproduced the failure unchanged.
3. **The r = 32 verdict was an artefact of evaluating at machine precision.**
   R7 showed the same dictionary reaches 0.124 relative error at the minimising
   solve tolerance, against 84.0 at machine precision.

`main_v3.pdf` and the v3 figure set are not tracked; the figures it shares with
v4 are in `../design-constraints/figs_v3/`.
