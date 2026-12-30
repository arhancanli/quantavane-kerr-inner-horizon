# The quantum energy flux at the inner horizon of Kerr black holes on the rotation axis

**Arhan Canli** (Quantavane). Preprint, version 1.0, 30 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed, and not checked by anybody outside the project. The proofs are not formalized in a proof assistant.

For a free massless scalar field on a rotating (Kerr) black hole of mass M and spin a, N. Zilberman, M. Casals, A. Ori and A. C. Ottewill ([arXiv:2203.08502](https://arxiv.org/abs/2203.08502)) found a sum over modes, K, for the coefficient of the singularity V⁻² of the ingoing energy flux at the inner horizon V = 0 in the Unruh state, and evaluated it numerically. The paper studies K on the rotation axis for all spins 0 < a < M.

## Results

| | Statement | Status |
|---|---|---|
| Theorem 1 | K is real-analytic in a, negative near a = 0 and near a = M, and has only finitely many zeros in (0, M) | proof by hand, with Theorem 6(b) |
| Theorem 2 | each term equals 2 ω₋ τ { (ω₋/ω₊) \|R₂\|² − 1/(e^{2πω₋/κ₋} − 1) }; on the axis ω± = ω | proof by hand |
| Theorem 3 | the sum converges absolutely, locally uniformly in a | proof by hand |
| Theorem 4 | a ↦ K is real-analytic on (0, M) | proof by hand |
| Theorem 5 | K = −κ₋⁴/(480 π²) (1 + o(1)) as a → M | proof by hand |
| Theorem 6 | (a) a⁷K → C₀M³ as a → 0, with an explicit integral C₀; (b) C₀ ≤ −9.3·10⁻⁵ < 0 | (a) by hand; (b) with computer assistance |
| Theorem 7 | ⟨T_VV⟩ = (K + o(1))/(κ₋V)² on the axis in the Unruh state, for all 0 < a < M | proof by hand, **given** the sources below |

Theorem 7 uses results of other papers: D. Häfner, C. Klein, [arXiv:2602.09796](https://arxiv.org/abs/2602.09796) (the Unruh state on Kerr; it rests on P. Millet, [arXiv:2302.06946](https://arxiv.org/abs/2302.06946)); C. Gérard, [arXiv:1806.07645](https://arxiv.org/abs/1806.07645), Theorem 9.7; and Lemmas 7 and 8 of our preprint [quantavane-kerr-de-sitter-inner-horizon](https://github.com/arhancanli/quantavane-kerr-de-sitter-inner-horizon), version 1.0. If one of them were wrong, Theorem 7 would be open and the others would stay.

**Numerical only** (no error bounds): C₀ = −1.085·10⁻⁴; K > 0 for spins between about 0.20 M and 0.862 M, so that K changes sign twice.

## What it does not say
- It does not say that K has a zero, how many zeros there are, or where they are. It gives no sign at any given spin.
- Theorem 7 is about one quantum state and about the two points of the axis. Other states, other angles, other fields and curvature coupling are not treated.
- The metric is fixed. The back-reaction is not computed, and nothing is said about cosmic censorship or about the final state of the interior.

## Credits
- N. Zilberman, M. Casals, A. Ori, A. C. Ottewill ([2203.08502](https://arxiv.org/abs/2203.08502)): the formula for K, its values, the change of sign at 0.862, the power law near extremality.
- T. McMaken ([2405.13221](https://arxiv.org/abs/2405.13221)): the second change of sign at slow spin, and the question what happens as a → 0; the near-extremal law in absolute value.
- N. Zilberman, A. Ori ([2105.06521](https://arxiv.org/abs/2105.06521)): the same near-extremal law for the charged hole.
- S. Hollands, R. M. Wald, J. Zahn ([1912.06047](https://arxiv.org/abs/1912.06047)): the V⁻² singularity and the comparison state.
- D. Häfner, C. Klein; C. Gérard; P. Millet: see above.

Section 10 of the paper lists the places that were searched for earlier work and those that were not. If you know earlier work, please open an issue and it will be credited.

## What a reader should check first
Section 8 (the mode sum of the Unruh state, Propositions 6 and 7); Section 5, Steps 1, 4 and 6; Section 6, the domination; Section 7 together with `programs/certificate.py`.

## Programs
Python 3.12, `pip install numpy==2.5.4 scipy==1.18.1 python-flint==0.9.0`.

**Part of a proof** (ball arithmetic): `certificate.py` with `lg.py` and `nodes.py` proves Theorem 6(b). The integral is split into eight independent parts:

```
cd programs
for part in tail small outer panels-a panels-b panels-c panels-d panels-e; do python3 certificate.py $part; done
python3 certificate.py add
```

The header of `certificate.py` lists the ranges of n and W that each part covers; the programs assert that they fit together (Section 7 of the paper, "Ranges"). Each part ends with a line `RESULT ... PROVED` or `RESULT ... NOT PROVED`; `add` adds the proved bounds with exact fractions. Each part takes at most a few minutes on one core. `certificate.py controls` compares node values with an independent integration and requires that wrong variants are detected: a wrong coefficient, a wrong temperature, a path on the wrong side, the opposite sign.

**Floating point, no error bounds, not used in any theorem:** `modes.py` (radial and angular solutions), `check_kerr.py formulas | spin08 | ends` (closed form against the published form, also for m ≠ 0; the published value at a = 0.8 M; both ends of the spin range), again with wrong variants that must be detected.

`run_and_check.sh` runs a program and requires the expected line. The workflow `Checks` runs everything and fails if a check fails.

## Use of AI
Artificial intelligence was used for assistance: in finding and writing the proofs, in the programs, in the literature search, in the internal checks and in the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
