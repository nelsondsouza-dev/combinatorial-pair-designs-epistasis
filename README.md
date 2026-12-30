# Combinatorial Pair Designs with Unknown Endpoint Effects

Standalone open code and manuscript archive for *Exact Assay Minima, Erasure Robustness, and Single-Assay Fragility in Combinatorial Pair Designs with Unknown Endpoint Effects* (no formal journal, arXiv, or Zenodo publication).

- **Manuscript (PDF):** [`combinatorial_pair_designs_epistasis.pdf`](combinatorial_pair_designs_epistasis.pdf)
- **LaTeX source:** [`paper/combinatorial_pair_designs_epistasis.tex`](paper/combinatorial_pair_designs_epistasis.tex)
- **Verification & figure scripts:** [`code/`](code/)
- **Computed JSON results:** [`results/`](results/)
- **Figures:** [`figures/`](figures/)

## Summary of Findings

- **Exact erasure hierarchy:** Quotienting symmetric bilinear matrix completion by unrestricted endpoint offsets yields closed exact minima for `0`-, `1`- (phase transition at `r = 6`), and `2`-erasure robustness (`m_2(r) = q + r + 6` for `r >= 3`).
- **Single-assay fragility & the KLF1+SET paradox:** Minimal-erasure designs carry a `>190 sigma` two-assay holdout floor. On Norman et al. (2019), dropping a single pair improves the global condition number while inflating directional contrast variance by `4,738.91x`.
- **Honest negative empirical checks:** Raw bilinear leverage calibration and fixed-`lambda` V-optimal active-acquisition gains failed under cross-validation. On the Replogle 400-pair slice at extended `lambda <= 10^4`, predicting zero (`1.2725`) slightly beat both projected (`1.288`) and raw (`1.714`) ridge.

## Quick Verification

```bash
python3 code/verify_q2_paper.py
sha256sum -c SHA256SUMS.txt
```

## Author & License

- **Author:** Nelson Dsouza (Independent Researcher · `nelson@adaptiveweights.com` · ORCID [`0009-0008-5328-2722`](https://orcid.org/0009-0008-5328-2722))
- **License:** MIT ([`LICENSE`](LICENSE))
