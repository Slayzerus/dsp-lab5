# DSP Lab 5 – Random signal analysis · Power spectrum estimation

Digital Signal Processing (dr inż. Halyna Nahorniak; course materials: prof. dr hab. Vasyl Martsenyuk), UBB — Radosław Skrzypczyński, Informatyka II st., Gr. 2. Own variant: **7**; all 15 variants are computed.

**Task (variant 7):**

* **(a) Statistical characteristics:** generate a uniformly distributed noise signal and compare it with Gaussian noise.
  The uniform noise has a flat, bounded histogram, excess kurtosis −1.19 (theory −1.2, Gaussian 0) and crest factor
  √3. The autocovariance is δ[k] for both: the signals differ only in their first-order statistics.
* **(b) PSD by the periodogram:** both spectra are flat at 2σ²/fₛ. U(−1, 1) lies 4.77 dB below N(0, 1) because its
  variance is 1/3; a uniform noise with variance 1 gives the same PSD as the Gaussian noise. The std/mean of the
  periodogram ordinates stays ≈ 1 for every record length, so the periodogram is not a consistent estimator.

**All 15 variants** are computed with one figure and one table of estimates (with theoretical values where they
exist) each: white, binary, coloured and non-stationary noise, random walk, sinusoid in noise, moving average, AR(2),
chirp, ergodic vs non-ergodic signals; periodogram, Welch, Yule–Walker and Burg estimators. The estimators are written
in NumPy and validated against NumPy, SciPy and statsmodels. Four defects of the example code of the instructions are
corrected.

| File | Content |
|---|---|
| `Lab5_Random_Signals_PSD.ipynb` | executed notebook (theory, implementation and validation, variant 7 in detail, all 15 variants, remarks on the example code, interpretation) |
| `Lab5_Random_Signals_PSD.pdf` | PDF export of the notebook |
| `Report_Lab5.pdf` / `.docx` | report based on the course template |
| `src/Lab5_Random_Signals_PSD.py` | the notebook as a plain Python script (jupytext percent format) |
| `figures/`, `results/` | all figures and the result tables of the notebook |
| `scripts/` | PDF export of the notebook and report generator |

Reproduce (Python 3.14, numpy, scipy, statsmodels, matplotlib, pandas, jupytext, nbconvert, python-docx; MS Word for the report PDF):

```
py -3.14 -m jupytext --to ipynb --output Lab5_Random_Signals_PSD.ipynb src/Lab5_Random_Signals_PSD.py
py -3.14 -m jupyter nbconvert --to notebook --execute --inplace Lab5_Random_Signals_PSD.ipynb
py -3.14 -X utf8 scripts/export_notebook_pdf.py Lab5_Random_Signals_PSD.ipynb Lab5_Random_Signals_PSD.pdf
py -3.14 -X utf8 scripts/make_report.py path/to/DSP_TemplateReport.docx
```

The random numbers come from generators with fixed seeds, so the results are reproducible.
