"""Build Report_Lab5.docx / Report_Lab5.pdf from the course template.

Usage:  py -3.14 -X utf8 scripts/make_report.py [path/to/DSP_TemplateReport.docx]
Run after the notebook has been executed: the numbers come from results/*.csv, the figures from figures/.
The statements of the report are checked against the numbers (assertions) before the document is written.
"""
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from report_builder import Report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parents[1] / "Lab3" / "DSP_TemplateReport.docx"
REPO = "https://github.com/Slayzerus/dsp-lab5"
DATE = "19.12.2026"        # day the exercise was carried out (notebook executed); kept when the report is regenerated

STAT7 = pd.read_csv(RES / "v7_statistics.csv", index_col=0, encoding="utf-8")
PSD7 = pd.read_csv(RES / "v7_psd_levels.csv", index_col=0, encoding="utf-8")
VR = pd.read_csv(RES / "v7_periodogram_variance.csv", encoding="utf-8")
SUM = pd.read_csv(RES / "variants_summary.csv", index_col=0, encoding="utf-8")
MET = pd.read_csv(RES / "variants_metrics.csv", encoding="utf-8")
V15 = pd.read_csv(RES / "v15_methods.csv", index_col=0, encoding="utf-8")
VAL = pd.read_csv(RES / "validation.csv", index_col=0, encoding="utf-8").iloc[:, 0]
SIGS = ["N(0, 1)", "U(−1, 1)", "U(−√3, √3)"]

TASKS = {
    1: "white Gaussian noise: mean, variance, ergodicity (running mean); periodogram",
    2: "binary 0/1 signal: histogram, mean, autocorrelation; Welch with different window sizes",
    3: "coloured noise (white noise → low-pass FIR): autocovariance; PSD before and after filtering",
    4: "non-stationary signal (piecewise variance): local mean and variance; Welch per segment",
    5: "random walk (cumulative sum of noise): autocorrelation; PSD and low-frequency content",
    6: "autocorrelation vs autocovariance of white noise; FFT PSD vs analytical PSD",
    7: "uniform vs Gaussian noise: characteristics; PSDs by the periodogram",
    8: "sinusoid embedded in noise: statistics; frequency detection with Welch",
    9: "mean and variance in sliding windows; variance reduction by Welch over many trials",
    10: "Gaussian noise through a moving-average filter: histogram, autocorrelation; periodogram before/after",
    11: "AR(2) process: autocorrelation; parametric (AR) PSD vs theoretical PSD",
    12: "stationarity test with window statistics; spectrogram / time-varying Welch",
    13: "two signals of different power: energy, standard deviation; Welch with Hamming and Hann",
    14: "ergodic vs non-ergodic signal: running and ensemble means; PSD from one vs many realizations",
    15: "sinusoid + noise + DC offset: statistics; periodogram, Welch and AR compared",
}
CAPTIONS = {
    1: "white Gaussian noise: signal with x̄ and ±s, running mean with the ±1.96/√n envelope, periodogram against "
       "2σ²/fₛ",
    2: "binary 0/1 signal: histogram, autocorrelation μ² + σ²δ[k], Welch PSD for nperseg = 64, 256 and 1024 with "
       "the DC line",
    3: "coloured noise: input and output of the FIR low-pass (51 taps, 100 Hz), autocovariance against σ²Σh[n]h[n+k], Welch PSD "
       "before and after filtering against σ²|H(f)|²",
    4: "piecewise variance: signal with ±2σ, local mean and variance (W = 500), Welch PSD of each segment and of the "
       "whole record",
    5: "random walk: 8 realizations, autocorrelation compared with white noise, PSD with the 1/f² law",
    6: "autocorrelation R[k] and autocovariance C[k] of white noise with μ = 0 and μ = 1, two-sided FFT PSD against "
       "σ²/fₛ",
    7: "summary of variant 7: histograms, autocovariances and averaged periodograms of the three noises",
    8: "sine 123.4 Hz in noise (SNR −9 dB): time signal, Welch PSD with the detected peak, detection rate against SNR",
    9: "sliding-window mean and variance, 12 periodograms and 12 Welch estimates, variance of the estimate against "
       "the number of segments K",
    10: "moving average M = 10: histograms, triangular autocorrelation, periodogram before and after filtering "
        "with |H(f)|²",
    11: "AR(2): autocorrelation against theory, Yule–Walker and Burg PSDs against the theoretical PSD and Welch, "
        "AIC against the model order",
    12: "window means and variances, spectrogram of the chirp, Welch PSD of five 4-s segments",
    13: "two white noises with σ = 1 and 3: time signals, Welch PSD with Hann and Hamming windows, window spectra",
    14: "ergodic vs non-ergodic signal: running means, time averages of 300 realizations, periodograms near f = 0",
    15: "sine + noise + DC: histogram with the theoretical density, periodogram / Welch / AR, zoom on the tone",
}


def minus(text):
    """Typographic minus before numbers (not inside `code`, words, ranges or exponents like 1e-16)."""
    parts = re.split(r"(`.+?`)", str(text))
    return "".join(t if t.startswith("`") else re.sub(r"(?<![\w)\]])-(?=\d)", "−", t) for t in parts)


class Lab5Report(Report):
    def _runs(self, par, text, size=12, italic=False):
        return super()._runs(par, minus(text), size, italic)

    def table(self, header, rows, *args, **kwargs):
        return super().table(header, [[minus(v) for v in r] for r in rows], *args, **kwargs)


def g(v, nd=4):
    """Number for a table: compact, tiny values in scientific notation, NaN as a dash."""
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if abs(v) < 1e-12:
        return "0"
    if abs(v) < 1e-3:
        return f"{v:.1e}"
    return f"{v:.{nd}g}"


def m(no, start):
    """Row of variants_metrics.csv: variant no, quantity starting with `start` (exactly one match)."""
    rows = MET[(MET.variant == no) & MET.quantity.str.startswith(start)]
    assert len(rows) == 1, (no, start, len(rows))
    return rows.iloc[0]


def est(no, start):
    return float(m(no, start)["estimate"])


# --- the statements of the report, checked against the results -----------------------------------------------------
lvl = PSD7.loc["mean of 500: level [dB]"]
th_db = PSD7.loc["theory [dB]"]
D47 = lvl["N(0, 1)"] - lvl["U(−1, 1)"]
DEQ = lvl["N(0, 1)"] - lvl["U(−√3, √3)"]
assert abs(D47 - 10*math.log10(3)) < 0.02 and abs(DEQ) < 0.02
assert (lvl - th_db).abs().max() < 0.001
assert STAT7.loc["normality test p-value", "N(0, 1)"] > 0.05
assert (STAT7.loc["normality test p-value", ["U(−1, 1)", "U(−√3, √3)"]] < 1e-6).all()
assert (STAT7.loc["excess kurtosis", ["U(−1, 1)", "U(−√3, √3)"]] + 1.2).abs().max() < 0.05
assert VR["periodogram std/mean"].between(0.95, 1.05).all()
K127 = VR[(VR["Welch-256 segments K"] == 127)]["Welch-256 std/mean"]
assert (K127 - 1/math.sqrt(127)).abs().max() < 0.01
assert abs(est(9, "fitted exponent") + 1) < 0.05
assert est(11, "order chosen by AIC") == 2 and est(11, "max |PSD error| Burg p = 2") < est(11, "max |PSD error| Welch")
assert abs(est(8, "detected frequency") - 123.4) < 0.1
assert abs(est(5, "PSD slope 2–200 Hz (mean") + 2) < 0.1
assert est(12, "chirp + noise: Levene") > 0.05 and est(12, "chirp + noise: ANOVA") > 0.05
assert abs(V15.loc["tone power (±5 Hz)", "AR Burg p = 94 (AIC)"] - 2) < 0.05
assert V15.loc["tone power (±5 Hz)", "AR Burg p = 8"] < 1.6
assert VAL.max() < 1e-12
N_TH = int(MET.theory.notna().sum())
P_OPT = int(V15.columns[-1].split("p = ")[1].split()[0])

rep = Lab5Report(TEMPLATE, lab=5, date=DATE,
             topic="Random signal analysis (statistical characteristics of random signals); "
                   "power spectrum estimation (periodogram, Welch, AR)",
             variant="7 (obliczono też wszystkie warianty 1–15)", variant_label="Wariant")

# 1 ---------------------------------------------------------------------------------------------------------------
rep.heading("1. Problem statement")
rep.para("The activity (instructions “9. Random Signal Analysis. 9. Power Spectrum Estimation”) has 15 variants; each "
         "contains a task on the statistical characteristics of a random signal (a) and a task on the estimation of "
         "its power spectral density, PSD (b). **Variant 7** was solved in detail and **all 15 variants were "
         "computed** for comparison:")
rep.bullets([
    "**Variant 7 (a):** generate a uniformly distributed noise signal and compare its characteristics to Gaussian "
    "noise;",
    "**Variant 7 (b):** estimate and compare the PSDs of both signals using the periodogram.",
], size=11)
rep.para("Theory used. Mean μ = E{x[n]}, variance σ², autocorrelation R[k] = E{x[n]·x[n+k]}, autocovariance "
         "C[k] = R[k] − μ², excess kurtosis κ = E{(x − μ)⁴}/σ⁴ − 3 (0 for the Gaussian, −1.2 for the uniform "
         "distribution). A process is wide-sense stationary if μ is constant and R depends only on the lag k; it is "
         "ergodic if time averages of one realization equal ensemble averages. **Wiener–Khinchin:** the PSD is the "
         "Fourier transform of R[k]. **Periodogram:** P(f) = |Σₙ x[n]·e^(−j2πfn/fₛ)|²/(N·fₛ), doubled for "
         "0 < f < fₛ/2 (one-sided); for white noise its expected value is the flat level **2σ²/fₛ**. **Welch:** the "
         "mean of K windowed periodograms of overlapping segments (variance ≈ 1/K, resolution ≈ fₛ/nperseg). "
         "**AR(p) model:** x[n] = −Σₖ aₖ·x[n−k] + w[n] with PSD 2σ_w²/(fₛ·|A(f)|²); coefficients by the "
         "Yule–Walker equations or Burg's method.", size=11)

# 2 ---------------------------------------------------------------------------------------------------------------
rep.heading("2. Input data")
rep.para("**Variant 7:** three white noises of N = 10 000 samples, fₛ = 1000 Hz: **N(0, 1)**; **U(−1, 1)** as in the "
         "instructions (`np.random.uniform(-1, 1, N)`); and **U(−√3, √3)**, a uniform noise with the same variance "
         "as N(0, 1), which separates the effect of the distribution from the effect of the power. Periodograms: "
         "N = 1024 samples, rectangular window, one realization and the mean of 500 independent realizations; the "
         "variance of the periodogram is measured for N = 256 … 16 384. All random numbers come from NumPy's "
         "generator with the fixed seed 2026, so every number of this report is reproducible.")
rows = [(no, TASKS[no], SUM.loc[no, "signal"]) for no in range(1, 16)]
rep.table(["No", "task (a; b)", "signal used"], rows, caption="The 15 variants and the signals used", size=8.5,
          col_widths=[0.9, 8.4, 6.2], keep_together=False)
rep.para("Environment: Python 3.14.2, NumPy 2.4.1, SciPy 1.18.1, statsmodels 0.15.0, Matplotlib 3.10.8, "
         "pandas 3.0.6, Jupyter.", size=11)

# 3 ---------------------------------------------------------------------------------------------------------------
rep.heading("3. Commands used")
rep.subheading("a) Source code (core of the notebook Lab5_Random_Signals_PSD.ipynb)")
rep.code('''
r7 = np.random.default_rng([2026, 7])               # reproducible generator
g  = r7.normal(0.0, 1.0, N)                         # N(0, 1)
u  = r7.uniform(-1.0, 1.0, N)                       # U(-1, 1), as in the instructions
ue = r7.uniform(-np.sqrt(3), np.sqrt(3), N)         # uniform, same variance as N(0, 1)
x.mean(), x.var(ddof=1), stats.skew(x), stats.kurtosis(x)      # kurtosis: excess
stats.normaltest(x), stats.kstest(x, dist.cdf)      # D'Agostino-Pearson and KS tests

def acf(x, maxlag, biased=True, demean=False):      # r[k] = (1/N) sum x[n] x[n+k]
    x = x - x.mean() if demean else x               # demean=True: autocovariance
    n = x.size
    nfft = 1 << int(np.ceil(np.log2(2*n - 1)))
    X = np.fft.rfft(x, nfft)
    r = np.fft.irfft(X*np.conj(X), nfft)[:maxlag + 1]
    return r/n if biased else r/(n - np.arange(maxlag + 1))

def periodogram_fft(x, w, fs=1000):                 # |DFT(x w)|^2 / (fs sum w^2)
    n = x.size
    P = np.abs(np.fft.rfft(x*w))**2/(fs*np.sum(w**2))
    P[1:n//2 + n % 2] *= 2                          # one-sided; not at DC and Nyquist
    return np.fft.rfftfreq(n, 1/fs), P

def welch_psd(x, fs=1000, nperseg=256):             # mean over half-overlapping segments
    w, step = get_window("hann", nperseg), nperseg//2
    starts = range(0, len(x) - nperseg + 1, step)
    segs = [periodogram_fft(x[s:s + nperseg], w, fs)[1] for s in starts]
    return np.fft.rfftfreq(nperseg, 1/fs), np.mean(segs, axis=0), len(segs)

def ar_burg(x, p):                                  # reflection coefficients + Levinson
    x = x - x.mean()
    a, E = np.array([1.0]), x @ x/x.size
    f, b = x[1:].copy(), x[:-1].copy()
    for _ in range(p):
        k = -2.0*(f @ b)/(f @ f + b @ b)
        a = np.r_[a, 0.0]
        a, E = a + k*a[::-1], E*(1 - k*k)
        f, b = (f + k*b)[1:], (b + k*f)[:-1]
    return a, E

def ar_psd(a, sigma2, f, fs=1000):                  # 2 sigma^2 / (fs |A(f)|^2)
    _, h = freqz([1.0], a, worN=f, fs=fs)
    return 2*sigma2/fs*np.abs(h)**2
''')
rows = [(name, f"{v:.1e}" if v else "0") for name, v in VAL.items()]
rep.table(["check", "max |difference|"], rows,
          caption="Validation of the own estimators against NumPy, SciPy and statsmodels", size=8.5,
          col_widths=[11.0, 3.5])
rep.para("The example code of the instructions was run and checked; the following points were corrected:", size=11)
rep.bullets([
    "the sliding-window loop `range(0, N - window_size, step)` stops one window early (18 instead of 19 windows "
    "for N = 10 000, W = 1000, step 500; the last 500 samples are never analysed) – the limit must be "
    "`N - window_size + 1`;",
    "the PSD plots use `semilogy(f, Pxx)` (linear values on a log axis) with the label “dB/Hz” – here the PSD is "
    "converted to 10·log₁₀(P) and labelled dB re 1/Hz;",
    "`scipy.signal.periodogram` and `welch` subtract the mean by default (`detrend='constant'`), which removes the DC "
    "line of the 0/1 signal, of the non-ergodic signal and of the DC offset (variants 2, 14, 15) – `detrend=False` "
    "is used where the mean matters;",
    "`from spectrum import pburg` fails (no build of the package for Python 3.14) – Burg's method was implemented "
    "and gives the same coefficients as `statsmodels.regression.linear_model.burg`;",
    "smaller points: a stray brace in the first cell of the class notebook; the “brown noise” and the “random walk” "
    "listings are the same non-stationary process.",
], size=11)
rep.subheading("b) Screenshots")
rep.figure(FIG / "fig01_v7_signals_histograms.png",
           "Variant 7: the first 300 samples of N(0, 1), U(−1, 1) and U(−√3, √3) (dashed ±σ) and their histograms "
           "against the theoretical densities", 16.0)
rep.figure(FIG / "fig02_v7_qq_acf_running_mean.png",
           "Variant 7: Q–Q plots against the normal distribution, normalized autocovariances with the ±1.96/√N band, "
           "running means with the ±1.96σ/√n envelopes", 16.0)
rep.figure(FIG / "fig04_v7_periodogram.png",
           "Variant 7: periodogram of one realization (N = 1024) with its 33-bin mean, and the mean of 500 "
           "periodograms against the theoretical levels 2σ²/fₛ", 16.0)
rep.link("Link to the remote repository (GitHub): ", REPO)
rep.para("The repository contains the notebook (Lab5_Random_Signals_PSD.ipynb) with one figure and one table of "
         "estimates against theory for every variant, its PDF export (Lab5_Random_Signals_PSD.pdf), the source in "
         "plain Python (src/), all figures (figures/), the result tables (results/) and this report.", size=11)

# 4 ---------------------------------------------------------------------------------------------------------------
rep.heading("4. Outcomes")
rep.subheading("Variant 7: statistical characteristics")
S = STAT7


def pv(v):
    return "< 10⁻⁶" if v < 1e-6 else f"{v:.2f}"


rows = [
    ("mean (95 % interval)", *[f"{S.loc['mean', c]:+.4f} (±{S.loc['±1.96σ/√N', c]:.4f})" for c in SIGS]),
    ("variance (theory)", *[f"{S.loc['variance', c]:.4f} ({S.loc['variance (theory)', c]:.4f})" for c in SIGS]),
    ("standard deviation", *[f"{S.loc['std', c]:.4f}" for c in SIGS]),
    ("skewness (theory 0)", *[f"{S.loc['skewness', c]:+.4f}" for c in SIGS]),
    ("excess kurtosis (theory)", *[f"{S.loc['excess kurtosis', c]:+.3f} ({S.loc['excess kurtosis (theory)', c]:+.1f})"
                                  for c in SIGS]),
    ("min / max", *[f"{S.loc['min', c]:.3f} / {S.loc['max', c]:.3f}" for c in SIGS]),
    ("crest factor max|x|/σ", *[f"{S.loc['crest factor max|x|/σ', c]:.2f}" for c in SIGS]),
    ("KS test p vs own distribution", *[pv(S.loc["KS p-value vs own distribution", c]) for c in SIGS]),
    ("normality test p (D'Agostino)", *[pv(S.loc["normality test p-value", c]) for c in SIGS]),
]
rep.table(["quantity", *SIGS], rows, caption="Variant 7: statistics of the three noises (N = 10 000)", size=9,
          col_widths=[5.0, 3.5, 3.5, 3.5])
rep.para(f"All estimates agree with the theory. The two distributions differ only in their **first-order** "
         f"statistics: the uniform noise is bounded, its histogram is flat, its excess kurtosis is "
         f"{S.loc['excess kurtosis', 'U(−1, 1)']:+.3f} / {S.loc['excess kurtosis', 'U(−√3, √3)']:+.3f} (theory −1.2, "
         f"Gaussian {S.loc['excess kurtosis', 'N(0, 1)']:+.3f}) and its crest factor is √3 ≈ "
         f"{S.loc['crest factor max|x|/σ', 'U(−√3, √3)']:.2f} (Gaussian {S.loc['crest factor max|x|/σ', 'N(0, 1)']:.2f}). "
         f"The normality test rejects both uniform signals. The **second-order** statistics are the same: all "
         f"three autocovariances are δ[k] (Fig. 2) and the running means converge to 0 like 1/√n (mean-ergodic). In 19 "
         f"sliding windows of 1000 samples all variances and 37 of 38 means stay inside their 95 % bands (Fig. 4); one "
         f"or two values outside are expected by chance, so nothing indicates non-stationarity. The variance of uniform noise is even estimated more precisely, because "
         f"Var{{s²}} ≈ σ⁴(2 + κ)/W is smaller for κ = −1.2.", size=11)
rep.figure(FIG / "fig03_v7_sliding_windows.png",
           "Variant 7: mean and variance in sliding windows (W = 1000, step 500, 19 windows) with the 95 % bands of "
           "each distribution", 16.0)
rep.subheading("Variant 7: PSD by the periodogram")
P = PSD7
rows = [
    ("theory 2σ²/fₛ [dB re 1/Hz]", *[f"{P.loc['theory [dB]', c]:.3f}" for c in SIGS]),
    ("one realization: mean level [dB]", *[f"{P.loc['one realization: mean level [dB]', c]:.3f}" for c in SIGS]),
    ("one realization: std/mean of ordinates", *[f"{P.loc['one realization: std/mean of ordinates', c]:.3f}"
                                                 for c in SIGS]),
    ("mean of 500: level [dB]", *[f"{P.loc['mean of 500: level [dB]', c]:.3f}" for c in SIGS]),
    ("mean of 500: max deviation [dB]", *[f"{P.loc['mean of 500: max deviation [dB]', c]:.2f}" for c in SIGS]),
    ("Parseval Σ P·Δf (= power of the record)", *[f"{P.loc['Parseval Σ P·Δf (one realization)', c]:.4f}"
                                                  for c in SIGS]),
]
rep.table(["quantity", *SIGS], rows, caption="Variant 7: periodogram levels (N = 1024, fₛ = 1000 Hz)", size=9,
          col_widths=[6.0, 3.0, 3.0, 3.0])
rep.para(f"All three periodograms are flat (white noise). The 500-realization means lie within 0.001 dB of 2σ²/fₛ. "
         f"**U(−1, 1) lies {D47:.3f} dB below N(0, 1)** – exactly 10·log₁₀3 = 4.771 dB, the ratio of the variances "
         f"(1 vs 1/3). **U(−√3, √3), with the same variance as N(0, 1), gives the same PSD** (difference "
         f"{DEQ:+.4f} dB). The PSD is the Fourier transform of the autocorrelation, a second-order statistic: two "
         f"white noises with equal variance have the same autocorrelation σ²δ[k] and therefore the same PSD, "
         f"whatever their distribution.", size=11)
rows = []
for N_ in sorted(VR["N"].unique()):
    a = VR[(VR.N == N_) & (VR.signal == "N(0, 1)")].iloc[0]
    b = VR[(VR.N == N_) & (VR.signal == "U(−√3, √3)")].iloc[0]
    rows.append((N_, f"{a['periodogram bin spacing [Hz]']:.3f}", f"{a['periodogram std/mean']:.3f}",
                 f"{b['periodogram std/mean']:.3f}", int(a["Welch-256 segments K"]), f"{a['Welch-256 std/mean']:.3f}",
                 f"{b['Welch-256 std/mean']:.3f}", f"{1/math.sqrt(a['Welch-256 segments K']):.3f}"))
rep.table(["N", "Δf [Hz]", "periodogram std/mean N(0, 1)", "periodogram std/mean U(−√3, √3)", "Welch-256 K",
           "Welch std/mean N(0, 1)", "Welch std/mean U(−√3, √3)", "1/√K"], rows,
          caption="Variant 7: scatter of the PSD estimates (500 realizations)", size=8.5,
          col_widths=[1.4, 1.4, 2.3, 2.5, 1.6, 2.1, 2.4, 1.3])
rep.figure(FIG / "fig05_v7_periodogram_variance.png",
           "Variant 7: the periodogram ordinates divided by the true level follow the exponential distribution "
           "(left); their std/mean stays ≈ 1 for every N, while Welch improves as 1/√K (right)", 16.0)
rep.para("The ordinates of the periodogram are exponentially distributed for both noises, because every DFT "
         "coefficient is a sum of many samples and is nearly Gaussian (central limit theorem). Their std/mean is ≈ 1 "
         "for every N: a longer record only refines the frequency grid. The periodogram is unbiased but **not "
         "consistent**; averaging (Welch) is what reduces its variance.", size=11)

rep.subheading("All variants")
rows = [(no, SUM.loc[no, "statistics (a)"], SUM.loc[no, "PSD (b)"]) for no in range(1, 16)]
rep.table(["No", "(a) statistical characteristics", "(b) PSD estimation"], rows,
          caption="Results of all 15 variants", size=8, col_widths=[0.8, 7.3, 7.4], keep_together=False)
KEY = [
    (1, "periodogram: mean level"), (1, "periodogram: std/mean"),
    (2, "R[0]"), (2, "mean of R[k]"), (2, "Welch 1024: DC bin"),
    (3, "variance of the output"), (3, "output: stopband"),
    (4, "segment 4: Welch mean level"), (4, "whole record: Welch mean level"),
    (5, "PSD slope 2–200 Hz (mean"), (5, "P(5 Hz)/P(100 Hz)"),
    (6, "μ = 1: mean of R[k] − C[k]"), (6, "FFT PSD: mean level"), (6, "Wiener–Khinchin"),
    (7, "level difference N(0,1) − U(−1,1)"), (7, "level difference N(0,1) − U(−√3,√3)"),
    (8, "variance"), (8, "detected frequency"),
    (9, "periodogram: var/mean²"), (9, "Welch 128: var/mean²"), (9, "fitted exponent"),
    (10, "output variance"), (10, "ρ_y[5]"), (10, "output level at the first sidelobe"),
    (11, "a₁ Burg"), (11, "a₂ Burg"), (11, "peak frequency of the PSD"), (11, "max |PSD error| Burg p = 2"),
    (11, "max |PSD error| Welch"),
    (12, "chirp + noise: ANOVA"), (12, "chirp + noise: Levene"),
    (13, "energy ratio"), (13, "level difference 2 − 1"), (13, "level difference Hann − Hamming"),
    (14, "ergodic: std of time averages"), (14, "non-ergodic: std of time averages"),
    (14, "non-ergodic: DC bin, mean of 300"),
    (15, "excess kurtosis"), (15, "periodogram: tone power"), (15, "periodogram: DC power"),
    (15, "AR Burg p = 8: tone power"), (15, f"AR Burg p = {P_OPT} (AIC): tone power"),
]
rows = []
for no, q in KEY:
    r = m(no, q)
    unit = r["unit"] if isinstance(r["unit"], str) else ""
    rows.append((no, r["quantity"], g(r["estimate"]), g(r["theory"]), unit))
rep.table(["No", "quantity", "estimate", "theory", "unit"], rows,
          caption=f"Selected estimates against their theoretical values ({len(MET)} in total in "
                  "results/variants_metrics.csv)", size=8, col_widths=[0.8, 8.6, 2.3, 2.3, 1.8],
          keep_together=False)
for no in range(1, 16):
    rep.figure(FIG / f"fig{no + 5:02d}_variant_{no:02d}.png", f"Variant {no}: {CAPTIONS[no]}", 16.0)
rows = [(name, f"{r['peak frequency [Hz]']:.3f}", g(r["−3 dB width [Hz]"], 3), f"{r['tone power (±5 Hz)']:.3f}",
         f"{r['peak / noise floor [dB]']:.1f}", f"{r['noise floor 150–450 Hz [dB]']:.2f}", g(r["DC power (0–2 Hz)"]))
        for name, r in V15.T.iterrows()]
rep.table(["estimator", "peak [Hz]", "−3 dB width [Hz]", "tone power (2)", "peak / floor [dB]", "floor [dB]",
           "DC power (2.25)"], rows, caption="Variant 15: periodogram, Welch and AR (Burg) for the tone at 80.3 Hz",
          size=8.5, col_widths=[3.6, 1.8, 2.1, 2.0, 2.0, 1.7, 2.1])
rep.bullets([
    "**First- vs second-order statistics.** The distribution (histogram, kurtosis, Q–Q plot) and the correlation "
    "(autocorrelation, PSD) are independent pieces of information: Gaussian and uniform white noise of equal "
    "variance have identical PSDs (variant 7), a moving average changes the correlation but keeps the Gaussian "
    "distribution (variant 10), and a sine 9 dB below the noise leaves the histogram Gaussian but gives a 15 dB "
    "peak in the PSD (variant 8). Power is seen by both: the level difference of variant 13 is "
    f"{est(13, 'level difference 2 − 1'):.2f} dB for an energy ratio of {est(13, 'energy ratio'):.2f}.",
    "**Mean and DC line.** A non-zero mean adds μ² to the autocorrelation (variants 2, 6) and a line at f = 0 to the "
    "PSD (variants 2, 14, 15); the autocovariance and scipy's default detrending remove it.",
    "**Correlation ↔ spectral shape.** Filtering shapes the PSD by |H(f)|² and widens the autocorrelation: FIR "
    "low-pass (variant 3, stopband −95.4 dB), moving average (variant 10, triangular ρ[k], Dirichlet-shaped PSD), "
    "AR(2) (variant 11, damped oscillation and a resonance at 155 Hz), integrator (variant 5, PSD slope "
    f"{est(5, 'PSD slope 2–200 Hz (mean'):.2f} ≈ −2).",
    "**Stationarity and ergodicity.** Piecewise variance (variant 4) and the random walk (variant 5) are not "
    "stationary; the chirp (variant 12) passes the mean/variance test (ANOVA p = "
    f"{est(12, 'chirp + noise: ANOVA'):.2f}, Levene p = {est(12, 'chirp + noise: Levene'):.2f}) although its "
    "spectrum moves from 20 to 450 Hz; the non-ergodic signal (variant 14) has time averages that converge to the "
    "random level of each realization.",
    "**Estimators.** The periodogram is asymptotically unbiased but not consistent (std/mean ≈ 1); Welch reduces the variance as "
    f"K^({est(9, 'fitted exponent'):.2f}) at the cost of resolution; AR is the most accurate for a matched model "
    f"(variant 11: {est(11, 'max |PSD error| Burg p = 2'):.2f} dB against {est(11, 'max |PSD error| Welch'):.2f} dB "
    f"for Welch) but needs p = {P_OPT} for a sinusoid in noise (variant 15).",
], size=11)

# 5 ---------------------------------------------------------------------------------------------------------------
rep.heading("5. Conclusions")
rep.para("For the reasons given, we conclude that:", keep_next=True)
rep.bullets([
    "Uniform and Gaussian white noise (variant 7) differ in their first-order statistics – a bounded flat histogram, "
    f"excess kurtosis {S.loc['excess kurtosis', 'U(−√3, √3)']:+.2f} vs {S.loc['excess kurtosis', 'N(0, 1)']:+.2f}, "
    f"crest factor {S.loc['crest factor max|x|/σ', 'U(−√3, √3)']:.2f} vs "
    f"{S.loc['crest factor max|x|/σ', 'N(0, 1)']:.2f} – but not in their second-order statistics: both have the "
    f"autocovariance σ²δ[k] and a flat PSD at 2σ²/fₛ. U(−1, 1) lies {D47:.2f} dB lower only because its variance is "
    f"1/3; with equal variance the periodograms coincide ({DEQ:+.4f} dB). The PSD does not reveal the distribution "
    "of a signal.",
    "For white noise the periodogram is unbiased (the mean of 500 realizations is within 0.001 dB of the theory) but not consistent: "
    "its ordinates are exponentially distributed with std/mean ≈ "
    f"{VR['periodogram std/mean'].mean():.2f} for every N from 256 to 16 384. Averaging K segments (Welch) reduces "
    f"std/mean as 1/√K ({K127.iloc[0]:.3f} for K = 127) at the cost of frequency resolution.",
    f"All 15 variants were computed; of {len(MET)} estimates, {N_TH} have a theoretical reference value and "
    "agree with it up to the statistical scatter; the clear exception is the AR model of too low an order (p = 8) in "
    f"variant 15. Examples: AR(2) coefficients {est(11, 'a₁ Burg'):.3f} / "
    f"{est(11, 'a₂ Burg'):.3f} for −0.75 / 0.5, the sine detected at {est(8, 'detected frequency'):.2f} Hz for "
    "123.4 Hz at −9 dB SNR, the FIR stopband at "
    f"{est(3, 'output: stopband'):.1f} dB for {m(3, 'output: stopband')['theory']:.1f} dB.",
    "Constant mean and variance do not prove stationarity (variant 12), and a stationary signal need not be ergodic "
    "(variant 14): stationarity requires a time-invariant autocorrelation (spectrum), and only ergodicity allows one "
    "realization to replace the ensemble.",
    "The choice of the PSD estimator is a trade-off between variance and resolution: the periodogram resolves "
    f"{V15.loc['−3 dB width [Hz]', 'periodogram']:.2f} Hz but is noisy, Welch is smooth but "
    f"{V15.loc['−3 dB width [Hz]', V15.columns[1]]/V15.loc['−3 dB width [Hz]', 'periodogram']:.0f} times coarser, "
    f"and AR is very accurate for processes with few resonances but needs a high order (p = {P_OPT}) for a sinusoid "
    "in noise. The example code of the instructions needed four corrections (window loop, dB label, default "
    "detrending, `pburg` replaced by an own Burg implementation).",
], numbered=True)

rep.save(ROOT / "Report_Lab5.docx", ROOT / "Report_Lab5.pdf")
