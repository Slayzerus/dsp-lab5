# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Lab 5 – Random signal analysis · Power spectrum estimation
# ### Variant 7 in detail; all 15 variants computed
#
# | | |
# |---|---|
# | **Author** | Radosław Skrzypczyński — Informatyka II st., niestacjonarne, 1 sem., Gr. 2 |
# | **Course** | Digital Signal Processing — dr inż. Halyna Nahorniak (course materials: prof. dr hab. Vasyl Martsenyuk) |
# | **Repository** | https://github.com/Slayzerus/dsp-lab5 |
#
# **Task (instructions "9. Random Signal Analysis. 9. Power Spectrum Estimation", Student Task Variants).** Every
# variant contains one task on the statistical characteristics of a random signal (part a) and one task on power
# spectral density (PSD) estimation (part b).
#
# * **Variant 7:** *(a) generate a uniformly distributed noise signal and compare its characteristics to Gaussian
#   noise; (b) estimate and compare the PSDs of both signals using the periodogram.*
#
# **All 15 variants are computed as well** (Section 4), each with one figure, a table of estimates against the
# theoretical values and a short interpretation.
#
# **Contents.** 1 Theory · 2 Implementation and validation · 3 Variant 7 · 4 All variants · 5 Remarks on the example
# code of the instructions · 6 Interpretation · 7 Conclusions

# %%
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats
from scipy.linalg import toeplitz
from scipy.signal import chirp, firwin, freqz, get_window, lfilter, spectrogram
import scipy.signal as ss
from statsmodels.regression.linear_model import burg as sm_burg, yule_walker as sm_yule_walker
from IPython.display import display

print(f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
      f"statsmodels {statsmodels.__version__} | matplotlib {matplotlib.__version__} | pandas {pd.__version__}")

FIG_DIR, RES_DIR = Path("figures"), Path("results")
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)
pd.options.display.precision = 4
pd.options.display.width = 200
pd.options.display.max_colwidth = 90
pd.options.display.max_columns = 30

# %%
# Plot style: the same as in the other lab notebooks.
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
_fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": [f for f in ("Segoe UI", "DejaVu Sans") if f in _fonts] or ["sans-serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "legend.frameon": True, "legend.framealpha": 0.88, "legend.facecolor": "white", "legend.edgecolor": "none",
    "legend.fontsize": 8, "legend.labelcolor": INK2,
    "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "mathtext.fontset": "dejavusans", "figure.titlesize": 10.5, "figure.titleweight": "semibold",
})
# fixed colour per role (the same in every figure)
COL = {"gauss": "#2a78d6", "unif": "#eb6834", "unif_eq": "#1baf7a", "theory": INK, "welch": "#6a4ce2",
       "ar": "#d99a00", "yw": "#1baf7a", "periodogram": "#2a78d6", "filtered": "#eb6834", "band": "#2a78d6"}
SEQ = ["#2a78d6", "#eb6834", "#1baf7a", "#6a4ce2", "#d99a00", "#c2185b"]


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.show()
    plt.close(fig)


def stem(ax, x, y, color, label=None, ms=4.5, lw=1.0, base=0.0):
    """Thin stem plot with round markers."""
    ax.vlines(x, base, y, color=color, lw=lw, alpha=0.9)
    ax.plot(x, y, "o", color=color, ms=ms, label=label, zorder=3)


def db(p):
    return 10*np.log10(p)


def smooth(p, k):
    """Moving average over k frequency bins (display only)."""
    return np.convolve(p, np.ones(k)/k, mode="same")


def psd_axes(ax, title, xlim=(0, 500)):
    ax.set(xlim=xlim, xlabel="frequency / Hz", ylabel="PSD / dB re 1/Hz")
    ax.set_title(title, fontsize=8.5)


# %% [markdown]
# ## 1. Theory
#
# * **Random process.** A family of random variables {X[n]}; one recorded signal is a single *realization*. It is
#   described by statistics: the **mean** μ[n] = E{X[n]}, the **autocorrelation** R[n₁, n₂] = E{X[n₁]X[n₂]} and the
#   **autocovariance** C[n₁, n₂] = E{(X[n₁] − μ)(X[n₂] − μ)} = R − μ² (for a constant mean).
# * **Wide-sense stationarity:** the mean is constant and R depends only on the lag k = n₂ − n₁. Then R[0] = E{X²} is
#   the power, C[0] = σ² the variance and R[k] = C[k] + μ².
# * **Ergodicity:** time averages of one realization converge to the ensemble averages (mean-ergodic:
#   (1/N)Σx[n] → μ). Only then can statistics be estimated from a single recorded signal. For an i.i.d. sequence
#   the running mean has standard deviation σ/√n, so it stays within ±1.96σ/√n of μ with probability 95 %.
# * **Estimators used.** Mean x̄ = (1/N)Σx[n] (std σ/√N); variance s² (std ≈ σ²·√((κ + 2)/N), κ = excess
#   kurtosis: σ²√(2/N) for Gaussian, σ²√(0.8/N) for uniform data); autocorrelation r[k] = (1/N)Σx[n]x[n+k]
#   (biased, used by the instructions and for spectra) or 1/(N − k) (unbiased); autocovariance = the same on the
#   centred signal. For white noise the normalized autocovariance at k ≠ 0 lies within ±1.96/√N with 95 %
#   probability.
# * **Power spectral density.** Wiener–Khinchin: S(f) = Σₖ R[k]·e^(−j2πfk/fₛ)/fₛ (two-sided, unit²/Hz) — the PSD
#   and the autocorrelation are a Fourier pair. White noise with variance σ² has R[k] = σ²δ[k], hence a **flat
#   PSD σ²/fₛ (two-sided) or 2σ²/fₛ (one-sided, 0 < f < fₛ/2)**; with fₛ = 1000 Hz and σ² = 1 the one-sided level
#   is 0.002 /Hz = −27.0 dB. A linear filter H multiplies the PSD by |H(f)|².
# * **Periodogram:** P(f) = |Σx[n]w[n]e^(−j2πfn/fₛ)|²/(fₛΣw²), doubled for 0 < f < fₛ/2 (one-sided). It is
#   asymptotically unbiased but **not consistent**: for white noise every ordinate is distributed as S·χ²₂/2, i.e.
#   exponentially, so its standard deviation equals its mean for any N; a longer record only gives more (still
#   noisy) frequency bins.
# * **Welch's method:** the signal is cut into K overlapping segments (here Hann window, 50 % overlap), the
#   segment periodograms are averaged. The variance drops roughly as 1/K, the resolution (≈ fₛ/nperseg) gets
#   worse — the bias–variance trade-off.
# * **Parametric (AR) estimation:** x[n] + a₁x[n−1] + … + aₚx[n−p] = w[n] gives S(f) = σ_w²/(fₛ|A(e^(j2πf/fₛ))|²)
#   (× 2 one-sided). The coefficients are estimated from the autocorrelation (**Yule–Walker** equations
#   R·a = −r) or by the **Burg** method (minimizes forward and backward prediction errors, always stable). The
#   order is chosen e.g. by AIC = N·ln σ̂²ₚ + 2p.
# * **Uniform vs Gaussian noise.** U(−a, a) has mean 0, variance a²/3, bounded values |x| ≤ a, skewness 0 and
#   excess kurtosis −1.2 (Gaussian: 0). Two i.i.d. sequences with the same variance have the **same
#   autocorrelation σ²δ[k] and therefore the same PSD**: second-order statistics (and the spectrum) do not see
#   the amplitude distribution. U(−1, 1) of the instructions has σ² = 1/3, i.e. a PSD 10·log₁₀3 = 4.77 dB below
#   that of N(0, 1); U(−√3, √3) has σ² = 1 like N(0, 1). (Uniform noise is also the standard model of the
#   quantization error, U(−Δ/2, Δ/2) with variance Δ²/12, cf. Lab 4.)

# %% [markdown]
# ## 2. Implementation and validation
#
# All estimators are written explicitly (NumPy FFT) and compared with the library functions. The sampling frequency
# is fₛ = 1000 Hz as in the instructions. Every random signal is generated from its own seeded generator, so the
# notebook gives the same numbers on every run. Spectra are shown in dB (10·log₁₀ of the PSD in unit²/Hz).

# %%
FS = 1000.0          # sampling frequency [Hz], as in the instructions
N_PSD = 1024         # record length of the periodogram examples of the instructions
SEED = 2026


def rng_for(key):
    """Independent, reproducible generator for each part of the notebook."""
    return np.random.default_rng([SEED, key])


def acf(x, maxlag=None, biased=True, demean=False):
    """Sample autocorrelation r[k] = (1/N)·Σ x[n]x[n+k] (biased) or 1/(N−k) (unbiased), k = 0..maxlag (via FFT)."""
    x = np.asarray(x, float)
    if demean:
        x = x - x.mean()
    n = x.size
    maxlag = n - 1 if maxlag is None else min(maxlag, n - 1)
    nfft = 1 << int(np.ceil(np.log2(2*n - 1)))
    X = np.fft.rfft(x, nfft)
    r = np.fft.irfft(X*np.conj(X), nfft)[:maxlag + 1]
    k = np.arange(maxlag + 1)
    return r/n if biased else r/(n - k)


def acov(x, maxlag=None, biased=True):
    """Sample autocovariance: autocorrelation of the centred signal."""
    return acf(x, maxlag, biased, demean=True)


def acf_norm(x, maxlag):
    c = acov(x, maxlag)
    return c/c[0]


def periodogram_fft(x, fs=FS, window="boxcar", detrend=False):
    """One-sided periodogram P = |DFT(x·w)|²/(fs·Σw²), doubled except at DC and Nyquist (scipy convention)."""
    x = np.asarray(x, float)
    n = x.size
    if detrend:
        x = x - x.mean()
    if isinstance(window, str):
        w = np.ones(n) if window == "boxcar" else get_window(window, n)
    else:
        w = np.asarray(window, float)
    P = np.abs(np.fft.rfft(x*w))**2/(fs*np.sum(w**2))
    P[1:n//2 + n % 2] *= 2
    return np.fft.rfftfreq(n, 1/fs), P


def welch_psd(x, fs=FS, nperseg=256, noverlap=None, window="hann", detrend=False):
    """Welch: mean of the windowed periodograms of overlapping segments. Returns f, PSD, number of segments K."""
    noverlap = nperseg//2 if noverlap is None else noverlap
    step = nperseg - noverlap
    w = get_window(window, nperseg)
    segs = [periodogram_fft(x[s:s + nperseg], fs, w, detrend)[1] for s in range(0, len(x) - nperseg + 1, step)]
    return np.fft.rfftfreq(nperseg, 1/fs), np.mean(segs, axis=0), len(segs)


def ar_yule_walker(x, p):
    """Yule–Walker: solve Toeplitz(r[0..p−1])·a = −r[1..p] with the biased autocovariance."""
    r = acov(x, p)
    a = np.linalg.solve(toeplitz(r[:p]), -r[1:p + 1])
    return np.r_[1.0, a], r[0] + a @ r[1:p + 1]


def ar_burg(x, p):
    """Burg's method: reflection coefficients from forward/backward prediction errors (Levinson update)."""
    x = np.asarray(x, float) - np.mean(x)
    a, E = np.array([1.0]), x @ x/x.size
    f, b = x[1:].copy(), x[:-1].copy()
    for _ in range(p):
        k = -2.0*(f @ b)/(f @ f + b @ b)
        a = np.r_[a, 0.0]
        a = a + k*a[::-1]
        E *= 1 - k*k
        f, b = (f + k*b)[1:], (b + k*f)[:-1]
    return a, E


def ar_aic(x, pmax):
    """AIC(p) = N·ln σ̂²ₚ + 2p for p = 1..pmax from one Burg recursion (the error power after each stage)."""
    x = np.asarray(x, float) - np.mean(x)
    E, errs = x @ x/x.size, []
    f, b = x[1:].copy(), x[:-1].copy()
    for _ in range(pmax):
        k = -2.0*(f @ b)/(f @ f + b @ b)
        E *= 1 - k*k
        errs.append(E)
        f, b = (f + k*b)[1:], (b + k*f)[:-1]
    p = np.arange(1, pmax + 1)
    return p, x.size*np.log(np.array(errs)) + 2*p


def ar_psd(a, sigma2, f, fs=FS):
    """One-sided PSD of the AR model: 2σ²/(fs·|A(e^{j2πf/fs})|²)."""
    _, h = freqz([1.0], a, worN=f, fs=fs)
    return 2*sigma2/fs*np.abs(h)**2


def white_level(var):
    """One-sided PSD level of white noise with variance var."""
    return 2.0*var/FS


# %%
# Validation against NumPy / SciPy / statsmodels and two identities.
rv = rng_for(0)
val = {}
x = rv.normal(0, 1, 1000)
full = np.correlate(x, x, "full")[x.size - 1:]
val["acf biased vs np.correlate/N"] = np.max(np.abs(acf(x) - full/x.size))
val["acf unbiased vs np.correlate/(N−k)"] = np.max(np.abs(acf(x, biased=False) - full/(x.size - np.arange(x.size))))
for n in (1024, 1001):
    for win in ("boxcar", "hann"):
        xx = rv.normal(0, 1, n)
        val[f"periodogram N={n}, {win} vs scipy"] = np.max(np.abs(periodogram_fft(xx, window=win)[1]
                                                                  - ss.periodogram(xx, FS, window=win, detrend=False)[1]))
xx = rv.normal(0, 1, 5000)
for det, sdet in ((False, False), (True, "constant")):
    val[f"Welch nperseg=256, detrend={sdet} vs scipy"] = np.max(np.abs(welch_psd(xx, nperseg=256, detrend=det)[1]
                                                                     - ss.welch(xx, FS, nperseg=256, detrend=sdet)[1]))
f_, P_ = periodogram_fft(xx)
val["Parseval: Σ P·Δf − mean(x²)"] = abs(np.sum(P_)*FS/xx.size - np.mean(xx**2))
# Wiener–Khinchin: the DFT of the full biased autocorrelation equals the periodogram (zero-padded to 2N−1 points)
xw = rv.normal(0, 1, 512)
r = acf(xw)
r_sym = np.r_[r, r[:0:-1]]
val["Wiener–Khinchin: DFT(r_biased) − |X|²/N"] = np.max(np.abs(np.fft.fft(r_sym).real
                                                              - np.abs(np.fft.fft(xw, 2*xw.size - 1))**2/xw.size))
xa = lfilter([1.0], [1.0, -0.75, 0.5], rv.normal(0, 1, 6000))[500:]
a_b, e_b = ar_burg(xa, 8)
rho_b, s2_b = sm_burg(xa, 8)
val["Burg p=8: coefficients vs statsmodels.burg"] = np.max(np.abs(a_b[1:] + rho_b))
a_y, e_y = ar_yule_walker(xa, 2)
rho_y, sig_y = sm_yule_walker(xa, 2, method="mle", result_object=False)
val["Yule–Walker p=2: coefficients vs statsmodels"] = np.max(np.abs(a_y[1:] + rho_y))
val["Yule–Walker p=2: σ² vs statsmodels"] = abs(e_y - sig_y**2)
VAL = pd.Series(val, name="max |difference|")
display(VAL.to_frame())
assert (VAL < 1e-9).all(), VAL[VAL >= 1e-9]
print(f"Burg noise variance: own {e_b:.6f}, statsmodels {s2_b:.6f} (statsmodels normalizes the initial error "
      f"power differently; the coefficients are identical)")
VAL.to_csv(RES_DIR / "validation.csv", encoding="utf-8")
print("All own estimators agree with the library functions: OK")

# %% [markdown]
# ## 3. Variant 7 – uniform noise compared with Gaussian noise; periodogram of both
#
# *Generate a uniformly distributed noise signal and compare its characteristics to Gaussian noise. Estimate and
# compare the PSDs of both signals using periodogram.*
#
# Three signals of N = 10 000 samples (fₛ = 1000 Hz, 10 s) are compared:
#
# * **N(0, 1)** – Gaussian noise of the instructions (`np.random.normal(0, 1)`),
# * **U(−1, 1)** – uniform noise of the instructions (`np.random.uniform(-1, 1)`), variance 1/3,
# * **U(−√3, √3)** – uniform noise scaled to the same variance as N(0, 1), so that the shape of the distribution
#   can be compared without the difference in power.
#
# ### 3.1 Statistical characteristics

# %%
N7 = 10_000
r7 = rng_for(7)
SIG7 = {
    "N(0, 1)": r7.normal(0.0, 1.0, N7),
    "U(−1, 1)": r7.uniform(-1.0, 1.0, N7),
    "U(−√3, √3)": r7.uniform(-np.sqrt(3), np.sqrt(3), N7),
}
C7 = {"N(0, 1)": COL["gauss"], "U(−1, 1)": COL["unif"], "U(−√3, √3)": COL["unif_eq"]}
THEORY7 = {   # mean, variance, skewness, excess kurtosis, support
    "N(0, 1)": dict(mean=0.0, var=1.0, skew=0.0, kurt=0.0, lo=-np.inf, hi=np.inf,
                    dist=stats.norm(0, 1)),
    "U(−1, 1)": dict(mean=0.0, var=1/3, skew=0.0, kurt=-1.2, lo=-1.0, hi=1.0, dist=stats.uniform(-1, 2)),
    "U(−√3, √3)": dict(mean=0.0, var=1.0, skew=0.0, kurt=-1.2, lo=-np.sqrt(3), hi=np.sqrt(3),
                       dist=stats.uniform(-np.sqrt(3), 2*np.sqrt(3))),
}

rows = {}
for name, x in SIG7.items():
    th = THEORY7[name]
    s = np.sqrt(th["var"])
    rows[name] = {
        "mean": x.mean(), "mean (theory)": th["mean"], "±1.96σ/√N": 1.96*s/np.sqrt(N7),
        "variance": x.var(ddof=1), "variance (theory)": th["var"],
        "±1.96·sd(s²)": 1.96*th["var"]*np.sqrt((th["kurt"] + 2)/N7),
        "std": x.std(ddof=1), "skewness": stats.skew(x), "excess kurtosis": stats.kurtosis(x),
        "excess kurtosis (theory)": th["kurt"], "min": x.min(), "max": x.max(),
        "crest factor max|x|/σ": np.max(np.abs(x))/x.std(ddof=1),
        "KS p-value vs own distribution": stats.kstest(x, th["dist"].cdf).pvalue,
        "normality test p-value": stats.normaltest(x).pvalue,
    }
STAT7 = pd.DataFrame(rows)
display(STAT7)
STAT7.to_csv(RES_DIR / "v7_statistics.csv", encoding="utf-8")
for name, x in SIG7.items():
    th = THEORY7[name]
    assert abs(STAT7.loc["mean", name]) < STAT7.loc["±1.96σ/√N", name]*1.5
    assert abs(STAT7.loc["variance", name] - th["var"]) < STAT7.loc["±1.96·sd(s²)", name]*1.5
    assert abs(STAT7.loc["excess kurtosis", name] - th["kurt"]) < 0.15
assert STAT7.loc["normality test p-value", "N(0, 1)"] > 0.01 and STAT7.loc["normality test p-value", "U(−1, 1)"] < 1e-6


# %%
def pdf_curve(name, xs):
    return THEORY7[name]["dist"].pdf(xs)


fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.4), gridspec_kw=dict(height_ratios=[1, 1.15]))
n_show = 300
tt = np.arange(n_show)/FS*1000
for j, (name, x) in enumerate(SIG7.items()):
    ax = axs[0, j]
    th = THEORY7[name]
    ax.plot(tt, x[:n_show], color=C7[name], lw=0.8)
    s = np.sqrt(th["var"])
    for v, ls in ((s, "--"), (-s, "--")):
        ax.axhline(v, color=INK2, lw=0.8, ls=ls)
    if np.isfinite(th["hi"]):
        for v in (th["lo"], th["hi"]):
            ax.axhline(v, color=C7[name], lw=0.8, ls=":")
    ax.set(xlim=(0, tt[-1]), ylim=(-4, 4), xlabel="time / ms", ylabel="amplitude" if j == 0 else None)
    ax.set_title(f"{name}: first {n_show} samples (dashed ±σ)", fontsize=8.5)
    bx = axs[1, j]
    lim = 4.2
    bins = np.linspace(-lim, lim, 85)
    bx.hist(x, bins=bins, density=True, color=C7[name], alpha=0.45, edgecolor="white", lw=0.3, label="histogram")
    xs = np.linspace(-lim, lim, 1201)
    bx.plot(xs, pdf_curve(name, xs), color=INK, lw=1.2, label="theoretical PDF")
    if name != "N(0, 1)":
        bx.plot(xs, stats.norm(0, np.sqrt(th["var"])).pdf(xs), color=COL["gauss"], lw=1.0, ls="--",
                label="Gaussian, same σ²")
    bx.set(xlim=(-lim, lim), xlabel="amplitude", ylabel="probability density" if j == 0 else None)
    bx.set_title(f"σ² = {STAT7.loc['variance', name]:.3f}, kurtosis {STAT7.loc['excess kurtosis', name]:+.2f}, "
                 f"crest {STAT7.loc['crest factor max|x|/σ', name]:.2f}", fontsize=8.5)
    bx.legend(loc="upper right", fontsize=6.8)
fig.tight_layout()
save(fig, "fig01_v7_signals_histograms")

# %%
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
ax = axs[0]
pp = (np.arange(1, N7 + 1) - 0.5)/N7
qn = stats.norm.ppf(pp)
for name, x in SIG7.items():
    z = (np.sort(x) - x.mean())/x.std(ddof=1)
    ax.plot(qn, z, color=C7[name], lw=1.4, label=name)
ax.plot([-4, 4], [-4, 4], color=INK, lw=0.8, ls="--", label="y = x (Gaussian)")
ax.set(xlim=(-4, 4), ylim=(-4, 4), xlabel="standard normal quantile", ylabel="standardized sample quantile")
ax.set_title("Q–Q vs normal (both uniform curves coincide)", fontsize=8.5)
ax.legend(loc="upper left", fontsize=6.8)
ax = axs[1]
L7 = 40
band = 1.96/np.sqrt(N7)
ax.axhspan(-band, band, color=COL["band"], alpha=0.10, lw=0, label="±1.96/√N")
for j, (name, x) in enumerate(SIG7.items()):
    k = np.arange(L7 + 1) + (j - 1)*0.22
    stem(ax, k, acf_norm(x, L7), C7[name], name, ms=2.6, lw=0.8)
ax.set(xlim=(-0.8, L7 + 0.8), ylim=(-0.06, 1.05), xlabel="lag k", ylabel="normalized autocovariance ρ[k]")
ax.set_title("Autocovariance: δ[k] for all three", fontsize=8.5)
ax.legend(loc="upper right", fontsize=6.8)
ax = axs[2]
n_ax = np.arange(1, N7 + 1)
for name, x in SIG7.items():
    s = np.sqrt(THEORY7[name]["var"])
    ax.plot(n_ax, np.cumsum(x)/n_ax, color=C7[name], lw=1.0, label=name)
    ax.plot(n_ax, 1.96*s/np.sqrt(n_ax), color=C7[name], lw=0.7, ls="--")
    ax.plot(n_ax, -1.96*s/np.sqrt(n_ax), color=C7[name], lw=0.7, ls="--")
ax.axhline(0, color=INK, lw=0.8)
ax.set(xscale="log", xlim=(1, N7), ylim=(-1.2, 1.2), xlabel="number of samples n", ylabel="running mean")
ax.set_title("Running mean (dashed: ±1.96σ/√n)", fontsize=8.5)
ax.legend(loc="upper right", fontsize=6.8)
fig.tight_layout()
save(fig, "fig02_v7_qq_acf_running_mean")

RUN7 = {}
for name, x in SIG7.items():
    s = np.sqrt(THEORY7[name]["var"])
    rm = np.cumsum(x)/n_ax
    inside = np.abs(rm[9:]) <= 1.96*s/np.sqrt(n_ax[9:])
    rho = acf_norm(x, L7)[1:]
    RUN7[name] = {"running mean at n = N": rm[-1], "share of n ≥ 10 inside ±1.96σ/√n": inside.mean(),
                  "max |ρ[k]|, 1 ≤ k ≤ 40": np.max(np.abs(rho)), "share of |ρ[k]| < 1.96/√N": np.mean(np.abs(rho) < band)}
RUN7 = pd.DataFrame(RUN7)
display(RUN7)

# %% [markdown]
# ### 3.2 Stationarity: mean and variance in sliding windows
#
# Windows of 1000 samples with a step of 500 (as in the instructions, with the loop corrected so that the last
# window is included, see Section 5). The bands are the 95 % ranges of the window estimates for an i.i.d. signal.

# %%
W7, STEP7 = 1000, 500
starts7 = np.arange(0, N7 - W7 + 1, STEP7)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.0))
SW7 = {}
for name in ("N(0, 1)", "U(−√3, √3)"):
    x = SIG7[name]
    th = THEORY7[name]
    m = np.array([x[s:s + W7].mean() for s in starts7])
    v = np.array([x[s:s + W7].var(ddof=1) for s in starts7])
    c = starts7 + W7/2
    axs[0].plot(c, m, "o-", color=C7[name], ms=3.5, lw=1.0, label=name)
    axs[1].plot(c, v, "o-", color=C7[name], ms=3.5, lw=1.0, label=name)
    bv = 1.96*th["var"]*np.sqrt((th["kurt"] + 2)/W7)
    axs[1].axhspan(th["var"] - bv, th["var"] + bv, color=C7[name], alpha=0.10, lw=0)
    rr = rng_for(77)
    mc = rr.normal(0, 1, (4000, W7)) if name == "N(0, 1)" else rr.uniform(th["lo"], th["hi"], (4000, W7))
    SW7[name] = {"windows": len(starts7), "std of window means": m.std(ddof=1),
                 "theory σ/√W": np.sqrt(th["var"]/W7), "std of window variances": v.std(ddof=1),
                 "theory σ²√((κ+2)/W)": th["var"]*np.sqrt((th["kurt"] + 2)/W7),
                 "Monte Carlo (4000 windows): std of s²": mc.var(axis=1, ddof=1).std(ddof=1)}
bm = 1.96/np.sqrt(W7)
axs[0].axhspan(-bm, bm, color=COL["band"], alpha=0.10, lw=0, label="±1.96σ/√W")
axs[0].axhline(0, color=INK, lw=0.8)
axs[0].set(xlabel="window centre / sample", ylabel="window mean", ylim=(-0.2, 0.2))
axs[0].set_title(f"Mean in sliding windows (W = {W7}, step {STEP7}, {len(starts7)} windows)", fontsize=8.5)
axs[0].legend(loc="upper right", fontsize=6.8, ncols=3)
axs[1].axhline(1, color=INK, lw=0.8)
axs[1].set(xlabel="window centre / sample", ylabel="window variance", ylim=(0.75, 1.25))
axs[1].set_title("Variance in sliding windows (bands: ±1.96·sd(s²) for each distribution)", fontsize=8.5)
axs[1].legend(loc="upper right", fontsize=6.8)
fig.tight_layout()
save(fig, "fig03_v7_sliding_windows")
SW7 = pd.DataFrame(SW7)
display(SW7)

# %% [markdown]
# ### 3.3 PSD by the periodogram
#
# The periodogram of the instructions (N = 1024 samples, fₛ = 1000 Hz, rectangular window) is computed for one
# realization of each signal (left) and averaged over 500 independent realizations (right) to show its expected
# value. The theoretical one-sided level is 2σ²/fₛ.

# %%
M7 = 500
PER7 = {}
for j, name in enumerate(SIG7):
    rr = rng_for(70 + j)
    th = THEORY7[name]
    if name == "N(0, 1)":
        X = rr.normal(0, 1, (M7, N_PSD))
    else:
        X = rr.uniform(th["lo"], th["hi"], (M7, N_PSD))
    f7 = np.fft.rfftfreq(N_PSD, 1/FS)
    P = np.array([periodogram_fft(x)[1] for x in X])
    PER7[name] = P
inner = slice(1, -1)          # without DC and Nyquist (not doubled in the one-sided spectrum)

fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.3))
ax = axs[0]
for name, P in PER7.items():
    ax.plot(f7, db(P[0]), color=C7[name], lw=0.5, alpha=0.55)
    ax.plot(f7[inner], db(smooth(P[0], 33)[inner]), color=C7[name], lw=1.6, label=f"{name} (33-bin mean)")
for name in ("N(0, 1)", "U(−1, 1)"):
    lv = db(white_level(THEORY7[name]["var"]))
    ax.axhline(lv, color=INK, lw=0.9, ls="--")
    ax.text(503, lv, f"{lv:.1f} dB", fontsize=7, va="center", color=INK2)
psd_axes(ax, "One realization (N = 1024): periodogram and its 33-bin mean")
ax.set_ylim(-60, -15)
ax.legend(loc="lower left", fontsize=6.8, ncols=1)
ax = axs[1]
for name, P in PER7.items():
    ax.plot(f7[inner], db(P.mean(axis=0)[inner]), color=C7[name], lw=1.1, label=name)
for name in ("N(0, 1)", "U(−1, 1)"):
    lv = db(white_level(THEORY7[name]["var"]))
    ax.axhline(lv, color=INK, lw=0.9, ls="--")
ax.annotate("", xy=(250, db(white_level(1/3))), xytext=(250, db(white_level(1))),
            arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
ax.text(258, (db(white_level(1/3)) + db(white_level(1)))/2, "10·log₁₀3 = 4.77 dB", fontsize=7.5, va="center",
        color=INK2)
psd_axes(ax, f"Mean of {M7} periodograms: equal variance → identical PSD")
ax.set_ylim(-34, -24)
ax.legend(loc="lower left", fontsize=6.8, ncols=3)
fig.tight_layout()
save(fig, "fig04_v7_periodogram")

rows = {}
for name, P in PER7.items():
    th = THEORY7[name]
    lev = white_level(th["var"])
    one = P[0][inner]
    rows[name] = {"theory 2σ²/fs [1/Hz]": lev, "theory [dB]": db(lev),
                  "one realization: mean level [dB]": db(one.mean()),
                  "one realization: std/mean of ordinates": one.std()/one.mean(),
                  f"mean of {M7}: level [dB]": db(P[:, inner].mean()),
                  f"mean of {M7}: max deviation [dB]": np.max(np.abs(db(P[:, inner].mean(axis=0)) - db(lev))),
                  "Parseval Σ P·Δf (one realization)": P[0].sum()*FS/N_PSD}
PSD7 = pd.DataFrame(rows)
display(PSD7)
PSD7.to_csv(RES_DIR / "v7_psd_levels.csv", encoding="utf-8")
DIFF7 = PSD7.loc[f"mean of {M7}: level [dB]", "N(0, 1)"] - PSD7.loc[f"mean of {M7}: level [dB]", "U(−1, 1)"]
DIFF7_EQ = PSD7.loc[f"mean of {M7}: level [dB]", "N(0, 1)"] - PSD7.loc[f"mean of {M7}: level [dB]", "U(−√3, √3)"]
print(f"Level difference N(0,1) − U(−1,1): {DIFF7:.3f} dB (theory {10*np.log10(3):.3f} dB); "
      f"N(0,1) − U(−√3,√3): {DIFF7_EQ:+.3f} dB (theory 0)")
assert abs(DIFF7 - 10*np.log10(3)) < 0.1 and abs(DIFF7_EQ) < 0.1

# %% [markdown]
# ### 3.4 Variance of the periodogram: the same for both distributions, independent of N
#
# Left: all ordinates of the 500 periodograms divided by the theoretical level; for white noise they follow the
# exponential distribution Exp(1) (S·χ²₂/2) — for the uniform noise as well, because every DFT bin is a sum of many
# independent samples (central limit theorem). Right: the relative standard deviation of the ordinates for record
# lengths 256 … 16 384: the periodogram stays at ≈ 1 (not consistent), whereas Welch's method with 256-sample
# segments improves with N.

# %%
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.2))
ax = axs[0]
bins = np.linspace(0, 8, 65)
xs = np.linspace(0, 8, 400)
EXPFIT = {}
for name in ("N(0, 1)", "U(−√3, √3)"):
    z = (PER7[name][:, inner]/white_level(THEORY7[name]["var"])).ravel()
    ax.hist(z, bins=bins, density=True, histtype="step", color=C7[name], lw=1.4, label=name)
    EXPFIT[name] = {"mean": z.mean(), "std": z.std(), "KS p-value vs Exp(1)": stats.kstest(z[::7], "expon").pvalue}
ax.plot(xs, np.exp(-xs), color=INK, lw=1.0, ls="--", label="Exp(1) = χ²₂/2")
ax.set(yscale="log", xlim=(0, 8), ylim=(2e-4, 1.5), xlabel="periodogram ordinate / theoretical level",
       ylabel="probability density")
ax.set_title(f"Distribution of the ordinates ({M7} × 511 values)", fontsize=8.5)
ax.legend(loc="upper right", fontsize=6.8)
ax = axs[1]
NS = [256, 1024, 4096, 16384]
VR = []
for name in ("N(0, 1)", "U(−√3, √3)"):
    for n in NS:
        rr = rng_for(700 + n + (0 if name == "N(0, 1)" else 1))
        X = rr.normal(0, 1, (200, n)) if name == "N(0, 1)" else rr.uniform(-np.sqrt(3), np.sqrt(3), (200, n))
        Pp = np.array([periodogram_fft(x)[1][1:-1] for x in X])
        Pw = np.array([welch_psd(x, nperseg=256)[1][1:-1] for x in X])
        K = welch_psd(X[0], nperseg=256)[2]
        VR.append({"signal": name, "N": n, "periodogram std/mean": (Pp.std(axis=0)/Pp.mean(axis=0)).mean(),
                   "Welch-256 segments K": K, "Welch-256 std/mean": (Pw.std(axis=0)/Pw.mean(axis=0)).mean(),
                   "periodogram bin spacing [Hz]": FS/n})
VR = pd.DataFrame(VR)
for name, ls in (("N(0, 1)", "-"), ("U(−√3, √3)", "--")):
    d = VR[VR.signal == name]
    ax.plot(d.N, d["periodogram std/mean"], ls, marker="o", color=COL["periodogram"], ms=4, lw=1.2,
            label=f"periodogram, {name}")
    ax.plot(d.N, d["Welch-256 std/mean"], ls, marker="s", color=COL["welch"], ms=4, lw=1.2, label=f"Welch 256, {name}")
ax.set(xscale="log", yscale="log", xlabel="record length N", ylabel="std / mean of the PSD estimate",
       ylim=(0.05, 2))
ax.set_xticks(NS, [str(n) for n in NS])
ax.set_title("Periodogram is not consistent; Welch improves with N", fontsize=8.5)
ax.legend(loc="lower left", fontsize=6.6)
fig.tight_layout()
save(fig, "fig05_v7_periodogram_variance")
EXPFIT = pd.DataFrame(EXPFIT)
display(EXPFIT)
display(VR)
VR.to_csv(RES_DIR / "v7_periodogram_variance.csv", index=False, encoding="utf-8")
assert VR["periodogram std/mean"].between(0.9, 1.1).all()

# %% [markdown]
# **Interpretation of variant 7.**
#
# * **First-order statistics separate the two noises.** The Gaussian noise has a bell-shaped histogram, excess
#   kurtosis −0.04 (theory 0) and no bound: the largest of 10 000 samples is 4.04σ. The uniform noises are flat and
#   bounded to [−1, 1] and [−√3, √3]; their excess kurtosis is −1.185 and −1.197 (theory −1.2) and their crest factor
#   is √3 ≈ 1.73. The D'Agostino–Pearson test accepts normality for the Gaussian signal (p = 0.52) and rejects it for
#   both uniform signals (p ≈ 0). In the Q–Q plot the uniform samples leave the line y = x and saturate at ±√3
#   standard deviations; the two uniform curves coincide, because after standardisation they differ only by scale.
# * **Mean, variance, stationarity.** All three means lie within their 95 % intervals (−0.0086, −0.0083, −0.0048
#   against ±0.0196, ±0.0113, ±0.0196), and the variances 1.0015, 0.3314 and 1.0010 agree with 1, 1/3 and 1. The
#   running means converge to 0 like 1/√n, so the signals are mean-ergodic. In 19 sliding windows all variances and
#   37 of 38 means of N(0, 1) and U(−√3, √3) stay inside their 95 % bands. The one exception is a Gaussian window mean
#   of −0.104 (band ±0.062); one or two values outside are expected by chance, so there is no sign of
#   non-stationarity. One difference is worth noting: the variance of uniform
#   noise is estimated more precisely, because Var{s²} ≈ σ⁴(2 + κ)/W depends on the excess kurtosis κ. In
#   1000-sample windows the standard deviation of s² is 0.0283 for the uniform and 0.0444 for the Gaussian noise
#   (theory 0.0283 and 0.0447).
# * **Second-order statistics are the same.** The normalised autocovariance of all three signals is δ[k]: for
#   1 ≤ k ≤ 40 about 90 % of the values lie inside ±1.96/√N (nominal 95 %) and the largest is 0.037. The samples are
#   uncorrelated (white) whatever their distribution.
# * **PSD.** The periodograms averaged over 500 realizations are flat at 2σ²/fₛ: −26.990, −31.761 and −26.990 dB,
#   equal to the theory to 0.001 dB. U(−1, 1) lies 4.771 dB lower, exactly 10·log₁₀3, the ratio of the variances.
#   U(−√3, √3) has the same variance as N(0, 1) and gives the same PSD (difference −0.0003 dB). The PSD is the Fourier
#   transform of the autocorrelation, a second-order statistic. Two white noises with equal variance have the same
#   autocorrelation σ²δ[k] and therefore the same PSD, whatever their distribution. The distribution shows only in the
#   histogram, the kurtosis or the Q–Q plot.
# * **The periodogram is not a consistent estimator.** In one realization the ordinates scatter around the true level
#   with std/mean ≈ 1 (1.009, 1.008, 1.082). For both distributions they follow the exponential law (KS p = 0.93 and
#   0.65), because every DFT coefficient is a sum of many samples and is nearly Gaussian by the central limit theorem.
#   Increasing N from 256 to 16 384 only refines the frequency grid (3.9 → 0.06 Hz); std/mean stays at 0.99.
#   Averaging is what reduces the scatter: Welch with K = 7, 31 and 127 segments gives std/mean 0.385, 0.183 and
#   0.090, close to 1/√K.

# %% [markdown]
# ## 4. All variants
#
# The 15 variants of the instructions (Student Task Variants). fₛ = 1000 Hz everywhere. Each variant has one figure
# and one table with the estimates and, where they exist, the theoretical values. The summary of all variants is at
# the end of the section.

# %%
VARIANTS = {
    1: ("Generate a white Gaussian noise signal. Estimate its mean, variance, and check for ergodicity using a "
        "running mean.", "Estimate the PSD using the periodogram method and interpret the result."),
    2: ("Generate a binary random signal (0 or 1). Compute its histogram, mean, and autocorrelation.",
        "Estimate its PSD using Welch's method with different window sizes."),
    3: ("Simulate a colored noise signal by filtering white noise with a low-pass FIR filter. Analyze "
        "autocovariance.", "Estimate the PSD of both original and filtered signals and compare them."),
    4: ("Generate a random signal with non-stationary behavior (e.g., piecewise variance). Analyze its local mean "
        "and variance.", "Apply Welch's method in separate segments and compare PSDs over time."),
    5: ("Simulate a random walk signal (cumulative sum of noise). Plot and compute the autocorrelation.",
        "Estimate its PSD and explain the low-frequency content."),
    6: ("Compare the sample autocorrelation and autocovariance functions of white Gaussian noise.",
        "Estimate the PSD using FFT and compare it with the analytical PSD for white noise."),
    7: ("Generate a uniformly distributed noise signal and compare its characteristics to Gaussian noise.",
        "Estimate and compare the PSDs of both signals using periodogram."),
    8: ("Simulate a sinusoidal signal embedded in noise. Estimate its statistical properties.",
        "Use Welch's method to detect the sinusoidal frequency from the noisy signal."),
    9: ("Compute and visualize how variance and mean of a white noise signal evolve in sliding windows.",
        "Show how Welch's method reduces variance in PSD estimation across multiple trials."),
    10: ("Analyze the histogram and autocorrelation of Gaussian noise after passing through a moving average "
         "filter.", "Estimate and compare PSD before and after filtering using periodogram."),
    11: ("Generate an AR(2) process using predefined coefficients. Analyze the signal's autocorrelation.",
         "Estimate the PSD using parametric (AR) methods and compare with theoretical PSD."),
    12: ("Analyze whether a signal is stationary by comparing means/variances in multiple windows.",
         "Estimate PSD over time using a spectrogram or a time-varying Welch approach."),
    13: ("Simulate two random signals with different power levels. Analyze and compare their energy and standard "
         "deviation.", "Estimate and compare their PSDs using Welch with Hamming and Hann windows."),
    14: ("Generate an ergodic signal and a non-ergodic signal. Compare running means and ensemble means.",
         "Show how PSD estimation differs when using a single realization versus multiple ones."),
    15: ("Create a hybrid signal: sinusoid + noise + DC offset. Analyze its statistical properties.",
         "Use multiple PSD estimation techniques (periodogram, Welch, AR) and compare results."),
}
METRICS = []      # long table: variant, quantity, estimate, theory
SUMMARY = {}      # one row per variant


def metric(no, quantity, estimate, theory=np.nan, unit=""):
    METRICS.append({"variant": no, "quantity": quantity, "estimate": estimate, "theory": theory, "unit": unit})


def show_metrics(no):
    d = pd.DataFrame([m for m in METRICS if m["variant"] == no]).drop(columns="variant").set_index("quantity")
    display(d.style.format({"estimate": "{:.5g}", "theory": lambda v: "–" if pd.isna(v) else f"{v:.5g}"}))


def task_header(no):
    a, b = VARIANTS[no]
    print(f"Variant {no}\n  (a) {a}\n  (b) {b}")


# %% [markdown]
# ### 4.1 Variant 1 – white Gaussian noise: mean, variance, ergodicity; periodogram

# %%
def variant_1():
    no, N = 1, 10_000
    x = rng_for(no).normal(0.0, 1.0, N)
    n = np.arange(1, N + 1)
    run = np.cumsum(x)/n
    env = 1.96/np.sqrt(n)
    f, P = periodogram_fft(x[:N_PSD])
    lev = white_level(1.0)
    Pin = P[1:-1]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1.05, 1, 1.25]))
    ax = axs[0]
    ax.plot(np.arange(400)/FS*1000, x[:400], color=COL["gauss"], lw=0.7)
    ax.axhline(x.mean(), color=INK, lw=1.0)
    for v in (1, -1):
        ax.axhline(v*x.std(ddof=1), color=INK2, lw=0.8, ls="--")
    ax.set(xlim=(0, 400), xlabel="time / ms", ylabel="amplitude")
    ax.set_title(f"x̄ = {x.mean():+.4f}, s² = {x.var(ddof=1):.4f}", fontsize=8.5)
    ax = axs[1]
    ax.plot(n, run, color=COL["gauss"], lw=1.0, label="running mean")
    ax.fill_between(n, -env, env, color=COL["band"], alpha=0.12, lw=0, label="±1.96/√n")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(xscale="log", xlim=(1, N), ylim=(-1.0, 1.0), xlabel="number of samples n", ylabel="running mean")
    ax.set_title("Ergodicity check: running mean → 0", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[2]
    ax.plot(f, db(P), color=COL["periodogram"], lw=0.5, alpha=0.6, label="periodogram (N = 1024)")
    ax.plot(f[1:-1], db(smooth(P, 33)[1:-1]), color=INK2, lw=1.4, label="33-bin mean")
    ax.axhline(db(lev), color=INK, lw=1.0, ls="--", label=f"theory 2σ²/fₛ = {db(lev):.1f} dB")
    psd_axes(ax, "Periodogram: flat on average, very noisy")
    ax.set_ylim(-60, -15)
    ax.legend(loc="lower left", fontsize=6.8)
    fig.tight_layout()
    save(fig, "fig06_variant_01")
    inside = np.mean(np.abs(run[9:]) <= env[9:])
    metric(no, "mean", x.mean(), 0.0)
    metric(no, "variance", x.var(ddof=1), 1.0)
    metric(no, "running mean at n = 10 000", run[-1], 0.0)
    metric(no, "share of running mean (n ≥ 10) inside ±1.96/√n", inside, 0.95)
    metric(no, "periodogram: mean level", db(Pin.mean()), db(lev), "dB")
    metric(no, "periodogram: std/mean of the ordinates", Pin.std()/Pin.mean(), 1.0)
    metric(no, "periodogram: Σ P·Δf (= power)", P.sum()*FS/N_PSD, 1.0)
    SUMMARY[no] = {"signal": "white Gaussian noise N(0, 1)",
                   "statistics (a)": f"x̄ = {x.mean():+.4f}, s² = {x.var(ddof=1):.4f}; running mean inside "
                                     f"±1.96/√n for {inside:.0%} of n → mean-ergodic",
                   "PSD (b)": f"periodogram flat, mean {db(Pin.mean()):.2f} dB (theory {db(lev):.2f} dB), "
                              f"std/mean of ordinates {Pin.std()/Pin.mean():.2f} (theory 1)"}
    assert abs(x.mean()) < 0.03 and abs(x.var(ddof=1) - 1) < 0.04 and abs(db(Pin.mean()) - db(lev)) < 0.6


task_header(1)
variant_1()
show_metrics(1)

# %% [markdown]
# **Interpretation.** The sample mean x̄ = −0.0121 lies inside ±1.96/√N = ±0.0196, and s² = 1.0041 lies inside
# 1 ± 0.028, so both estimates agree with N(0, 1). The running mean stays within the ±1.96/√n envelope for all n ≥ 10
# and converges to 0 like 1/√n. The time average of one realization approaches the ensemble mean, i.e. the noise is
# mean-ergodic. The periodogram of 1024 samples is flat. Its mean level −26.81 dB is 0.18 dB above
# 2σ²/fₛ = −26.99 dB because this particular record has power 1.04 (Parseval: Σ P·Δf = 1.040). The ordinates
# scatter with std/mean = 1.02: the standard deviation of the periodogram is as large as its mean, so a single
# periodogram looks noisy even for perfectly white noise.

# %% [markdown]
# ### 4.2 Variant 2 – binary random signal 0/1: histogram, mean, autocorrelation; Welch with different window sizes

# %%
def variant_2():
    no, N = 2, 10_000
    x = rng_for(no).integers(0, 2, N).astype(float)
    p1 = x.mean()
    R = acf(x, 20, biased=False)
    R_th = np.r_[0.5, np.full(20, 0.25)]
    lev = white_level(0.25)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[0.75, 1, 1.4]))
    ax = axs[0]
    ax.bar([0, 1], [1 - p1, p1], width=0.5, color=COL["gauss"], alpha=0.7)
    ax.axhline(0.5, color=INK, lw=0.8, ls="--")
    for v, p in ((0, 1 - p1), (1, p1)):
        ax.text(v, p + 0.02, f"{p:.4f}", ha="center", fontsize=7.5, color=INK2)
    ax.set(xticks=[0, 1], ylim=(0, 0.65), xlabel="value", ylabel="relative frequency")
    ax.set_title(f"Histogram; mean = {p1:.4f}", fontsize=8.5)
    ax = axs[1]
    k = np.arange(21)
    stem(ax, k, R, COL["gauss"], "sample R[k] (unbiased)", ms=3.5)
    ax.plot(k, R_th, "_", color=INK, ms=12, mew=1.5, label="theory: 0.5 at k = 0, 0.25 = μ² else")
    ax.set(xlim=(-0.8, 20.8), ylim=(0, 0.6), xlabel="lag k", ylabel="autocorrelation R[k]")
    ax.set_title("Autocorrelation = μ² + σ²δ[k]", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[2]
    WEL = {}
    for j, nps in enumerate((64, 256, 1024)):
        f, P, K = welch_psd(x, nperseg=nps)
        WEL[nps] = (f, P, K)
        ax.plot(f, db(P), color=SEQ[j], lw=0.9 if nps < 1024 else 0.6, label=f"nperseg = {nps} (K = {K})")
        ax.plot(f[0], db(P[0]), "o", color=SEQ[j], ms=4)
    ax.axhline(db(lev), color=INK, lw=1.0, ls="--", label=f"theory 2σ²/fₛ = {db(lev):.1f} dB")
    psd_axes(ax, "Welch (Hann, 50 %): flat part + DC line of μ² (dots)")
    ax.set_ylim(-45, -5)
    ax.legend(loc="upper right", fontsize=6.8)
    fig.tight_layout()
    save(fig, "fig07_variant_02")
    metric(no, "P(x = 1)", p1, 0.5)
    metric(no, "mean", p1, 0.5)
    metric(no, "variance", x.var(ddof=1), 0.25)
    metric(no, "R[0] = E{x²}", R[0], 0.5)
    metric(no, "mean of R[k], k = 1..20", R[1:].mean(), 0.25)
    rows = []
    for nps, (f, P, K) in WEL.items():
        flat = P[(f >= 20) & (f <= 480)]
        dc_th = 0.25*(2*nps/3)/FS + 0.25/FS          # μ²(Σw)²/(fs Σw²) + noise at DC, periodic Hann
        metric(no, f"Welch {nps}: flat level", db(flat.mean()), db(lev), "dB")
        metric(no, f"Welch {nps}: std/mean of the flat part", flat.std()/flat.mean(), np.nan)
        metric(no, f"Welch {nps}: DC bin", db(P[0]), db(dc_th), "dB")
        rows.append(f"{nps}: std/mean {flat.std()/flat.mean():.2f}, Δf = {FS/nps:.1f} Hz")
    SUMMARY[no] = {"signal": "binary 0/1, p = 0.5",
                   "statistics (a)": f"P(1) = {p1:.4f}, mean {p1:.4f}, R[0] = {R[0]:.4f} (0.5), "
                                     f"R[k≥1] ≈ {R[1:].mean():.4f} (μ² = 0.25)",
                   "PSD (b)": f"flat level ≈ {db(lev):.1f} dB + DC line μ²; larger windows: finer resolution, "
                              f"more variance ({'; '.join(rows)})"}
    assert abs(p1 - 0.5) < 0.02 and abs(R[0] - 0.5) < 0.02 and abs(R[1:].mean() - 0.25) < 0.01


task_header(2)
variant_2()
show_metrics(2)

# %% [markdown]
# **Interpretation.** The 0/1 signal has P(1) = 0.4936, mean 0.4936 and variance 0.2500 (p(1 − p) = 0.25). Its
# autocorrelation is R[0] = E{x²} = P(1) = 0.4936 and R[k] ≈ 0.244 = x̄² for k ≥ 1. The samples are independent, but
# the non-zero mean adds the constant μ² to the autocorrelation; the autocovariance has the δ shape of white noise.
# In the PSD the constant becomes a line at f = 0, on top of the flat level 2p(1 − p)/fₛ = −33.0 dB (measured
# −33.0 dB for all three window lengths). The window length sets the usual trade-off between resolution and variance:
#
# * nperseg = 64, 256 and 1024 give resolution Δf = 15.6, 3.9 and 1.0 Hz;
# * they average K = 311, 77 and 18 segments, so the std/mean of the flat part grows from 0.065 to 0.12 and 0.25.
#
# The DC bin rises by 6 dB for every fourfold increase of nperseg: −19.7, −13.8 and −7.9 dB, against the theoretical
# −19.6, −13.7 and −7.7 dB. The cause is that the line keeps its power μ² while its bin, fₛ/nperseg wide, becomes
# narrower. The line is visible only with `detrend=False`; scipy's default removes it (Section 5).

# %% [markdown]
# ### 4.3 Variant 3 – coloured noise (low-pass FIR): autocovariance; PSD before and after filtering

# %%
def variant_3():
    no, N, taps, fc = 3, 20_000, 51, 100.0
    h = firwin(taps, fc, fs=FS)                       # Hamming-window design, cut-off 100 Hz
    w = rng_for(no).normal(0.0, 1.0, N + taps - 1)
    y = lfilter(h, 1.0, w)[taps - 1:]                 # steady state only
    x = w[taps - 1:]
    L = 80
    c_th = np.zeros(L + 1)
    c_full = np.correlate(h, h, "full")[taps - 1:]
    c_th[:min(L + 1, taps)] = c_full[:L + 1]
    cx, cy = acov(x, L), acov(y, L)
    f, Px, _ = welch_psd(x, nperseg=1024)
    _, Py, K = welch_psd(y, nperseg=1024)
    _, H = freqz(h, 1, worN=f, fs=FS)
    Sx, Sy = np.full_like(f, white_level(1.0)), white_level(1.0)*np.abs(H)**2
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1, 1.05, 1.25]))
    ax = axs[0]
    tt = np.arange(200)/FS*1000
    ax.plot(tt, x[:200], color=MUTED, lw=0.7, label="white input")
    ax.plot(tt, y[:200], color=COL["filtered"], lw=1.3, label="low-pass output")
    ax.set(xlim=(0, 200), xlabel="time / ms", ylabel="amplitude")
    ax.set_title(f"FIR: {taps} taps, fc = {fc:.0f} Hz (Hamming)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8, ncols=2)
    ax = axs[1]
    k = np.arange(L + 1)
    ax.plot(k, cx, "o", color=MUTED, ms=2.5, label="white input")
    ax.plot(k, cy, "o", color=COL["filtered"], ms=2.8, label="filtered (sample)")
    ax.plot(k, c_th, color=INK, lw=1.0, label="theory σ²Σh[n]h[n+k]")
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set(xlim=(-1, L), xlabel="lag k", ylabel="autocovariance C[k]")
    ax.set_title("Autocovariance: δ[k] → wide main lobe", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[2]
    ax.plot(f, db(Px), color=MUTED, lw=0.8, label="white input (Welch)")
    ax.plot(f, db(Py), color=COL["filtered"], lw=1.0, label="filtered (Welch)")
    ax.plot(f, db(Sx), color=INK, lw=0.9, ls="--", label="theory 2σ²/fₛ")
    ax.plot(f, db(Sy + 1e-30), color=INK, lw=0.9, ls=":", label="theory 2σ²|H(f)|²/fₛ")
    psd_axes(ax, f"Welch (nperseg 1024, K = {K}) vs theory")
    ax.set_ylim(-110, -15)
    ax.legend(loc="lower left", fontsize=6.6)
    fig.tight_layout()
    save(fig, "fig08_variant_03")
    pb, sb = (f > 0) & (f <= 70), (f >= 150) & (f <= 500)
    zero, zero_hat = np.argmax(c_th[1:] <= 0) + 1, np.argmax(cy[1:] <= 0) + 1
    metric(no, "variance of the output", y.var(ddof=1), np.sum(h**2))
    metric(no, "C_y[1]/C_y[0] (lag-1 correlation)", cy[1]/cy[0], c_th[1]/c_th[0])
    metric(no, "max |C_y[k] − theory|, k ≤ 80", np.max(np.abs(cy - c_th)), 0.0)
    metric(no, "first zero crossing of C_y", zero_hat, zero, "lags")
    metric(no, "input: mean Welch level", db(Px[1:-1].mean()), db(white_level(1.0)), "dB")
    metric(no, "output: passband 0–70 Hz mean level", db(Py[pb].mean()), db(Sy[pb].mean()), "dB")
    metric(no, "output: stopband 150–500 Hz mean level", db(Py[sb].mean()), db(Sy[sb].mean()), "dB")
    metric(no, "output/input power ratio", y.var()/x.var(), np.sum(h**2))
    SUMMARY[no] = {"signal": f"white N(0, 1) → FIR low-pass {taps} taps, 100 Hz",
                   "statistics (a)": f"autocovariance spreads to |k| < {taps} (σ²Σh[n]h[n+k]); "
                                     f"var {y.var(ddof=1):.4f} = Σh² {np.sum(h**2):.4f}",
                   "PSD (b)": f"input flat {db(Px[1:-1].mean()):.1f} dB; output = input·|H|²: passband "
                              f"{db(Py[pb].mean()):.1f} dB, stopband {db(Py[sb].mean()):.1f} dB "
                              f"(theory {db(Sy[sb].mean()):.1f} dB)"}
    assert abs(y.var(ddof=1) - np.sum(h**2)) < 0.02 and np.max(np.abs(cy - c_th)) < 0.02


task_header(3)
variant_3()
show_metrics(3)

# %% [markdown]
# **Interpretation.** The low-pass FIR filter (51 taps, Hamming design, cut-off 100 Hz) turns white noise into
# coloured noise. Its output autocovariance is σ²Σh[n]h[n+k], a sinc-like function instead of a single spike:
#
# * it extends over |k| < 51 (the filter length) and first crosses zero at lag 6 (theory 6);
# * the measured values agree with the formula within 0.0063 for k ≤ 80, and the lag-1 correlation is 0.945
#   (theory 0.943).
#
# The output variance 0.187 is the fraction Σh² = 0.184 of the input power, roughly the passband share 2·100/1000 of
# the spectrum. In the frequency domain the same relation reads S_y(f) = |H(f)|²·S_x(f). The output PSD keeps the
# input level in the passband (−26.8 dB vs −27.0 dB) and drops 68 dB in the stopband (−95.4 dB, theory −95.5 dB). A
# narrow spectrum corresponds to a wide autocorrelation and vice versa (Wiener–Khinchin).

# %% [markdown]
# ### 4.4 Variant 4 – non-stationary signal (piecewise variance): local mean and variance; Welch per segment

# %%
def variant_4():
    no, L = 4, 5000
    sig = np.array([0.5, 2.0, 1.0, 3.0])
    rr = rng_for(no)
    x = np.concatenate([rr.normal(0.0, s, L) for s in sig])
    N = x.size
    true_var = np.repeat(sig**2, L)
    W, step = 500, 250
    st = np.arange(0, N - W + 1, step)
    lm = np.array([x[s:s + W].mean() for s in st])
    lv = np.array([x[s:s + W].var(ddof=1) for s in st])
    tv = np.array([true_var[s:s + W].mean() for s in st])
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.2]))
    ax = axs[0]
    t = np.arange(N)/FS
    ax.plot(t, x, color=MUTED, lw=0.3)
    ax.plot(t, 2*np.sqrt(true_var), color=INK, lw=0.9, ls="--", label="±2σ (true)")
    ax.plot(t, -2*np.sqrt(true_var), color=INK, lw=0.9, ls="--")
    for i in range(4):
        ax.axvspan(i*L/FS, (i + 1)*L/FS, color=SEQ[i], alpha=0.07, lw=0)
    ax.set(xlim=(0, N/FS), xlabel="time / s", ylabel="amplitude")
    ax.set_title("σ = 0.5, 2, 1, 3 in four 5-s segments", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.8)
    ax = axs[1]
    c = (st + W/2)/FS
    ax.plot(c, lv, "o-", color=COL["unif"], ms=2.5, lw=0.9, label="local variance (W = 500)")
    ax.plot(c, tv, color=INK, lw=1.0, ls="--", label="true variance")
    ax.plot(c, lm, "o-", color=COL["gauss"], ms=2.5, lw=0.9, label="local mean")
    ax.set(xlabel="window centre / s", ylabel="local mean / variance", ylim=(-1, 11))
    ax.set_title("Mean constant (0), variance jumps", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.8)
    ax = axs[2]
    dev = []
    for i, s in enumerate(sig):
        f, P, K = welch_psd(x[i*L:(i + 1)*L], nperseg=512)
        dev.append(abs(db(P[1:-1].mean()) - db(white_level(s**2))))
        ax.plot(f, db(P), color=SEQ[i], lw=0.9, label=f"segment {i + 1}: σ = {s:g}")
        ax.axhline(db(white_level(s**2)), color=SEQ[i], lw=0.8, ls="--")
        metric(no, f"segment {i + 1}: Welch mean level", db(P[1:-1].mean()), db(white_level(s**2)), "dB")
        metric(no, f"segment {i + 1}: variance", x[i*L:(i + 1)*L].var(ddof=1), s**2)
    f, Pall, _ = welch_psd(x, nperseg=512)
    ax.plot(f, db(Pall), color=INK, lw=1.2, label="whole record (misleading)")
    metric(no, "whole record: Welch mean level", db(Pall[1:-1].mean()), db(white_level(np.mean(sig**2))), "dB")
    psd_axes(ax, "Welch per segment (nperseg 512, K = 18)")
    ax.set_ylim(-42, -5)
    ax.legend(loc="upper right", fontsize=6.4, ncols=2)
    fig.tight_layout()
    save(fig, "fig09_variant_04")
    in_m = np.mean(np.abs(lm) <= 1.96*np.sqrt(tv/W))
    pure = np.isin(tv, sig**2)
    metric(no, "share of local means inside ±1.96σ/√W", in_m, 0.95)
    metric(no, "max |local variance − true| / true (windows inside a segment)",
           np.max(np.abs(lv - tv)[pure]/tv[pure]), np.nan)
    lev_all = db(Pall[1:-1].mean())
    SUMMARY[no] = {"signal": "Gaussian, σ = 0.5 / 2 / 1 / 3 in four 5-s segments",
                   "statistics (a)": f"local mean ≈ 0 ({in_m:.0%} of the windows inside ±1.96σ/√W); local "
                                     "variance follows the steps 0.25 / 4 / 1 / 9 → not stationary",
                   "PSD (b)": "Welch per segment: flat levels " + " / ".join(f"{db(white_level(s**2)):.1f}" for s in sig)
                              + f" dB (2σ²/fₛ), estimated within {max(dev):.2f} dB; one Welch over the whole record gives only "
                                f"the average level ({lev_all:.1f} dB)"}


task_header(4)
variant_4()
show_metrics(4)

# %% [markdown]
# **Interpretation.** The four segments have σ = 0.5, 2, 1 and 3 (5 s each).
#
# * **Local mean (W = 500).** It stays near 0 everywhere: 89 % of the 79 half-overlapping windows lie inside
#   ±1.96σ/√W (nominal 95 %). Neighbouring windows share half of their samples, so this share fluctuates strongly.
# * **Local variance.** It follows the steps 0.25 → 4 → 1 → 9, within 17 % for windows inside one segment.
# * **Conclusion.** The mean is constant but the variance is not, so the signal is not stationary.
# * **Welch per segment.** The estimates are flat at −33.0, −20.9, −26.9 and −17.3 dB, within 0.11 dB of 2σ²/fₛ
#   (−33.0, −21.0, −27.0 and −17.4 dB).
# * **Welch over the whole record.** It gives −21.45 dB, the time-averaged power 2·mean(σ²)/fₛ = −21.47 dB. That
#   level describes none of the segments and hides the change completely.
#
# The PSD of a non-stationary signal must therefore be estimated locally, per segment or with a spectrogram.

# %% [markdown]
# ### 4.5 Variant 5 – random walk: autocorrelation; PSD and the low-frequency content

# %%
def variant_5():
    no, N, M = 5, 10_000, 200
    rr = rng_for(no)
    X = np.cumsum(rr.normal(0.0, 1.0, (M, N)), axis=1)
    x = X[0]
    n = np.arange(1, N + 1)
    L = 3000
    rho_rw = acf_norm(x, L)
    rho_wn = acf_norm(np.diff(np.r_[0, x]), L)
    f, P, K = welch_psd(x, nperseg=2048, detrend=True)
    Pm = np.mean([welch_psd(xx, nperseg=2048, detrend=True)[1] for xx in X[:50]], axis=0)
    S_th = np.r_[np.nan, 2.0/(FS*4*np.sin(np.pi*f[1:]/FS)**2)]
    fit = (f >= 2) & (f <= 200)
    slope = np.polyfit(np.log10(f[fit]), np.log10(Pm[fit]), 1)[0]
    slope1 = np.polyfit(np.log10(f[fit]), np.log10(P[fit]), 1)[0]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1.05, 1, 1.2]))
    ax = axs[0]
    for i in range(8):
        ax.plot(n/FS, X[i], lw=0.8, color=SEQ[i % len(SEQ)], alpha=0.85)
    ax.fill_between(n/FS, -1.96*np.sqrt(n), 1.96*np.sqrt(n), color=COL["band"], alpha=0.10, lw=0,
                    label="±1.96√n (ensemble)")
    ax.set(xlim=(0, N/FS), xlabel="time / s", ylabel="position x[n]")
    ax.set_title("8 realizations: Var{x[n]} = nσ² grows", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.8)
    ax = axs[1]
    k = np.arange(L + 1)
    ax.plot(k, rho_rw, color=COL["unif"], lw=1.4, label="random walk (sample)")
    ax.plot(k, rho_wn, color=COL["gauss"], lw=0.8, label="its white increments")
    ax.plot(k, np.sqrt((N/2)/(N/2 + k)), color=INK, lw=0.9, ls="--",
            label="ensemble ρ(x[n], x[n+k]) at n = N/2")
    ax.set(xlim=(0, L), ylim=(-0.4, 1.05), xlabel="lag k", ylabel="normalized autocorrelation")
    ax.set_title("Autocorrelation decays very slowly", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=6.6)
    ax = axs[2]
    ax.loglog(f[1:], P[1:], color=COL["unif"], lw=0.6, alpha=0.6, label=f"Welch, one realization (K = {K})")
    ax.loglog(f[1:], Pm[1:], color=COL["unif"], lw=1.4, label="mean of 50 realizations")
    ax.loglog(f[1:], S_th[1:], color=INK, lw=0.9, ls="--", label="2σ²/(fₛ·4 sin²(πf/fₛ))")
    ax.set(xlim=(f[1], 500), xlabel="frequency / Hz", ylabel="PSD / 1/Hz")
    ax.set_title(f"PSD ∝ 1/f²: fitted slope {slope:.2f} (−20 dB/decade)", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=6.6)
    fig.tight_layout()
    save(fig, "fig10_variant_05")
    metric(no, "ensemble Var{x[N]} / N", X[:, -1].var(ddof=1)/N, 1.0)
    metric(no, "ensemble mean of x[N]", X[:, -1].mean(), 0.0)
    metric(no, "sample ρ[100]", rho_rw[100], np.nan)
    metric(no, "sample ρ[1000]", rho_rw[1000], np.nan)
    metric(no, "PSD slope 2–200 Hz (mean of 50)", slope, -2.0, "decades/decade")
    metric(no, "PSD slope 2–200 Hz (one realization)", slope1, -2.0, "decades/decade")
    metric(no, "P(5 Hz)/P(100 Hz) (mean of 50)", np.interp(5, f, Pm)/np.interp(100, f, Pm),
           (np.sin(np.pi*100/FS)/np.sin(np.pi*5/FS))**2)
    SUMMARY[no] = {"signal": "random walk x[n] = Σ w[i], w ~ N(0, 1)",
                   "statistics (a)": f"Var{{x[n]}} = nσ² (ensemble Var x[N]/N = {X[:, -1].var(ddof=1)/N:.2f}); "
                                     f"sample ρ[100] = {rho_rw[100]:.2f}, ρ[1000] = {rho_rw[1000]:.2f} → "
                                     "non-stationary, extremely correlated",
                   "PSD (b)": f"PSD ∝ 1/f² (slope {slope:.2f}): the integrator 1/(1 − z⁻¹) has its pole at f = 0, "
                              "most power is at the lowest frequencies"}
    assert abs(slope + 2) < 0.1 and abs(X[:, -1].var(ddof=1)/N - 1) < 0.3


task_header(5)
variant_5()
show_metrics(5)

# %% [markdown]
# **Interpretation.** The random walk is the cumulative sum of white noise. Its mean is 0, but its variance grows
# linearly, Var{x[n]} = nσ², so it is not stationary. Over 200 realizations Var{x[N]}/N = 1.15; the standard error
# of this estimate is about 0.10. Neighbouring values differ by one small step, so the sample autocorrelation decays
# very slowly: ρ[100] = 0.88 and ρ[1000] = 0.13, where white noise would give ≈ 0.
#
# The walk is the output of the integrator 1/(1 − z⁻¹), whose pole lies at z = 1 (f = 0). Its PSD is
# 2σ²/(fₛ·4 sin²(πf/fₛ)) ∝ 1/f², which matches the estimates:
#
# * the fitted slope is −1.96 decades per decade (−1.93 from one realization, theory −2), i.e. about −20 dB per decade;
# * the ratio P(5 Hz)/P(100 Hz) is 401 (theory 387).
#
# Almost all the power lies at the lowest frequencies; this is the slow wandering visible in the time plot ("brown"
# noise).

# %% [markdown]
# ### 4.6 Variant 6 – sample autocorrelation vs autocovariance of white noise; FFT PSD vs analytical PSD

# %%
def variant_6():
    no, N = 6, 10_000
    x = rng_for(no).normal(0.0, 1.0, N)
    L = 20
    R0, C0 = acf(x, L), acov(x, L)
    y = x + 1.0                                     # the same noise with mean μ = 1
    R1, C1 = acf(y, L), acov(y, L)
    xs = x[:N_PSD]
    X = np.fft.fftshift(np.fft.fft(xs))
    f2 = np.fft.fftshift(np.fft.fftfreq(N_PSD, 1/FS))
    P2 = np.abs(X)**2/(N_PSD*FS)                    # two-sided PSD from the FFT
    S2 = 1.0/FS
    r = acf(xs)
    wk = np.max(np.abs(np.fft.fft(np.r_[r, r[:0:-1]]).real - np.abs(np.fft.fft(xs, 2*N_PSD - 1))**2/N_PSD))
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    k = np.arange(L + 1)
    for ax, R, C, mu in ((axs[0], R0, C0, 0), (axs[1], R1, C1, 1)):
        stem(ax, k - 0.15, R, COL["gauss"], "autocorrelation R[k]", ms=3.2)
        stem(ax, k + 0.15, C, COL["unif"], "autocovariance C[k]", ms=3.2)
        ax.axhline(mu**2, color=INK, lw=0.8, ls="--", label=f"μ² = {mu}")
        ax.set(xlim=(-0.8, L + 0.8), ylim=(-0.1, 2.15 if mu else 1.1), xlabel="lag k",
               ylabel="R[k], C[k]" if mu == 0 else None)
        ax.set_title(f"WGN with μ = {mu}: R[k] = C[k] + μ²", fontsize=8.5)
        ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[2]
    ax.plot(f2, db(P2), color=COL["periodogram"], lw=0.5, alpha=0.6, label="|FFT|²/(N·fₛ), N = 1024")
    ax.plot(f2, db(smooth(P2, 33)), color=INK2, lw=1.4, label="33-bin mean")
    ax.axhline(db(S2), color=INK, lw=1.0, ls="--", label=f"analytical σ²/fₛ = {db(S2):.1f} dB")
    ax.set(xlim=(-500, 500), ylim=(-62, -18), xlabel="frequency / Hz", ylabel="PSD / dB re 1/Hz")
    ax.set_title("Two-sided PSD from the FFT", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=6.6)
    fig.tight_layout()
    save(fig, "fig11_variant_06")
    metric(no, "μ = 0: R[0]", R0[0], 1.0)
    metric(no, "μ = 0: C[0]", C0[0], 1.0)
    metric(no, "μ = 0: max |R[k] − C[k]|", np.max(np.abs(R0 - C0)), x.mean()**2)
    metric(no, "μ = 0: max |C[k]|, k ≥ 1", np.max(np.abs(C0[1:])), 1.96/np.sqrt(N))
    metric(no, "μ = 1: mean of R[k] − C[k]", np.mean(R1 - C1), 1.0)
    metric(no, "μ = 1: max |C_y[k] − C_x[k]|", np.max(np.abs(C1 - C0)), 0.0)
    metric(no, "FFT PSD: mean level (two-sided)", db(P2.mean()), db(S2), "dB")
    metric(no, "FFT PSD: std/mean", P2.std()/P2.mean(), 1.0)
    metric(no, "Wiener–Khinchin: max |DFT(R) − |X|²/N|", wk, 0.0)
    SUMMARY[no] = {"signal": "white Gaussian noise N(0, 1) (and the same noise + 1)",
                   "statistics (a)": f"μ = 0: R and C differ only by x̄² ≈ {x.mean()**2:.1e}; μ = 1: R[k] = C[k] + 1, "
                                     "C unchanged — autocovariance removes the mean",
                   "PSD (b)": f"FFT PSD flat at {db(P2.mean()):.2f} dB vs σ²/fₛ = {db(S2):.2f} dB (two-sided); "
                              f"DFT of the biased R equals |X|²/N (max diff {wk:.0e})"}
    assert abs(db(P2.mean()) - db(S2)) < 0.6 and wk < 1e-8


task_header(6)
variant_6()
show_metrics(6)

# %% [markdown]
# **Interpretation.**
#
# * **Zero mean.** For zero-mean white noise the autocorrelation and the autocovariance are practically identical:
#   R[0] = 0.9905 and C[0] = 0.9904, and at every lag they differ by x̄² ≈ 8·10⁻⁵. Away from lag 0 both stay within
#   ±0.018, inside ±1.96/√N = ±0.0196, so the samples are uncorrelated.
# * **Mean μ = 1.** The autocovariance does not change at all (difference 9·10⁻¹⁸), while R[k] = C[k] + x̄² shifts by
#   1.017. The autocorrelation contains the mean; the autocovariance removes it.
# * **FFT PSD.** The two-sided PSD |X|²/(N·fₛ) is flat at −29.90 dB, against the analytical σ²/fₛ = −30.00 dB, with
#   exponential scatter (std/mean = 1.02).
# * **Wiener–Khinchin.** The DFT of the biased autocorrelation equals |X|²/N to 5·10⁻¹⁵, a numerical check of the
#   relation.

# %% [markdown]
# ### 4.7 Variant 7 – uniform vs Gaussian noise; periodogram (summary of Section 3)

# %%
def variant_7():
    no = 7
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1.05, 1, 1.25]))
    ax = axs[0]
    bins = np.linspace(-3.6, 3.6, 61)
    for name in SIG7:
        ax.hist(SIG7[name], bins=bins, density=True, histtype="step", lw=1.4, color=C7[name], label=name)
    ax.set(xlim=(-3.6, 3.6), xlabel="amplitude", ylabel="probability density")
    ax.set_title("Histograms: bell vs flat, bounded", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[1]
    for j, name in enumerate(SIG7):
        kk = np.arange(21) + (j - 1)*0.22
        stem(ax, kk, acf_norm(SIG7[name], 20), C7[name], name, ms=2.6, lw=0.8)
    ax.axhspan(-1.96/np.sqrt(N7), 1.96/np.sqrt(N7), color=COL["band"], alpha=0.10, lw=0)
    ax.set(xlim=(-0.8, 20.8), ylim=(-0.06, 1.05), xlabel="lag k", ylabel="normalized autocovariance")
    ax.set_title("All white: ρ[k] = δ[k]", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[2]
    for name, P in PER7.items():
        ax.plot(f7[inner], db(P.mean(axis=0)[inner]), color=C7[name], lw=1.0, label=f"{name}, mean of {M7}")
    for name in ("N(0, 1)", "U(−1, 1)"):
        ax.axhline(db(white_level(THEORY7[name]["var"])), color=INK, lw=0.9, ls="--")
    psd_axes(ax, "Periodogram: 4.77 dB apart; equal σ² → equal")
    ax.set_ylim(-34, -24)
    ax.legend(loc="center right", fontsize=6.6)
    fig.tight_layout()
    save(fig, "fig12_variant_07")
    for name in SIG7:
        metric(no, f"{name}: variance", STAT7.loc["variance", name], THEORY7[name]["var"])
        metric(no, f"{name}: excess kurtosis", STAT7.loc["excess kurtosis", name], THEORY7[name]["kurt"])
        metric(no, f"{name}: periodogram level (mean of {M7})", PSD7.loc[f"mean of {M7}: level [dB]", name],
               db(white_level(THEORY7[name]["var"])), "dB")
    metric(no, "level difference N(0,1) − U(−1,1)", DIFF7, 10*np.log10(3), "dB")
    metric(no, "level difference N(0,1) − U(−√3,√3)", DIFF7_EQ, 0.0, "dB")
    SUMMARY[no] = {"signal": "U(−1, 1), U(−√3, √3) vs N(0, 1)",
                   "statistics (a)": f"same mean 0, ρ[k] = δ[k]; uniform: bounded, kurtosis "
                                     f"{STAT7.loc['excess kurtosis', 'U(−1, 1)']:+.2f} (−1.2) vs "
                                     f"{STAT7.loc['excess kurtosis', 'N(0, 1)']:+.2f}, crest factor "
                                     f"{STAT7.loc['crest factor max|x|/σ', 'U(−1, 1)']:.2f} vs "
                                     f"{STAT7.loc['crest factor max|x|/σ', 'N(0, 1)']:.2f}",
                   "PSD (b)": f"both flat; U(−1, 1) is {DIFF7:.2f} dB lower (σ² = 1/3); with equal σ² the PSDs "
                              f"coincide (difference {abs(DIFF7_EQ):.4f} dB) — the PSD does not see the distribution"}


task_header(7)
variant_7()
show_metrics(7)

# %% [markdown]
# ### 4.8 Variant 8 – sinusoid in noise: statistical properties; frequency detection with Welch

# %%
def detect_peak(f, P):
    """Peak frequency with parabolic interpolation of the dB spectrum around the largest bin."""
    i = int(np.argmax(P[1:-1])) + 1
    y0, y1, y2 = db(P[i - 1:i + 2])
    d = 0.5*(y0 - y2)/(y0 - 2*y1 + y2)
    return f[i] + d*(f[1] - f[0])


def variant_8():
    no, N, A, f0, sigma, nps = 8, 10_000, 1.0, 123.4, 2.0, 1024
    rr = rng_for(no)
    t = np.arange(N)/FS
    s = A*np.sin(2*np.pi*f0*t)
    x = s + rr.normal(0.0, sigma, N)
    f, P, K = welch_psd(x, nperseg=nps)
    fhat = detect_peak(f, P)
    rho = acf_norm(x, 40)
    sigmas = [1, 2, 4, 6, 8, 12, 16]
    det = []
    for sg in sigmas:
        ok = 0
        for _ in range(100):
            xx = s + rr.normal(0.0, sg, N)
            ok += abs(detect_peak(*welch_psd(xx, nperseg=nps)[:2]) - f0) < FS/nps
        det.append(ok/100)
    snr = 10*np.log10(A**2/2/np.array(sigmas, float)**2)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1.05, 1.3, 1]))
    ax = axs[0]
    tt = t[:100]*1000
    ax.plot(tt, x[:100], color=MUTED, lw=0.8, label="noisy signal")
    ax.plot(tt, s[:100], color=COL["unif"], lw=1.6, label=f"sine {f0} Hz, A = {A:g}")
    ax.set(xlim=(0, 100), xlabel="time / ms", ylabel="amplitude")
    ax.set_title(f"SNR per sample A²/(2σ²) = {10*np.log10(A**2/2/sigma**2):.1f} dB", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8, ncols=2)
    ax = axs[1]
    ax.plot(f, db(P), color=COL["welch"], lw=1.0, label=f"Welch, nperseg {nps} (K = {K})")
    ax.axhline(db(white_level(sigma**2)), color=INK, lw=0.9, ls="--", label="noise level 2σ²/fₛ")
    ax.axvline(f0, color=COL["unif"], lw=0.8, ls=":")
    ax.annotate(f"detected {fhat:.2f} Hz\n(true {f0} Hz)", xy=(fhat, db(P.max())), xytext=(200, db(P.max()) - 3),
                fontsize=7.5, color=INK2, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    psd_axes(ax, "Welch PSD: the sine stands out of the noise")
    ax.legend(loc="lower right", fontsize=6.8)
    ax = axs[2]
    ax.plot(snr, det, "o-", color=COL["welch"], ms=4)
    ax.axvline(10*np.log10(A**2/2/sigma**2), color=MUTED, lw=0.8, ls=":")
    ax.set(xlabel="SNR per sample / dB", ylabel="detection rate", ylim=(-0.03, 1.03))
    ax.set_title("Detection |f̂ − f₀| < fₛ/nperseg (100 trials)", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig13_variant_08")
    kurt_th = (-3*A**4/8)/(A**2/2 + sigma**2)**2
    metric(no, "mean", x.mean(), 0.0)
    metric(no, "variance", x.var(ddof=1), A**2/2 + sigma**2)
    metric(no, "excess kurtosis", stats.kurtosis(x), kurt_th)
    metric(no, "ρ[k] amplitude of the cosine term", np.max(np.abs(rho[5:])), (A**2/2)/(A**2/2 + sigma**2))
    metric(no, "detected frequency", fhat, f0, "Hz")
    metric(no, "frequency error", fhat - f0, 0.0, "Hz")
    metric(no, "peak above the noise level", db(P.max()) - db(white_level(sigma**2)), np.nan, "dB")
    for sg, sn, d in zip(sigmas, snr, det):
        metric(no, f"detection rate, σ = {sg} (SNR {sn:.1f} dB)", d, np.nan)
    SUMMARY[no] = {"signal": f"sin(2π·{f0}·t) + N(0, {sigma:g}²)",
                   "statistics (a)": f"mean {x.mean():+.3f}, variance {x.var(ddof=1):.3f} (A²/2 + σ² = 4.5); "
                                     f"the histogram looks Gaussian, the autocorrelation contains a cosine",
                   "PSD (b)": f"Welch detects {fhat:.2f} Hz (true {f0} Hz, error {fhat - f0:+.2f} Hz) at "
                              f"{10*np.log10(A**2/2/sigma**2):.1f} dB SNR; detection fails below ≈ "
                              f"{snr[np.argmax(np.array(det) < 0.5)]:.0f} dB"}
    assert abs(fhat - f0) < FS/nps


task_header(8)
variant_8()
show_metrics(8)

# %% [markdown]
# **Interpretation.** A sine of amplitude 1 at 123.4 Hz is buried in noise with σ = 2, an SNR per sample of −9.0 dB.
#
# * **Statistics.** They barely notice the sine. The variance is 4.536 (A²/2 + σ² = 4.5) and the excess kurtosis
#   +0.011 (theory −0.019), so the histogram looks Gaussian.
# * **Autocorrelation.** It contains a small cosine at the period of the sine, of relative amplitude 0.105 (theory
#   (A²/2)/(A²/2 + σ²) = 0.111).
# * **Welch PSD (nperseg 1024, K = 18).** The noise power spreads over 500 Hz, while the sine power falls into a few
#   bins. The peak therefore stands 15.3 dB above the noise floor. It is detected at 123.39 Hz (error −0.01 Hz with a
#   bin spacing of 0.98 Hz, thanks to parabolic interpolation).
#
# Detection over 100 trials:
#
# | SNR per sample | −18.6 dB or more | −21.1 dB | −24.6 dB | −27.1 dB |
# |---|---|---|---|---|
# | sine found | every time | 99 % | 47 % | 18 % |
#
# Spectral estimation thus detects periodic components far below the noise level that is visible in the time domain.

# %% [markdown]
# ### 4.9 Variant 9 – mean and variance in sliding windows; variance reduction by Welch over many trials

# %%
def variant_9():
    no, N, W, step = 9, 10_000, 250, 50
    rr = rng_for(no)
    x = rr.normal(0.0, 1.0, N)
    st = np.arange(0, N - W + 1, step)
    m = np.array([x[s:s + W].mean() for s in st])
    v = np.array([x[s:s + W].var(ddof=1) for s in st])
    bm, bv = 1.96/np.sqrt(W), 1.96*np.sqrt(2/W)
    trials, n = 300, 8192
    X = rr.normal(0.0, 1.0, (trials, n))
    est = {"periodogram": (np.array([periodogram_fft(xx)[1][1:-1] for xx in X]), 1, FS/n)}
    for nps in (4096, 2048, 1024, 512, 256, 128):
        Ps = np.array([welch_psd(xx, nperseg=nps)[1][1:-1] for xx in X])
        est[f"Welch {nps}"] = (Ps, welch_psd(X[0], nperseg=nps)[2], FS/nps)
    nv = {k: ((P.var(axis=0)/P.mean(axis=0)**2).mean(), K, df) for k, (P, K, df) in est.items()}
    Ks = np.array([v_[1] for v_ in nv.values()])
    NV = np.array([v_[0] for v_ in nv.values()])
    slope = np.polyfit(np.log10(Ks[1:]), np.log10(NV[1:]), 1)[0]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1]))
    ax = axs[0]
    c = (st + W/2)/FS
    ax.plot(c, v, color=COL["unif"], lw=0.9, label="window variance")
    ax.axhspan(1 - bv, 1 + bv, color=COL["unif"], alpha=0.10, lw=0)
    ax.plot(c, m, color=COL["gauss"], lw=0.9, label="window mean")
    ax.axhspan(-bm, bm, color=COL["gauss"], alpha=0.10, lw=0)
    ax.set(xlim=(0, N/FS), ylim=(-0.5, 1.6), xlabel="window centre / s", ylabel="mean / variance")
    ax.set_title(f"W = {W}, step {step}: estimates fluctuate inside the 95 % bands", fontsize=8.5)
    ax.legend(loc="center right", fontsize=6.8)
    ax = axs[1]
    fp = np.fft.rfftfreq(n, 1/FS)[1:-1]
    fw = np.fft.rfftfreq(256, 1/FS)[1:-1]
    for i in range(12):                                     # all periodograms first, Welch drawn on top
        ax.plot(fp, db(est["periodogram"][0][i]), color=COL["periodogram"], lw=0.3, alpha=0.25)
    for i in range(12):
        ax.plot(fw, db(est["Welch 256"][0][i]), color=COL["welch"], lw=0.7, alpha=0.85, zorder=3)
    ax.plot([], [], color=COL["periodogram"], label="periodogram, 12 trials")
    ax.plot([], [], color=COL["welch"], label="Welch 256 (K = 63), 12 trials")
    ax.axhline(db(white_level(1)), color=INK, lw=0.9, ls="--")
    psd_axes(ax, "12 independent trials of each estimator")
    ax.set_ylim(-55, -15)
    ax.legend(loc="lower left", fontsize=6.8)
    ax = axs[2]
    ax.loglog(Ks, NV, "o", color=COL["welch"], ms=5, label="measured (300 trials)")
    kk = np.array([1, 200])
    ax.loglog(kk, 1/kk, color=INK, lw=0.9, ls="--", label="1/K")
    for (name, (val, K, df)) in nv.items():
        ax.annotate(f"Δf {df:.2g} Hz", (K, val), textcoords="offset points", xytext=(4, 3), fontsize=6.3, color=INK2)
    ax.set(xlabel="number of averaged segments K", ylabel="var / mean² of the estimate")
    ax.set_title(f"Variance $\\propto K^{{{slope:.2f}}}$, resolution worsens", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=6.8)
    fig.tight_layout()
    save(fig, "fig14_variant_09")
    metric(no, "share of window means inside ±1.96/√W", np.mean(np.abs(m) <= bm), 0.95)
    metric(no, "share of window variances inside 1 ± 1.96√(2/W)", np.mean(np.abs(v - 1) <= bv), 0.95)
    metric(no, "std of window means", m.std(ddof=1), 1/np.sqrt(W))
    metric(no, "std of window variances", v.std(ddof=1), np.sqrt(2/W))
    for name, (val, K, df) in nv.items():
        metric(no, f"{name}: var/mean² (K = {K}, Δf = {df:.3g} Hz)", val, 1/K)
    metric(no, "fitted exponent of K (Welch)", slope, -1.0)
    SUMMARY[no] = {"signal": "white Gaussian noise, windows of 250 samples",
                   "statistics (a)": f"window means/variances fluctuate around 0/1 with std {m.std(ddof=1):.3f}/"
                                     f"{v.std(ddof=1):.3f} (theory {1/np.sqrt(W):.3f}/{np.sqrt(2/W):.3f}); "
                                     f"{np.mean(np.abs(m) <= bm):.0%} / {np.mean(np.abs(v - 1) <= bv):.0%} inside the 95 % bands",
                   "PSD (b)": f"over 300 trials var/mean² = {NV[0]:.2f} for the periodogram, falls as K^({slope:.2f}) "
                              f"for Welch (K = 127: {NV[-1]:.3f}) at the cost of resolution"}
    assert abs(NV[0] - 1) < 0.1 and abs(slope + 1) < 0.15


task_header(9)
variant_9()
show_metrics(9)

# %% [markdown]
# **Interpretation.**
#
# * **Sliding windows (W = 250, step 50).** For white noise the window means and variances fluctuate only by chance.
#   Their standard deviations 0.065 and 0.088 agree with 1/√W = 0.063 and √(2/W) = 0.089, and 95 % and 93 % of the
#   windows lie inside the 95 % bands. The signal passes the stationarity check.
# * **Periodogram over 300 independent trials.** var/mean² = 0.995 (theory 1).
# * **Welch with K = 3 … 127 segments.** The ratio falls to 0.345 … 0.0083, close to 1/K (0.333 … 0.0079); the fitted
#   exponent is −0.996. The ratio stays slightly above 1/K because half-overlapping Hann segments are not quite
#   independent.
# * **Price: resolution.** Δf = fₛ/nperseg grows from 0.12 Hz to 7.8 Hz. For a flat spectrum this costs nothing, but
#   narrow spectral features would be smeared (variant 15).

# %% [markdown]
# ### 4.10 Variant 10 – Gaussian noise through a moving-average filter: histogram, autocorrelation; periodogram

# %%
def variant_10():
    no, N, M = 10, 20_000, 10
    w = rng_for(no).normal(0.0, 1.0, N + M - 1)
    y = lfilter(np.ones(M)/M, 1.0, w)[M - 1:]
    x = w[M - 1:]
    L = 20
    k = np.arange(L + 1)
    rho_th = np.clip(1 - k/M, 0, None)
    n = 4096
    f, Px = periodogram_fft(x[:n])
    _, Py = periodogram_fft(y[:n])
    _, H = freqz(np.ones(M)/M, 1, worN=f, fs=FS)
    Sy = white_level(1.0)*np.abs(H)**2
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    ax = axs[0]
    bins = np.linspace(-4, 4, 81)
    xs = np.linspace(-4, 4, 400)
    ax.hist(x, bins=bins, density=True, color=MUTED, alpha=0.45, label="input")
    ax.hist(y, bins=bins, density=True, color=COL["filtered"], alpha=0.55, label=f"MA({M}) output")
    ax.plot(xs, stats.norm.pdf(xs), color=INK, lw=0.9)
    ax.plot(xs, stats.norm(0, np.sqrt(1/M)).pdf(xs), color=INK, lw=0.9, ls="--", label="N(0, 1/M)")
    ax.set(xlim=(-4, 4), xlabel="amplitude", ylabel="probability density")
    ax.set_title("Still Gaussian, σ² reduced to 1/M", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.8)
    ax = axs[1]
    stem(ax, k, acf_norm(y, L), COL["filtered"], "output (sample)", ms=3.2)
    ax.plot(k, rho_th, color=INK, lw=0.9, label="theory 1 − |k|/M")
    ax.set(xlim=(-0.8, L + 0.8), ylim=(-0.08, 1.05), xlabel="lag k", ylabel="normalized autocorrelation")
    ax.set_title("Triangular autocorrelation (|k| < M)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[2]
    ax.plot(f, db(Px), color=MUTED, lw=0.4, alpha=0.6, label="input periodogram")
    ax.plot(f, db(Py), color=COL["filtered"], lw=0.4, alpha=0.6, label="output periodogram")
    ax.plot(f[1:-1], db(smooth(Py, 17)[1:-1]), color=COL["filtered"], lw=1.4, label="output, 17-bin mean")
    ax.plot(f, db(np.full_like(f, white_level(1.0))), color=INK, lw=0.9, ls="--", label="theory input")
    ax.plot(f, db(Sy + 1e-30), color=INK, lw=0.9, ls=":", label="theory |H|²·2σ²/fₛ")
    psd_axes(ax, f"Output PSD = |H|²·input: nulls every fₛ/M = {FS/M:.0f} Hz")
    ax.set_ylim(-105, -15)
    ax.legend(loc="lower left", fontsize=6.3, ncols=2)
    fig.tight_layout()
    save(fig, "fig15_variant_10")
    lowb = (f > 0) & (f <= 20)
    sl = (f >= 140) & (f <= 160)
    metric(no, "output variance", y.var(ddof=1), 1/M)
    metric(no, "output excess kurtosis", stats.kurtosis(y), 0.0)
    metric(no, "ρ_y[1]", acf_norm(y, 1)[1], 1 - 1/M)
    metric(no, "ρ_y[5]", acf_norm(y, 5)[5], 1 - 5/M)
    metric(no, "max |ρ_y[k]|, k ≥ M", np.max(np.abs(acf_norm(y, L)[M:])), 0.0)
    metric(no, "periodogram ratio out/in, 0–20 Hz", Py[lowb].mean()/Px[lowb].mean(), np.mean(np.abs(H[lowb])**2))
    metric(no, "output level at the first sidelobe 140–160 Hz", db(Py[sl].mean()), db(Sy[sl].mean()), "dB")
    SUMMARY[no] = {"signal": f"N(0, 1) → moving average of M = {M}",
                   "statistics (a)": f"output still Gaussian (kurtosis {stats.kurtosis(y):+.3f}), variance "
                                     f"{y.var(ddof=1):.4f} = 1/M; autocorrelation triangular, zero for |k| ≥ M",
                   "PSD (b)": f"output = input·|sin(πfM/fₛ)/(M sin(πf/fₛ))|²: low-pass with zeros at 100, 200, … Hz, "
                              f"first sidelobe {db(Sy[sl].mean()) - db(white_level(1)):.0f} dB"}
    assert abs(y.var(ddof=1) - 1/M) < 0.01


task_header(10)
variant_10()
show_metrics(10)

# %% [markdown]
# **Interpretation.** The moving average of M = 10 samples is a linear filter, so Gaussian input gives Gaussian
# output: the excess kurtosis is 0.08 and the histogram follows N(0, 1/M).
#
# * **Variance.** Averaging reduces it to σ²/M: 0.0973 (theory 0.1).
# * **Autocorrelation.** Averaging also correlates neighbouring samples. Two outputs k samples apart share M − |k| of
#   their M inputs, so ρ[k] = 1 − |k|/M is triangular (ρ[1] = 0.897, ρ[5] = 0.498) and vanishes for |k| ≥ M
#   (|ρ| ≤ 0.011).
# * **PSD.** The output PSD is the input level times |H(f)|² = |sin(πfM/fₛ)/(M sin(πf/fₛ))|², the Dirichlet kernel.
#   It passes low frequencies (out/in = 0.954 in 0–20 Hz, theory 0.958) and has zeros at multiples of
#   fₛ/M = 100 Hz. Its first sidelobe is only 13 dB below the input level (−40.2 dB, theory −40.3 dB).
#
# The moving average is a simple but poor low-pass filter; the FIR design of variant 3 has a 68 dB stopband.

# %% [markdown]
# ### 4.11 Variant 11 – AR(2) process: autocorrelation; parametric (AR) PSD vs theoretical PSD
#
# The AR(2) coefficients of the instructions (Listing 6): a = [1, −0.75, 0.5], i.e.
# x[n] = 0.75·x[n−1] − 0.5·x[n−2] + w[n], w ~ N(0, 1).

# %%
def variant_11():
    no, N, burn = 11, 10_000, 1000
    a = np.array([1.0, -0.75, 0.5])
    w = rng_for(no).normal(0.0, 1.0, N + burn)
    x = lfilter([1.0], a, w)[burn:]
    poles = np.roots(a)
    h = lfilter([1.0], a, np.r_[1.0, np.zeros(400)])
    L = 30
    r_th = np.array([h[:h.size - k] @ h[k:] for k in range(L + 1)])
    r_hat = acov(x, L)
    f = np.linspace(0, FS/2, 1001)
    S_th = ar_psd(a, 1.0, f)
    a_yw, s_yw = ar_yule_walker(x, 2)
    a_b2, s_b2 = ar_burg(x, 2)
    a_b8, s_b8 = ar_burg(x, 8)
    rho_sm, s_sm = sm_burg(x, 2)
    fw, Pw, K = welch_psd(x, nperseg=512)
    ps, aic = ar_aic(x, 12)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1, 1.35, 0.9]))
    ax = axs[0]
    k = np.arange(L + 1)
    stem(ax, k, r_hat, COL["gauss"], "sample (biased)", ms=3.2)
    ax.plot(k, r_th, color=INK, lw=0.9, label="theory σ²Σh[n]h[n+k]")
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set(xlim=(-0.8, L + 0.8), xlabel="lag k", ylabel="autocorrelation R[k]")
    ax.set_title(f"Damped oscillation: poles |p| = {abs(poles[0]):.3f}, ±{np.degrees(abs(np.angle(poles[0]))):.1f}°",
                 fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[1]
    ax.plot(fw, db(Pw), color=MUTED, lw=0.9, label=f"Welch 512 (K = {K})")
    ax.plot(f, db(S_th), color=INK, lw=2.4, alpha=0.35, label="theoretical PSD")
    ax.plot(f, db(ar_psd(a_yw, s_yw, f)), color=COL["yw"], lw=1.1, label="Yule–Walker, p = 2")
    ax.plot(f, db(ar_psd(a_b2, s_b2, f)), color=COL["ar"], lw=1.1, ls="--", label="Burg, p = 2")
    ax.plot(f, db(ar_psd(a_b8, s_b8, f)), color=COL["welch"], lw=0.9, ls=":", label="Burg, p = 8 (instructions)")
    psd_axes(ax, "AR spectra vs theoretical PSD")
    ax.legend(loc="lower left", fontsize=6.6, ncols=2)
    ax = axs[2]
    ax.plot(ps, aic - aic.min(), "o-", color=COL["ar"], ms=4)
    ax.set(xlabel="model order p", ylabel="AIC − min AIC", yscale="symlog")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title(f"AIC (Burg): minimum at p = {ps[np.argmin(aic)]}", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig16_variant_11")
    fpk_th = f[np.argmax(S_th)]
    fpk_b = f[np.argmax(ar_psd(a_b2, s_b2, f))]
    metric(no, "a₁ Yule–Walker", a_yw[1], a[1])
    metric(no, "a₂ Yule–Walker", a_yw[2], a[2])
    metric(no, "a₁ Burg", a_b2[1], a[1])
    metric(no, "a₂ Burg", a_b2[2], a[2])
    metric(no, "σ_w² Burg", s_b2, 1.0)
    metric(no, "Burg vs statsmodels.burg: max |Δa|", np.max(np.abs(a_b2[1:] + rho_sm)), 0.0)
    metric(no, "R[0] (variance)", r_hat[0], r_th[0])
    metric(no, "R[1]/R[0]", r_hat[1]/r_hat[0], r_th[1]/r_th[0])
    metric(no, "peak frequency of the PSD (Burg p = 2)", fpk_b, fpk_th, "Hz")
    metric(no, "peak level (Burg p = 2)", db(ar_psd(a_b2, s_b2, f).max()), db(S_th.max()), "dB")
    for nm, aa, s2 in (("Yule–Walker p = 2", a_yw, s_yw), ("Burg p = 2", a_b2, s_b2), ("Burg p = 8", a_b8, s_b8)):
        metric(no, f"max |PSD error| {nm}", np.max(np.abs(db(ar_psd(aa, s2, f)) - db(S_th))), 0.0, "dB")
    metric(no, "max |PSD error| Welch 512", np.max(np.abs(db(Pw[1:-1]) - db(ar_psd(a, 1.0, fw[1:-1])))), 0.0, "dB")
    metric(no, "order chosen by AIC", ps[np.argmin(aic)], 2)
    SUMMARY[no] = {"signal": "AR(2): x[n] = 0.75x[n−1] − 0.5x[n−2] + w[n]",
                   "statistics (a)": f"poles {abs(poles[0]):.3f}·e^(±j{np.degrees(abs(np.angle(poles[0]))):.1f}°): "
                                     f"damped oscillating autocorrelation, R[0] = {r_hat[0]:.3f} "
                                     f"(theory {r_th[0]:.3f})",
                   "PSD (b)": f"Burg/Yule–Walker p = 2: a = [{a_b2[1]:.3f}, {a_b2[2]:.3f}] (true −0.75, 0.5), "
                              f"peak {fpk_b:.0f} Hz (theory {fpk_th:.0f} Hz), AIC picks p = {ps[np.argmin(aic)]}"}
    assert np.max(np.abs(a_b2 - a)) < 0.05 and ps[np.argmin(aic)] == 2


task_header(11)
variant_11()
show_metrics(11)

# %% [markdown]
# **Interpretation.** The AR(2) model of the instructions, x[n] = 0.75x[n−1] − 0.5x[n−2] + w[n], has complex poles
# 0.707·e^(±j58°).
#
# * **Autocorrelation.** It is a damped oscillation with a period of 360°/58° ≈ 6 samples and a decay of 0.707 per
#   sample. R[0] = 1.764 (theory 1.778).
# * **PSD.** It has a broad resonance peak at 155 Hz in theory and at 156.5 Hz in the Burg estimate.
# * **Coefficients from N = 10 000 samples.** Yule–Walker and Burg give a = [−0.746, 0.507] (true [−0.75, 0.5]) and
#   σ_w² = 0.989. The Burg implementation of Section 2 equals `statsmodels` to 4·10⁻¹⁶.
# * **Order selection.** AIC finds the correct order p = 2.
#
# The model has the right form, so the parametric PSD is very accurate. At p = 8 the extra coefficients fit the noise:
#
# | estimate | max PSD error |
# |---|---|
# | AR, p = 2 | 0.16 dB |
# | AR, p = 8 (the order in the instructions) | 0.43 dB |
# | Welch 512 | 1.95 dB |
#
# With the correct model the AR estimate is smooth and accurate from a few parameters. With a wrong order it is
# biased or noisy (variant 15).

# %% [markdown]
# ### 4.12 Variant 12 – stationarity test with window statistics; PSD over time (spectrogram, time-varying Welch)
#
# Two signals with the same mean (0) and the same variance (1.5): a stationary white noise N(0, 1.5) and a linear
# chirp 20 → 450 Hz (amplitude 1, power 0.5) plus white noise N(0, 1). Twenty seconds of each.

# %%
def variant_12():
    no, N = 12, 20_000
    rr = rng_for(no)
    t = np.arange(N)/FS
    f_lo, f_hi = 20.0, 450.0
    xs = rr.normal(0.0, np.sqrt(1.5), N)
    xn = chirp(t, f0=f_lo, t1=t[-1], f1=f_hi, method="linear") + rr.normal(0.0, 1.0, N)
    nw = 10
    wins = lambda x: np.split(x, nw)
    res = {}
    for name, x in (("stationary noise", xs), ("chirp + noise", xn)):
        ws = wins(x)
        res[name] = {"window means": np.array([w.mean() for w in ws]), "window vars": np.array([w.var(ddof=1) for w in ws]),
                     "ANOVA p (means)": stats.f_oneway(*ws).pvalue, "Levene p (variances)": stats.levene(*ws).pvalue}
    fS, tS, Sxx = spectrogram(xn, FS, window="hann", nperseg=256, noverlap=192)
    nseg = 5
    L = N//nseg
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    ax = axs[0]
    cc = (np.arange(nw) + 0.5)*N/nw/FS
    for j, (name, d) in enumerate(res.items()):
        ax.plot(cc, d["window means"], "o-", color=SEQ[j], ms=3.5, lw=0.9, label=f"{name}: mean")
        ax.plot(cc, d["window vars"], "s--", color=SEQ[j], ms=3.5, lw=0.9, label=f"{name}: variance")
    ax.set(xlabel="window centre / s", ylabel="window mean / variance", ylim=(-0.3, 2.1))
    ax.set_title("10 windows: means and variances equal", fontsize=8.5)
    ax.legend(loc="center right", fontsize=6.3)
    ax = axs[1]
    im = ax.pcolormesh(tS, fS, db(Sxx), shading="auto", cmap="Greys", vmin=-45, vmax=-5, rasterized=True)
    ax.plot(t, f_lo + (f_hi - f_lo)*t/t[-1], color=COL["unif"], lw=0.9, ls="--", label="instantaneous frequency")
    ax.set(xlabel="time / s", ylabel="frequency / Hz", ylim=(0, 500))
    ax.set_title("Spectrogram of chirp + noise (Hann 256)", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, pad=0.01, label="dB re 1/Hz")
    ax = axs[2]
    peaks = []
    for i in range(nseg):
        f, P, K = welch_psd(xn[i*L:(i + 1)*L], nperseg=512)
        ax.plot(f, db(P), color=SEQ[i], lw=0.9, label=f"{i*L/FS:.0f}–{(i + 1)*L/FS:.0f} s")
        fa, fb = f_lo + (f_hi - f_lo)*i/nseg, f_lo + (f_hi - f_lo)*(i + 1)/nseg
        band = (f >= fa) & (f <= fb)
        peaks.append((i, fa, fb, db(P[band].mean()), db(P[~band & (f > 0)].mean())))
    ax.axhline(db(white_level(1.0)), color=INK, lw=0.9, ls="--", label="noise level")
    psd_axes(ax, "Time-varying Welch: 5 segments of 4 s")
    ax.set_ylim(-35, -15)
    ax.legend(loc="upper right", fontsize=6.3, ncols=2)
    fig.tight_layout()
    save(fig, "fig17_variant_12")
    for name, d in res.items():
        metric(no, f"{name}: ANOVA p-value (equal window means)", d["ANOVA p (means)"], np.nan)
        metric(no, f"{name}: Levene p-value (equal window variances)", d["Levene p (variances)"], np.nan)
        metric(no, f"{name}: range of window variances", np.ptp(d["window vars"]), np.nan)
    for i, fa, fb, inb, outb in peaks:
        metric(no, f"segment {i + 1}: PSD in the chirp band {fa:.0f}–{fb:.0f} Hz minus outside", inb - outb, np.nan, "dB")
    SUMMARY[no] = {"signal": "N(0, 1.5) vs chirp 20→450 Hz + N(0, 1)",
                   "statistics (a)": f"window means/variances equal for both (ANOVA p = "
                                     f"{res['chirp + noise']['ANOVA p (means)']:.2f}, Levene p = "
                                     f"{res['chirp + noise']['Levene p (variances)']:.2f} for the chirp) → the test "
                                     "cannot reject stationarity",
                   "PSD (b)": "spectrogram and segment-wise Welch show the spectral peak moving 20 → 450 Hz: the "
                              "chirp is not (wide-sense) stationary — equal moments are necessary, not sufficient"}
    assert res["chirp + noise"]["ANOVA p (means)"] > 0.01 and res["chirp + noise"]["Levene p (variances)"] > 0.01


task_header(12)
variant_12()
show_metrics(12)

# %% [markdown]
# **Interpretation.** Both signals have the same variance 1.5; the chirp contributes A²/2 = 0.5 of it.
#
# * **Window test.** Over 10 windows of 2 s the means and variances of both signals are statistically equal (table
#   below), so the window test of the instructions cannot reject stationarity for either signal.
# * **Spectrum.** The chirp is nevertheless clearly non-stationary. The spectrogram (Hann 256, 75 % overlap) shows a
#   line moving from 20 to 450 Hz. The Welch estimates of five 4-s segments show the excess power in a different band
#   each time, 5.6–6.2 dB above the noise (theory 10·log₁₀(1 + (0.5/86 Hz)/(2/fₛ)) = 5.9 dB).
#
# | signal | ANOVA p (means) | Levene p (variances) |
# |---|---|---|
# | stationary noise | 0.36 | 0.88 |
# | chirp + noise | 0.79 | 0.66 |
#
# A constant mean and variance are necessary for wide-sense stationarity, but not sufficient: the autocorrelation,
# or equivalently the spectrum, must not change in time either.

# %% [markdown]
# ### 4.13 Variant 13 – two signals with different power: energy and standard deviation; Welch with Hamming and Hann

# %%
def variant_13():
    no, N, nps = 13, 10_000, 512
    rr = rng_for(no)
    sig = {"signal 1 (σ = 1)": 1.0, "signal 2 (σ = 3)": 3.0}
    xs = {k: rr.normal(0.0, s, N) for k, s in sig.items()}
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1, 1.3, 1]))
    ax = axs[0]
    tt = np.arange(300)/FS*1000
    for j, (k, x) in enumerate(xs.items()):
        ax.plot(tt, x[:300], color=SEQ[j], lw=0.8, label=k)
    ax.set(xlim=(0, 300), xlabel="time / ms", ylabel="amplitude")
    ax.set_title("Two white noises, power ratio 9 (9.54 dB)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8, ncols=2)
    ax = axs[1]
    lev = {}
    for j, (k, x) in enumerate(xs.items()):
        for win, ls in (("hann", "-"), ("hamming", "--")):
            f, P, K = welch_psd(x, nperseg=nps, window=win)
            ax.plot(f, db(P), color=SEQ[j], lw=0.9, ls=ls, label=f"{k}, {win}")
            lev[(k, win)] = (P[1:-1].mean(), P[1:-1].std()/P[1:-1].mean())
        ax.axhline(db(white_level(sig[k]**2)), color=INK, lw=0.8, ls=":")
    psd_axes(ax, f"Welch (nperseg {nps}, K = {K}): Hann (solid) and Hamming (dashed)")
    ax.set_ylim(-35, -10)
    ax.legend(loc="center right", fontsize=6.3)
    ax = axs[2]
    nfft = 1 << 16
    fb = np.fft.rfftfreq(nfft, 1/nps)
    for win, ls in (("hann", "-"), ("hamming", "--")):
        w = get_window(win, nps)
        Wf = np.abs(np.fft.rfft(w, nfft))
        ax.plot(fb, db(Wf**2/Wf[0]**2 + 1e-16), color=INK2, lw=1.0, ls=ls, label=win)
    ax.set(xlim=(0, 20), ylim=(-110, 3), xlabel="frequency / bins (fₛ/nperseg)", ylabel="window spectrum / dB")
    ax.set_title("Leakage: Hamming −43 dB, Hann decays faster", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    fig.tight_layout()
    save(fig, "fig18_variant_13")
    for k, x in xs.items():
        metric(no, f"{k}: energy Σx²", np.sum(x**2), N*sig[k]**2)
        metric(no, f"{k}: standard deviation", x.std(ddof=1), sig[k])
        for win in ("hann", "hamming"):
            metric(no, f"{k}: Welch {win} level", db(lev[(k, win)][0]), db(white_level(sig[k]**2)), "dB")
            metric(no, f"{k}: Welch {win} std/mean", lev[(k, win)][1], np.nan)
    k1, k2 = list(xs)
    e_ratio = np.sum(xs[k2]**2)/np.sum(xs[k1]**2)
    metric(no, "energy ratio 2/1", e_ratio, 9.0)
    metric(no, "level difference 2 − 1 (Hann)", db(lev[(k2, "hann")][0]) - db(lev[(k1, "hann")][0]), 10*np.log10(9), "dB")
    metric(no, "level difference Hann − Hamming (signal 1)", db(lev[(k1, "hann")][0]) - db(lev[(k1, "hamming")][0]), 0.0, "dB")
    SUMMARY[no] = {"signal": "N(0, 1) and N(0, 9)",
                   "statistics (a)": f"energy ratio {e_ratio:.3f} (9), std {xs[k1].std(ddof=1):.3f} / "
                                     f"{xs[k2].std(ddof=1):.3f} (1 / 3)",
                   "PSD (b)": f"level difference {db(lev[(k2, 'hann')][0]) - db(lev[(k1, 'hann')][0]):.2f} dB "
                              f"(9.54 dB); Hann and Hamming give the same level (Δ = "
                              f"{db(lev[(k1, 'hann')][0]) - db(lev[(k1, 'hamming')][0]):+.3f} dB) — for broadband noise "
                              "the window only matters through leakage"}
    assert abs(e_ratio - 9) < 0.4


task_header(13)
variant_13()
show_metrics(13)

# %% [markdown]
# **Interpretation.**
#
# * **Power.** The second signal has three times the standard deviation (3.015 vs 1.001) and nine times the energy
#   (90 885 vs 10 019, ratio 9.07).
# * **PSD level.** It is therefore higher by 10·log₁₀9 = 9.54 dB (measured 9.59 dB with Welch 512, K = 38). Both
#   levels agree with 2σ²/fₛ: −27.00 and −17.41 dB, against −26.99 and −17.45 dB.
# * **Hann vs Hamming.** They give the same level (difference 0.006 dB) and practically the same scatter (std/mean
#   0.152 vs 0.155), because Welch normalises by the window energy Σw².
# * **Leakage (right panel).** This is the main difference between the windows. Hamming has the lower first sidelobe
#   (−43 dB vs −31 dB for Hann), but Hann's sidelobes fall faster (−18 dB per octave) and are lower far from the main
#   lobe.
#
# For broadband noise the choice of window does not matter; it matters when strong narrow components must be
# separated from weak ones.

# %% [markdown]
# ### 4.14 Variant 14 – ergodic vs non-ergodic signal; PSD from one realization vs many
#
# Ergodic: white noise w_i[n] ~ N(0, 1). Non-ergodic: x_i[n] = A_i + w_i[n] with a random level A_i ~ N(0, 1) drawn
# once per realization (a "random constant"): every realization has its own time average.

# %%
def variant_14():
    no, M, N = 14, 300, 4096
    rr = rng_for(no)
    Wn = rr.normal(0.0, 1.0, (M, N))
    A = rr.normal(0.0, 1.0, M)
    Xn = A[:, None] + rr.normal(0.0, 1.0, (M, N))
    n = np.arange(1, N + 1)
    tm_e, tm_n = Wn.mean(axis=1), Xn.mean(axis=1)
    f, _ = periodogram_fft(Wn[0])
    Pe = np.array([periodogram_fft(x)[1] for x in Wn])
    Pn = np.array([periodogram_fft(x)[1] for x in Xn])
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[1.2, 0.9, 1.2]))
    ax = axs[0]
    for i in range(5):
        ax.plot(n, np.cumsum(Wn[i])/n, color=COL["gauss"], lw=0.8, alpha=0.8)
        ax.plot(n, np.cumsum(Xn[i])/n, color=COL["unif"], lw=0.8, alpha=0.8)
    ax.plot(n, Wn.mean(axis=0), color=COL["gauss"], lw=0.4, alpha=0.5)
    ax.plot(n, Xn.mean(axis=0), color=COL["unif"], lw=0.4, alpha=0.5)
    ax.plot([], [], color=COL["gauss"], label="ergodic: running means")
    ax.plot([], [], color=COL["unif"], label="non-ergodic: running means")
    ax.plot([], [], color=MUTED, lw=0.6, label=f"ensemble means over {M} (thin)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(xscale="log", xlim=(1, N), ylim=(-2.6, 2.6), xlabel="n", ylabel="mean")
    ax.set_title("Running means converge to 0 / to $A_i$", fontsize=8.5)
    ax.legend(loc="lower left", fontsize=6.4)
    ax = axs[1]
    bins = np.linspace(-3, 3, 61)
    ax.hist(tm_e, bins=bins, color=COL["gauss"], alpha=0.6, label="ergodic")
    ax.hist(tm_n, bins=bins, color=COL["unif"], alpha=0.6, label="non-ergodic")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set(xlabel="time average of a realization", ylabel="realizations")
    ax.set_title(f"Time averages of {M} realizations", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.8)
    ax = axs[2]
    sel = f <= 50
    ax.plot(f[sel], db(Pe[0][sel]), color=COL["gauss"], lw=0.5, alpha=0.6, label="ergodic, 1 realization")
    ax.plot(f[sel], db(Pe.mean(axis=0)[sel]), color=COL["gauss"], lw=1.5, label=f"ergodic, mean of {M}")
    ax.plot(f[sel], db(Pn[0][sel]), color=COL["unif"], lw=0.5, alpha=0.6, label="non-ergodic, 1 realization")
    ax.plot(f[sel], db(Pn.mean(axis=0)[sel]), color=COL["unif"], lw=1.5, label=f"non-ergodic, mean of {M}")
    ax.set(xlim=(0, 50), ylim=(-60, 10), xlabel="frequency / Hz", ylabel="PSD / dB re 1/Hz")
    ax.set_title("Periodogram 0–50 Hz (DC bin at f = 0)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.3)
    fig.tight_layout()
    save(fig, "fig19_variant_14")
    inner_ = slice(1, -1)
    metric(no, "ergodic: std of time averages", tm_e.std(ddof=1), 1/np.sqrt(N))
    metric(no, "non-ergodic: std of time averages", tm_n.std(ddof=1), np.sqrt(1 + 1/N))
    metric(no, "non-ergodic: corr(time average, A_i)", np.corrcoef(tm_n, A)[0, 1], 1.0)
    metric(no, "ergodic: share of n with |ensemble mean| ≤ 1.96/√M", np.mean(np.abs(Wn.mean(axis=0)) <= 1.96/np.sqrt(M)),
           0.95)
    metric(no, "non-ergodic: ensemble mean averaged over n (= mean of A_i)", Xn.mean(), 0.0)
    metric(no, "non-ergodic: DC bin, realization 1", Pn[0][0], (tm_n[0]**2)*N/FS, "1/Hz")
    metric(no, f"non-ergodic: DC bin, mean of {M}", Pn[:, 0].mean(), (np.mean(A**2) + 1/N)*N/FS, "1/Hz")
    metric(no, "ergodic: 1 realization std/mean (f > 0)", Pe[0][inner_].std()/Pe[0][inner_].mean(), 1.0)
    metric(no, f"ergodic: mean of {M}, std/mean over f", Pe.mean(axis=0)[inner_].std()/Pe.mean(axis=0)[inner_].mean(),
           1/np.sqrt(M))
    metric(no, "flat level (f > 0), both, mean of realizations",
           db(np.r_[Pe[:, inner_].ravel(), Pn[:, inner_].ravel()].mean()), db(white_level(1)), "dB")
    SUMMARY[no] = {"signal": "w_i[n] vs A_i + w_i[n], A_i ~ N(0, 1)",
                   "statistics (a)": f"ergodic: time averages spread {tm_e.std(ddof=1):.3f} ≈ 1/√N around the "
                                     f"ensemble mean 0; non-ergodic: spread {tm_n.std(ddof=1):.2f} (= σ_A), every "
                                     "realization converges to its own A_i",
                   "PSD (b)": f"one realization: noisy, and for the non-ergodic signal a random DC line A_i²·N/fₛ; "
                              f"mean of {M}: smooth (std/mean {Pe.mean(axis=0)[inner_].std()/Pe.mean(axis=0)[inner_].mean():.3f}), "
                              "DC line = E{A²}·N/fₛ — only the ensemble gives the true PSD"}


task_header(14)
variant_14()
show_metrics(14)

# %% [markdown]
# **Interpretation.**
#
# * **Ergodic case (white noise).** The time averages of the 300 realizations spread by only 0.015 ≈ 1/√N = 0.016
#   around the ensemble mean 0, and the ensemble mean stays within ±1.96/√M for 95 % of n. Time averages and
#   ensemble averages agree, so one long realization is enough.
# * **Non-ergodic case.** Each realization has its own random level A_i. Its time average converges to A_i
#   (correlation 0.9999), not to the ensemble mean (0.027 ≈ 0). The time averages spread by 1.01 = σ_A, and the spread
#   does not shrink with N.
# * **PSD.** The same happens in the spectrum:
#   * one realization of the non-ergodic signal has a random DC line A_i²·N/fₛ (0.0116 1/Hz for realization 1);
#   * the ensemble average gives the expected line E{A²}·N/fₛ: 4.16 1/Hz (theory 4.17);
#   * a single periodogram scatters with std/mean 0.99, the average of 300 with 0.057 = 1/√300;
#   * away from f = 0 both signals have the same flat level −26.99 dB.

# %% [markdown]
# ### 4.15 Variant 15 – hybrid signal sinusoid + noise + DC: statistics; periodogram, Welch and AR compared
#
# x[n] = 1.5 + 2·sin(2π·80.3·n/fₛ) + w[n], w ~ N(0, 1), N = 4096 (4.1 s). Spectra are computed without removing
# the mean (detrend off), so that the DC component stays visible; the AR model is fitted to the centred signal.

# %%
def peak_decimate(f, P, k):
    """For plotting a very fine spectrum: the maximum of every k bins (keeps narrow peaks visible)."""
    n = (P.size//k)*k
    return f[:n].reshape(-1, k).mean(axis=1), P[:n].reshape(-1, k).max(axis=1)


def band_power(f, P, lo, hi, floor):
    m = (f >= lo) & (f <= hi)
    return np.sum(P[m] - floor)*(f[1] - f[0])


def variant_15():
    no, N, dc, A, f0, sigma = 15, 4096, 1.5, 2.0, 80.3, 1.0
    t = np.arange(N)/FS
    x = dc + A*np.sin(2*np.pi*f0*t) + rng_for(no).normal(0.0, sigma, N)
    var_th = A**2/2 + sigma**2
    kurt_th = (-3*A**4/8)/var_th**2
    fp, Pp = periodogram_fft(x)
    fw, Pw, K = welch_psd(x, nperseg=512)
    ps, aic = ar_aic(x, 150)
    p_opt = int(ps[np.argmin(aic)])
    fa = np.linspace(0, FS/2, 250_001)              # 0.002 Hz grid: the high-order AR peak is very narrow
    a8, s8 = ar_burg(x, 8)
    a_b, s_b = ar_burg(x, p_opt)
    Pa8, Pa = ar_psd(a8, s8, fa), ar_psd(a_b, s_b, fa)
    floor = white_level(sigma**2)
    res = {}
    for nm, f, P, width in (("periodogram", fp, Pp, 0.886*FS/N),
                            (f"Welch 512 (K = {K})", fw, Pw, 1.44*FS/512),
                            ("AR Burg p = 8", fa, Pa8, None),
                            (f"AR Burg p = {p_opt} (AIC)", fa, Pa, None)):
        pk = detect_peak(f, P)
        if width is None:                                   # AR: measured on the fine grid
            near = np.abs(f - pk) < 20
            above = f[near & (P >= P[near].max()/2)]
            width = above.max() - above.min()
        nf = (f > 150) & (f < 450)
        res[nm] = {"peak frequency [Hz]": pk, "−3 dB width [Hz]": width,
                   "peak / noise floor [dB]": db(P.max()) - db(np.median(P[nf])),
                   "tone power (±5 Hz)": band_power(f, P, f0 - 5, f0 + 5, np.median(P[nf])),
                   "noise floor 150–450 Hz [dB]": db(np.mean(P[nf])),
                   "DC power (0–2 Hz)": band_power(f, P, 0, 2, 0) if "AR" not in nm else np.nan}
    RES15 = pd.DataFrame(res)
    xs = np.linspace(-3, 6, 600)
    ph = np.linspace(0, 2*np.pi, 4000, endpoint=False)      # exact density: Gaussian averaged over the phase
    pdf_th = stats.norm.pdf(xs[:, None], dc + A*np.sin(ph)[None, :], sigma).mean(axis=1)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(width_ratios=[0.9, 1.35, 1]))
    ax = axs[0]
    ax.hist(x, bins=60, density=True, color=COL["gauss"], alpha=0.5, label="histogram")
    ax.plot(xs, pdf_th, color=INK, lw=1.0, label="theory (arcsine ∗ Gaussian)")
    ax.axvline(x.mean(), color=COL["unif"], lw=1.0, label=f"mean {x.mean():.3f}")
    ax.set(xlim=(-3, 6), ylim=(0, 0.275), xlabel="amplitude", ylabel="probability density")
    ax.set_title("Sine + noise: flat top with two faint humps", fontsize=8.5)
    ax.legend(loc="upper center", fontsize=6.4, ncols=2)
    ax = axs[1]
    ax.plot(fp, db(Pp), color=COL["periodogram"], lw=0.4, alpha=0.7, label="periodogram")
    ax.plot(fw, db(Pw), color=COL["welch"], lw=1.1, label=f"Welch 512 (K = {K})")
    fd, Pd8 = peak_decimate(fa, Pa8, 50)
    _, Pd = peak_decimate(fa, Pa, 50)
    ax.plot(fd, db(Pd8), color=COL["yw"], lw=1.1, label="AR Burg, p = 8")
    ax.plot(fd, db(Pd), color=COL["ar"], lw=1.0, label=f"AR Burg, p = {p_opt} (AIC)")
    ax.axhline(db(floor), color=INK, lw=0.8, ls="--", label="noise 2σ²/fₛ")
    for nm, f, P in (("p", fp, Pp), ("w", fw, Pw)):
        ax.plot(f[0], db(P[0]), "o", color=COL["periodogram"] if nm == "p" else COL["welch"], ms=4)
    psd_axes(ax, "Three estimates (dots: DC bin)")
    ax.set_ylim(-55, 25)
    ax.legend(loc="upper right", fontsize=6.4)
    ax = axs[2]
    z = (fp > 70) & (fp < 91)
    ax.plot(fp[z], db(Pp[z]), "o-", color=COL["periodogram"], lw=0.8, ms=2.2, label="periodogram")
    z = (fw > 70) & (fw < 91)
    ax.plot(fw[z], db(Pw[z]), "s-", color=COL["welch"], lw=1.0, ms=2.6, label="Welch 512")
    z = (fa > 70) & (fa < 91)
    ax.plot(fa[z], db(Pa8[z]), color=COL["yw"], lw=1.2, label="AR p = 8")
    ax.plot(fa[z], db(Pa[z]), color=COL["ar"], lw=1.2, label=f"AR p = {p_opt}")
    ax.axvline(f0, color=MUTED, lw=0.8, ls=":")
    ax.set(xlim=(70, 91), ylim=(-45, 25), xlabel="frequency / Hz", ylabel="PSD / dB re 1/Hz")
    ax.set_title(f"Zoom on the tone ({f0} Hz)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=6.4)
    fig.tight_layout()
    save(fig, "fig20_variant_15")
    metric(no, "mean", x.mean(), dc)
    metric(no, "variance", x.var(ddof=1), var_th)
    metric(no, "skewness", stats.skew(x), 0.0)
    metric(no, "excess kurtosis", stats.kurtosis(x), kurt_th)
    metric(no, "power E{x²}", np.mean(x**2), dc**2 + var_th)
    for nm, d in res.items():
        metric(no, f"{nm}: peak frequency", d["peak frequency [Hz]"], f0, "Hz")
        metric(no, f"{nm}: −3 dB width", d["−3 dB width [Hz]"], np.nan, "Hz")
        metric(no, f"{nm}: tone power", d["tone power (±5 Hz)"], A**2/2)
        metric(no, f"{nm}: noise floor", d["noise floor 150–450 Hz [dB]"], db(floor), "dB")
        if not np.isnan(d["DC power (0–2 Hz)"]):
            metric(no, f"{nm}: DC power", d["DC power (0–2 Hz)"], dc**2)
    display(RES15)
    RES15.to_csv(RES_DIR / "v15_methods.csv", encoding="utf-8")
    SUMMARY[no] = {"signal": f"1.5 + 2·sin(2π·{f0}t) + N(0, 1)",
                   "statistics (a)": f"mean {x.mean():.3f} (DC 1.5), variance {x.var(ddof=1):.3f} (A²/2 + σ² = 3), "
                                     f"kurtosis {stats.kurtosis(x):+.3f} ({kurt_th:+.3f}): flat-topped, weakly bimodal histogram",
                   "PSD (b)": "all find the tone at 80.3 Hz and its power (≈ 2); periodogram: sharpest window "
                              f"({res['periodogram']['−3 dB width [Hz]']:.2f} Hz) but noisy; Welch: smooth, "
                              f"{res[f'Welch 512 (K = {K})']['−3 dB width [Hz]']:.1f} Hz wide; AR p = 8 smears the "
                              f"tone, AIC needs p = {p_opt}; AR (centred) shows no DC line"}


task_header(15)
variant_15()
show_metrics(15)

# %% [markdown]
# **Interpretation.** The hybrid signal 1.5 + 2 sin(2π·80.3t) + N(0, 1) has mean 1.497 (the DC offset), variance
# 2.962 (A²/2 + σ² = 3) and power 5.20 (theory 5.25). Its histogram is the arcsine density of the sine convolved with
# the Gaussian density of the noise. It is flat-topped, with two faint humps at 0.65 and 2.35: the noise
# smooths the arcsine peaks at 1.5 ± 2 and moves them inwards. The excess kurtosis is negative, −0.657 (theory −0.667). All estimators find the tone, with different trade-offs:
#
# | estimator | peak [Hz] | −3 dB width [Hz] | tone power (theory 2) | peak above the floor [dB] |
# |---|---|---|---|---|
# | periodogram | 80.318 | 0.22 | 1.988 | 38.7 |
# | Welch 512 (K = 15) | 80.311 | 2.81 | 1.991 | 26.0 |
# | AR Burg, p = 8 | 79.39 | 7.33 | 1.35 | 20.3 |
# | AR Burg, p = 94 (AIC) | 80.233 | 0.066 | 1.989 | 40.1 |
#
# * **Periodogram.** It has the finest resolution (0.22 Hz = 0.886·fₛ/N) and estimates the tone power (1.988) and the
#   DC power (2.246; 1.5² = 2.25) correctly, but its noise floor scatters strongly (std/mean ≈ 1).
# * **Welch.** It gives a smooth floor and the same powers (1.991 and 2.242), with a peak 13 times wider (2.81 Hz).
# * **AR.** The models are fitted to the centred signal, so they have no DC line.
#   * A low order (p = 8) cannot represent a line in white noise: the peak is 7.3 Hz wide, shifted to 79.4 Hz, and
#     holds only 1.35 of the tone power.
#   * AIC chooses p = 94. The peak is then extremely narrow (0.066 Hz) and the tone power is correct (1.989), but the
#     floor shows ripples from the 94 poles.
#
# The noise floor is −27.2 dB in all four estimates (theory −27.0 dB).

# %% [markdown]
# ### 4.16 Summary of all variants

# %%
SUM = pd.DataFrame(SUMMARY).T
SUM.index.name = "variant"
display(SUM)
SUM.to_csv(RES_DIR / "variants_summary.csv", encoding="utf-8")
MET = pd.DataFrame(METRICS)
MET.to_csv(RES_DIR / "variants_metrics.csv", index=False, encoding="utf-8")
print(f"{len(MET)} estimates of {MET.variant.nunique()} variants written to results/variants_metrics.csv")

# %% [markdown]
# ## 5. Remarks on the example code of the instructions
#
# The listings of the instructions were run and checked. Five points need a correction or a comment:

# %%
# 1) the stationarity loop of Listing 9 skips the last window
N_, W_, S_ = 10_000, 1000, 500
print("windows, range(0, N - window_size, step):     ", len(range(0, N_ - W_, S_)), "(last start",
      list(range(0, N_ - W_, S_))[-1], "→ samples 9500…9999 never analysed)")
print("windows, range(0, N - window_size + 1, step): ", len(range(0, N_ - W_ + 1, S_)))
# 2) scipy's periodogram/welch remove the mean by default (detrend='constant'): the DC component disappears
xb = rng_for(99).integers(0, 2, 4096).astype(float)
print(f"binary 0/1 signal, DC bin: periodogram default {ss.periodogram(xb, FS)[1][0]:.2e} 1/Hz, "
      f"detrend=False {ss.periodogram(xb, FS, detrend=False)[1][0]:.2e} 1/Hz (= mean²·N/fs = "
      f"{xb.mean()**2*xb.size/FS:.2e})")
# 3) the 'spectrum' package (pburg) of Listing 13
try:
    import spectrum  # noqa: F401
    print("spectrum is installed")
except ImportError as e:
    print(f"import spectrum → {type(e).__name__}: {e} (no wheel for Python {platform.python_version()}); "
          "Burg is implemented above and checked against statsmodels")

# %% [markdown]
# 1. **Sliding-window loop (Listing 9).** `for start in range(0, N - window_size, step)` stops one window early: with
#    N = 10 000, window 1000 and step 500 it analyses 18 windows and never looks at the last 500 samples. The
#    upper limit must be `N - window_size + 1` (19 windows), as used in Sections 3.2 and 4.
# 2. **Axis label of the PSD plots (Listings 10–12).** `plt.semilogy(f, Pxx)` plots the PSD in linear units
#    (V²/Hz) on a logarithmic axis, but the label says "Power/Frequency [dB/Hz]". Either the label must be "PSD
#    [V²/Hz]" or the values must be converted with 10·log₁₀(P), as done in this notebook.
# 3. **Default detrending.** `scipy.signal.periodogram` and `welch` subtract the mean by default
#    (`detrend='constant'`). For zero-mean noise this does not matter, but for the binary 0/1 signal (variant 2),
#    the non-ergodic signal (variant 14) and the DC offset (variant 15) the DC component is silently removed;
#    `detrend=False` keeps it.
# 4. **AR example (Listing 13).** `from spectrum import pburg` fails: the package has no build for Python 3.14. Burg's
#    method is implemented in Section 2 (identical coefficients to `statsmodels.regression.linear_model.burg`), and
#    its PSD is computed with `scipy.signal.freqz`.
# 5. **Smaller points.** The first code cell of the class notebook contains a stray brace (`# 1. White Gaussian
#    Noise (WGN)}`), and the "Brown noise" (Listing 4) and the "Random Walk" (Listing 5) are the same process
#    (cumulative sum of white steps) — it is non-stationary, so its periodogram is not an estimate of a PSD in the
#    strict sense (variant 5).

# %% [markdown]
# ## 6. Interpretation
#
# The 15 variants illustrate five ideas.
#
# 1. **First-order and second-order statistics carry different information.** The histogram, the kurtosis and the Q–Q
#    plot describe the distribution of single samples. The autocorrelation and the PSD describe how the samples are
#    related in time. Neither determines the other:
#    * Gaussian and uniform white noise with the same variance have identical PSDs (variant 7, difference 0.0003 dB);
#    * the moving average changes the correlation but keeps the Gaussian distribution (variant 10);
#    * a sine 9 dB below the noise leaves the histogram Gaussian but appears as a peak 15 dB above the noise floor of
#      the PSD (variant 8).
#
#    The power is the one property both see: variance, energy and PSD level scale together (variant 4; variant 13:
#    9.07 times the energy, 9.59 dB).
# 2. **The mean appears as a DC line.** A non-zero mean adds μ² to the autocorrelation (variants 2 and 6) and a line
#    at f = 0 to the PSD (variants 2, 14 and 15). The autocovariance and the default `detrend` of scipy both remove
#    it. Signals in which the mean matters (the 0/1 signal, an offset, a non-ergodic level) need `detrend=False`.
# 3. **Correlation and spectral shape are two views of the same thing.** White noise has a δ autocorrelation and a
#    flat PSD (variants 1, 6 and 7). Filtering creates correlation and shapes the spectrum by |H(f)|²:
#    * FIR low-pass (variant 3): wide autocorrelation, narrow band;
#    * moving average (variant 10): triangular autocorrelation, Dirichlet-shaped PSD;
#    * AR(2) (variant 11): damped-oscillation autocorrelation, resonance at 155 Hz;
#    * integrator, i.e. random walk (variant 5): autocorrelation close to 1, 1/f² spectrum.
#
#    All measured shapes agree with the theory, and the Wiener–Khinchin relation holds to 5·10⁻¹⁵.
# 4. **Stationarity and ergodicity must be checked, not assumed.**
#    * White noise behaves as stationary: its window means and variances scatter only as much as chance allows
#      (variants 7 and 9), and its running mean converges to the ensemble mean (variant 1).
#    * The piecewise variance (variant 4) and the random walk (variant 5) fail through their second moment.
#    * The chirp (variant 12) passes the mean/variance test, but its spectrum moves: the test of the instructions is
#      necessary, not sufficient.
#    * The non-ergodic signal (variant 14) is stationary, but the time average of each realization converges to its
#      own random level. Only ensemble averages are correct.
# 5. **The estimators have different properties.**
#    * The periodogram is asymptotically unbiased (for white noise exactly unbiased) but not consistent: the std/mean
#      of its ordinates is ≈ 1 for any N (variants 1, 6, 7 and 9).
#    * Welch reduces the variance as 1/K at the cost of resolution fₛ/nperseg (variants 2 and 9, exponent −0.996).
#      The window type changes the leakage, not the level (variant 13).
#    * The AR method is very accurate when the model order matches the process (variant 11: 0.16 dB, against 1.95 dB
#      for Welch). A sinusoid in white noise needs a high order (variant 15: AIC chooses p = 94), and a low order
#      smears the line.
#
#    The choice of estimator therefore depends on the signal: the periodogram for resolution, Welch for a smooth
#    broadband spectrum, AR for short records of processes with a few resonances.

# %% [markdown]
# ## 7. Conclusions
#
# 1. In variant 7, uniform and Gaussian white noise differ in their first-order statistics: a bounded flat histogram,
#    excess kurtosis −1.19 vs −0.04, crest factor 1.73 vs 4.04. Their second-order statistics are the same: both have
#    the autocovariance σ²δ[k] and a flat PSD at 2σ²/fₛ. U(−1, 1) lies 4.77 dB below N(0, 1) only because its
#    variance is 1/3; with equal variance the periodograms coincide (difference 0.0003 dB). The PSD does not reveal
#    the distribution of a signal.
# 2. The periodogram of both noises is unbiased: the average of 500 realizations is within 0.001 dB of 2σ²/fₛ. It is
#    not consistent: its ordinates are exponentially distributed with std/mean ≈ 0.99 for every N from 256 to 16 384.
#    Averaging reduces the scatter. Welch with K segments lowers std/mean as 1/√K (0.090 for K = 127) and the
#    variance as 1/K (exponent −0.996 in variant 9), at the cost of frequency resolution.
# 3. All 15 variants were computed. Of the 174 estimates, 141 have a theoretical reference value. They agree with it up
#    to the statistical scatter; the clear exception is the AR model of too low an order (p = 8) in variant 15, which
#    finds only 1.35 of the tone power 2. Examples:
#    * FIR stopband −95.4 dB (theory −95.5 dB);
#    * random-walk PSD slope −1.96 (theory −2);
#    * AR(2) coefficients −0.746 and 0.507 (true −0.75 and 0.5);
#    * sine detected at 123.39 Hz (true 123.4 Hz) at −9 dB SNR.
# 4. A constant mean and variance do not prove stationarity (variant 12), and a stationary signal need not be ergodic
#    (variant 14). Stationarity requires an autocorrelation (spectrum) that does not change in time. Ergodicity is
#    what allows one realization to stand in for the ensemble.
# 5. The estimators trade variance against resolution:
#    * the periodogram resolves 0.22 Hz but is noisy;
#    * Welch is smooth but 13 times coarser;
#    * AR is the most accurate for a matched low-order model (0.16 dB error for AR(2)), but needs p = 94 for a sinusoid
#      in noise.
#
#    The example code of the instructions needed corrections: the sliding-window loop skips the last window, the
#    "dB/Hz" axis label is used for linear values, scipy's default detrending removes the DC line, and
#    `spectrum.pburg` is not available for Python 3.14. Burg's method was implemented instead and gives the same
#    coefficients as `statsmodels`.
