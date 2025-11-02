"""
photon_detection_sim.py

Simulate photon detection experiments (single-slit Gaussian-like and double-slit interference),
add classical detector noise, perform bootstrap and hypothesis testing to check whether the
observed spread matches quantum-predicted probability density vs classical-noise-only model.

Run:
    python photon_detection_sim.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize
from tqdm import tqdm
import math

# -------------------------
# Utility probability models
# -------------------------
def gaussian_pdf(x, mu, sigma):
    return stats.norm.pdf(x, loc=mu, scale=sigma)

def double_slit_pdf(x, mu=0.0, sigma_env=0.5, k=10.0, contrast=1.0, baseline=0.0):
    """
    Simple double-slit model: an envelope (gaussian) times interference pattern ~ cos^2(kx/2)
    PDF is normalized before return.
    params:
      mu: center
      sigma_env: envelope width
      k: spatial frequency (related to fringe spacing)
      contrast: amplitude of interference oscillation
      baseline: additive baseline intensity (non-zero background)
    """
    envelope = np.exp(-0.5 * ((x - mu) / sigma_env)**2)
    interference = (1 + contrast * np.cos(k * (x - mu)))**2  # cos term squared-like
    raw = envelope * interference + baseline
    # normalize
    return raw / np.trapz(raw, x)

# -------------------------
# Sampling functions
# -------------------------
def sample_from_pdf(pdf_fn, x_range, n_samples, **pdf_kwargs):
    """
    Rejection sampling from a 1D PDF defined over x_range (array) by pdf_fn evaluating raw pdf (not necessarily normalized).
    """
    x_min, x_max = x_range
    xs = np.linspace(x_min, x_max, 2001)
    pdf_vals = pdf_fn(xs, **pdf_kwargs)
    pdf_vals = np.maximum(pdf_vals, 0)
    # normalize
    area = np.trapz(pdf_vals, xs)
    if area <= 0:
        raise ValueError("pdf integrates to zero")
    pdf_vals /= area
    # for rejection sampling, use max(pdf)
    pdf_max = pdf_vals.max()
    samples = []
    while len(samples) < n_samples:
        x_try = np.random.uniform(x_min, x_max)
        y_try = np.random.uniform(0, pdf_max)
        # evaluate pdf at x_try by linear interpolation
        pdf_at_x = np.interp(x_try, xs, pdf_vals)
        if y_try <= pdf_at_x:
            samples.append(x_try)
    return np.array(samples)

# -------------------------
# Detector noise model
# -------------------------
def add_detector_noise(positions, noise_type='gaussian', noise_param=0.05):
    """
    Add classical detector noise to measured positions.
    gaussian: additive zero-mean gaussian with sigma=noise_param
    uniform: additive uniform noise in [-noise_param, +noise_param]
    discrete_pixelation: quantize positions to pixel width noise_param
    """
    if noise_type == 'gaussian':
        return positions + np.random.normal(0, noise_param, size=positions.shape)
    elif noise_type == 'uniform':
        return positions + np.random.uniform(-noise_param, noise_param, size=positions.shape)
    elif noise_type == 'pixel':
        # quantize to pixel width noise_param
        return np.round(positions / noise_param) * noise_param
    else:
        raise ValueError("unknown noise_type")

# -------------------------
# Fitting fringe model
# -------------------------
def double_slit_model_for_fit(x, A, mu, sigma_env, k, contrast, baseline):
    # unnormalized form; curve_fit will scale by A
    xs = np.array(x)
    envelope = np.exp(-0.5 * ((xs - mu) / sigma_env)**2)
    pattern = (1 + contrast * np.cos(k * (xs - mu)))**2
    return A * envelope * pattern + baseline

# -------------------------
# Statistical tests
# -------------------------
def ks_test_against_theory(samples, pdf_fn, x_range, pdf_kwargs):
    """
    One-sample KS test comparing empirical distribution of samples to CDF from pdf_fn(pdf over a grid)
    Returns KS statistic and p-value (from scipy implementation gap).
    """
    xs = np.linspace(x_range[0], x_range[1], 4001)
    pdf_vals = pdf_fn(xs, **pdf_kwargs)
    pdf_vals = np.maximum(pdf_vals, 0)
    cdf_vals = np.cumsum(pdf_vals)
    cdf_vals = cdf_vals / cdf_vals[-1]
    # empirical cdf function
    def theor_cdf(xq):
        return np.interp(xq, xs, cdf_vals, left=0.0, right=1.0)

    # compute KS statistic
    n = len(samples)
    samples_sorted = np.sort(samples)
    # D = max |F_emp - F_theor|
    F_emp = np.arange(1, n + 1) / n
    F_theor = theor_cdf(samples_sorted)
    D = np.max(np.abs(F_emp - F_theor))
    # get p-value via scipy.stats.kstest using callable cdf
    stat, pval = stats.kstest(samples, lambda x: theor_cdf(x))
    return D, pval

def chi2_test_binned(samples, pdf_fn, x_range, pdf_kwargs, n_bins=20):
    counts, bin_edges = np.histogram(samples, bins=n_bins, range=x_range)
    xs = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    pdf_vals = pdf_fn(xs, **pdf_kwargs)
    pdf_vals = np.maximum(pdf_vals, 0)
    expected = pdf_vals / np.sum(pdf_vals) * len(samples)
    # For chi-square validity, combine small expected bins if necessary.
    chi2_stat = np.sum((counts - expected)**2 / np.where(expected>0, expected, 1))
    dof = n_bins - 1 - 0  # no parameters subtracted here (if fitted, subtract)
    pval = 1 - stats.chi2.cdf(chi2_stat, dof)
    return chi2_stat, pval, counts, expected, bin_edges

# -------------------------
# Bootstrap CI
# -------------------------
def bootstrap_ci(samples, estimator_func, n_boot=2000, alpha=0.05):
    """
    estimator_func: function(samples) -> scalar
    returns percentile-based CI
    """
    n = len(samples)
    boots = []
    for _ in range(n_boot):
        resamp = np.random.choice(samples, size=n, replace=True)
        boots.append(estimator_func(resamp))
    boots = np.array(boots)
    lo = np.percentile(boots, 100 * (alpha/2))
    hi = np.percentile(boots, 100 * (1 - alpha/2))
    return lo, hi, boots

# -------------------------
# Monte-Carlo power study
# -------------------------
def power_study(n_trials, n_photons, x_range, quantum_pdf_fn, classical_pdf_fn,
                quantum_kwargs, classical_kwargs, test_fn, alpha=0.05):
    """
    Generates trials under quantum vs classical, computes test statistic p-values under test_fn,
    returns empirical Type I (false pos) and Type II (false neg) rates; also returns p-value arrays.
    test_fn(samples) -> p-value for null hypothesis 'samples come from classical model' (or whichever H0)
    We'll use classical as H0 to compute power to detect quantum.
    """
    pvals_q = []
    pvals_c = []
    for _ in range(n_trials):
        s_q = sample_from_pdf(quantum_pdf_fn, x_range, n_photons, **quantum_kwargs)
        s_c = sample_from_pdf(classical_pdf_fn, x_range, n_photons, **classical_kwargs)
        pvals_q.append(test_fn(s_q))
        pvals_c.append(test_fn(s_c))
    pvals_q = np.array(pvals_q)
    pvals_c = np.array(pvals_c)
    # power = fraction of quantum trials with p < alpha (reject H0 when data is quantum)
    power = np.mean(pvals_q < alpha)
    # Type I error rate under classical (should be approx alpha if test calibrated)
    type_I = np.mean(pvals_c < alpha)
    return {'power': power, 'type_I': type_I, 'pvals_q': pvals_q, 'pvals_c': pvals_c}

# -------------------------
# Example pipeline
# -------------------------
def run_example():
    np.random.seed(1)
    # experimental settings
    x_range = (-2.0, 2.0)
    n_photons = 1000

    # 1) single-slit (Gaussian-like) example
    q_mu = 0.0
    q_sigma = 0.25
    quantum_pdf = gaussian_pdf
    quantum_kwargs = {'mu': q_mu, 'sigma': q_sigma}

    # classical-noise-only model: assume narrow classical spot with additional broad gaussian camera noise
    # e.g., classical source at mu=0 with tiny intrinsic width, detector blur sigma_det
    c_mu = 0.0
    c_sigma_intr = 0.02  # extremely narrow classical source
    detector_noise_sigma = 0.18
    # classical model as convolution of narrow classical source + detector noise => approx gaussian with sqrt(sum variances)
    effective_sigma = math.sqrt(c_sigma_intr**2 + detector_noise_sigma**2)
    classical_pdf = gaussian_pdf
    classical_kwargs = {'mu': c_mu, 'sigma': effective_sigma}

    # Simulate quantum dataset and classical dataset
    samples_q = sample_from_pdf(quantum_pdf, x_range, n_photons, **quantum_kwargs)
    samples_c = sample_from_pdf(classical_pdf, x_range, n_photons, **classical_kwargs)

    # Add extra detector noise to 'measured' samples (mimics measurement imprecision)
    measured_q = add_detector_noise(samples_q, noise_type='gaussian', noise_param=0.02)
    measured_c = add_detector_noise(samples_c, noise_type='gaussian', noise_param=0.02)

    # Visualize histogram + theoretical overlay
    fig, ax = plt.subplots(1, 2, figsize=(12,5))
    bins = 50
    ax[0].hist(measured_q, bins=bins, range=x_range, density=True, alpha=0.6, label='measured quantum')
    xs = np.linspace(x_range[0], x_range[1], 1000)
    ax[0].plot(xs, gaussian_pdf(xs, **quantum_kwargs), label='theoretical quantum PDF', lw=2)
    ax[0].plot(xs, gaussian_pdf(xs, **classical_kwargs), label='classical model PDF', lw=1, ls='--')
    ax[0].legend()
    ax[0].set_title('Single-slit (Gaussian-like)')

    # KS test against theoretical quantum model
    D_q, p_q = ks_test_against_theory(measured_q, gaussian_pdf, x_range, quantum_kwargs)
    D_c, p_c = ks_test_against_theory(measured_c, gaussian_pdf, x_range, quantum_kwargs)

    ax[1].hist(measured_c, bins=bins, range=x_range, density=True, alpha=0.6, label='measured classical')
    ax[1].plot(xs, gaussian_pdf(xs, **quantum_kwargs), label='theoretical quantum PDF', lw=2)
    ax[1].plot(xs, gaussian_pdf(xs, **classical_kwargs), label='classical model PDF', lw=1, ls='--')
    ax[1].legend()
    ax[1].set_title('Classical-noise-only')

    plt.suptitle(f"KS p-values: measured quantum vs quantum-theory p={p_q:.3f}; measured classical vs quantum-theory p={p_c:.3f}")
    plt.tight_layout(rect=[0,0,1,0.95])
    plt.show()

    print("KS test (measured quantum compared to quantum-theory): D = {:.4f}, p = {:.4g}".format(D_q, p_q))
    print("KS test (measured classical compared to quantum-theory): D = {:.4f}, p = {:.4g}".format(D_c, p_c))

    # Chi-square test (binned)
    chi_q, pchi_q, counts_q, exp_q, bins_edges = chi2_test_binned(measured_q, gaussian_pdf, x_range, quantum_kwargs, n_bins=30)
    chi_c, pchi_c, counts_c, exp_c, _ = chi2_test_binned(measured_c, gaussian_pdf, x_range, quantum_kwargs, n_bins=30)
    print("\nChi-square test (measured quantum vs quantum-theory): chi2={:.2f}, p={:.4g}".format(chi_q, pchi_q))
    print("Chi-square test (measured classical vs quantum-theory): chi2={:.2f}, p={:.4g}".format(chi_c, pchi_c))

    # Bootstrap CI for sigma estimate (sample std)
    estimator_std = lambda s: np.std(s, ddof=1)
    lo_q, hi_q, boots_q = bootstrap_ci(measured_q, estimator_std, n_boot=2000)
    lo_c, hi_c, boots_c = bootstrap_ci(measured_c, estimator_std, n_boot=2000)
    print("\nBootstrap 95% CI for sample sigma (measured quantum): [{:.4f}, {:.4f}]".format(lo_q, hi_q))
    print("Bootstrap 95% CI for sample sigma (measured classical): [{:.4f}, {:.4f}]".format(lo_c, hi_c))

    # Monte Carlo power study of KS test: can we distinguish quantum from classical for given n_photons?
    # Use classical as H0: the test_fn returns p-value that samples come from classical distribution
    def ks_pval_against_classical(samples):
        return ks_test_against_theory(samples, gaussian_pdf, x_range, classical_kwargs)[1]

    res = power_study(n_trials=200, n_photons=n_photons, x_range=x_range,
                      quantum_pdf_fn=quantum_pdf, classical_pdf_fn=classical_pdf,
                      quantum_kwargs=quantum_kwargs, classical_kwargs=classical_kwargs,
                      test_fn=ks_pval_against_classical, alpha=0.05)
    print("\nKS-test power study (classical H0, quantum H1) with n_photons = {}: power = {:.3f}, type_I = {:.3f}".format(n_photons, res['power'], res['type_I']))

    # -------------------------
    # Double-slit example with fit to extract fringe k
    # -------------------------
    n_photons = 2000
    x_range = (-3.0, 3.0)
    ds_kwargs = {'mu': 0.0, 'sigma_env': 0.8, 'k': 8.0, 'contrast': 0.9, 'baseline': 0.01}
    # sample photons
    samples_ds = sample_from_pdf(double_slit_pdf, x_range, n_photons, **ds_kwargs)
    measured_ds = add_detector_noise(samples_ds, noise_type='gaussian', noise_param=0.03)
    # histogram and fit
    n_bins = 120
    counts, bin_edges = np.histogram(measured_ds, bins=n_bins, range=x_range)
    xs = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    # initial guess for parameters: A, mu, sigma_env, k, contrast, baseline
    p0 = [counts.max(), 0.0, 0.7, 7.5, 0.8, 1.0]
    try:
        popt, pcov = optimize.curve_fit(double_slit_model_for_fit, xs, counts, p0=p0, maxfev=20000)
        perr = np.sqrt(np.diag(pcov))
        print("\nDouble-slit fit results (counts fit):")
        print("A={:.2f} ± {:.2f}, mu={:.3f} ± {:.3f}, sigma_env={:.3f} ± {:.3f}, k={:.3f} ± {:.3f}, contrast={:.3f} ± {:.3f}, baseline={:.3f} ± {:.3f}".format(
            *(popt.tolist() + perr.tolist())
        ))
    except Exception as e:
        print("Fit failed:", e)
        popt = p0

    # Plot double-slit histogram and fitted model
    plt.figure(figsize=(10,5))
    plt.bar(xs, counts, width=(bin_edges[1]-bin_edges[0]), alpha=0.6, label='measured counts')
    model_counts = double_slit_model_for_fit(xs, *popt)
    plt.plot(xs, model_counts, lw=2, label='fitted model')
    plt.title('Double-slit measured counts and fitted model')
    plt.legend()
    plt.show()

    # Bootstrap CI for fitted k (fringe frequency) by bootstrap on photons -> histogram -> fit
    n_boot = 200
    k_estimates = []
    for i in tqdm(range(n_boot), desc="bootstrap fit k"):
        resamp = np.random.choice(measured_ds, size=len(measured_ds), replace=True)
        counts_b, bin_edges_b = np.histogram(resamp, bins=n_bins, range=x_range)
        xs_b = 0.5 * (bin_edges_b[:-1] + bin_edges_b[1:])
        try:
            popt_b, _ = optimize.curve_fit(double_slit_model_for_fit, xs_b, counts_b, p0=popt, maxfev=20000)
            k_estimates.append(popt_b[3])
        except:
            continue
    k_estimates = np.array(k_estimates)
    print("\nBootstrap k (fringe freq) estimate: mean = {:.3f}, 95% CI = [{:.3f}, {:.3f}], n_successful = {}".format(
        k_estimates.mean(), np.percentile(k_estimates, 2.5), np.percentile(k_estimates, 97.5), len(k_estimates)
    ))

    # Show distribution of bootstrap k
    plt.figure(figsize=(6,4))
    plt.hist(k_estimates, bins=30)
    plt.xlabel('k (fringe freq)')
    plt.title('Bootstrap distribution of fitted fringe frequency')
    plt.show()

if __name__ == "__main__":
    run_example()
