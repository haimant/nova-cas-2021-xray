"""
X-ray spectral fitting of Nova Cas 2021 (V1405 Cas) with Swift/XRT.

A pure-Python re-implementation of the standard XSPEC workflow:
load PHA/RMF/ARF -> fold the model through the instrument response ->
fit with the Cash statistic -> profile-likelihood errors -> absorbed and
unabsorbed flux with Monte-Carlo errors -> luminosity -> Monte-Carlo
goodness-of-fit.

Models: phabs*powerlaw, phabs*bknpower, phabs*(approx. thermal + powerlaw).
Absorption uses the Morrison & McCammon (1983) cross-sections (XSPEC phabs/wabs).

Author: Haimant Ishan (University of Padova)
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import minimize, differential_evolution, brentq
from scipy.interpolate import interp1d
from scipy.stats import chi2 as chi2_dist
import os
import argparse
import warnings
warnings.filterwarnings('ignore')

OUTDIR = 'figures'


# ─────────────────────────────────────────────
# FILE LOADING
# ─────────────────────────────────────────────

def load_pha(filename):
    """Load a PHA (Type I) spectrum file."""
    info = {}
    with fits.open(filename) as hdul:
        print(f"Extensions in {filename}:")
        for i, ext in enumerate(hdul):
            cols = ext.columns.names if hasattr(ext, 'columns') else 'N/A'
            print(f"  [{i}] {ext.name}  columns: {cols}")

        spec_ext = None
        for ext in hdul:
            if hasattr(ext, 'columns') and 'CHANNEL' in ext.columns.names:
                spec_ext = ext
                break
        if spec_ext is None:
            spec_ext = hdul[1]

        spec_hdr = spec_ext.header
        spec_data = spec_ext.data
        info['channels'] = spec_data['CHANNEL']

        if 'COUNTS' in spec_data.columns.names:
            info['counts'] = spec_data['COUNTS'].astype(float)
        elif 'RATE' in spec_data.columns.names:
            exp = spec_hdr.get('EXPOSURE', spec_hdr.get('ONTIME', 1.0))
            info['counts'] = spec_data['RATE'].astype(float) * exp
        else:
            raise ValueError(f"No COUNTS or RATE column. Columns: {spec_data.columns.names}")

        info['quality'] = (spec_data['QUALITY'] if 'QUALITY' in spec_data.columns.names
                           else np.zeros(len(info['channels']), dtype=int))
        info['grouping'] = (spec_data['GROUPING'] if 'GROUPING' in spec_data.columns.names
                            else np.ones(len(info['channels']), dtype=int))
        info['exposure'] = spec_hdr.get('EXPOSURE', spec_hdr.get('ONTIME', 1.0))
        info['rmffile'] = os.path.basename(
            (spec_hdr.get('RESPFILE', '') or spec_hdr.get('RMF_FILE', '') or '').strip())
        info['arffile'] = os.path.basename(
            (spec_hdr.get('ANCRFILE', '') or spec_hdr.get('ARF_FILE', '') or '').strip())

        info['emin'], info['emax'] = None, None
        for ext in hdul:
            if hasattr(ext, 'name') and ext.name == 'EBOUNDS':
                info['emin'] = ext.data['E_MIN'].astype(float)
                info['emax'] = ext.data['E_MAX'].astype(float)
                break

    print(f"\nLoaded PHA: {filename}")
    print(f"  Channels: {len(info['channels'])},  Exposure: {info['exposure']:.1f} s")
    print(f"  Total counts: {np.sum(info['counts']):.0f}")
    print(f"  RMF: '{info['rmffile']}',  ARF: '{info['arffile']}'")
    return info


def load_rmf(filename):
    """Load an RMF (Redistribution Matrix File)."""
    rmf = {}
    with fits.open(filename) as hdul:
        print(f"\nExtensions in {filename}:")
        for i, ext in enumerate(hdul):
            print(f"  [{i}] {ext.name}")

        matrix_ext, ebounds_ext = None, None
        for ext in hdul:
            name = getattr(ext, 'name', '')
            if name in ('MATRIX', 'SPECRESP MATRIX'):
                matrix_ext = ext
            elif name == 'EBOUNDS':
                ebounds_ext = ext

        if matrix_ext is None:
            raise ValueError(f"No MATRIX extension in {filename}")

        mdata = matrix_ext.data
        mhdr = matrix_ext.header
        rmf['energ_lo'] = mdata['ENERG_LO'].astype(float)
        rmf['energ_hi'] = mdata['ENERG_HI'].astype(float)
        rmf['n_energy'] = len(rmf['energ_lo'])

        n_chan = mhdr.get('DETCHANS', 0)
        if n_chan == 0 and ebounds_ext is not None:
            n_chan = len(ebounds_ext.data)
        rmf['n_chan'] = n_chan

        # Channel offset
        chan_offset = 0
        for col_idx, col_name in enumerate(mdata.columns.names):
            if col_name == 'F_CHAN':
                chan_offset = mhdr.get(f'TLMIN{col_idx + 1}', 0)
                break

        n_grp = mdata['N_GRP']
        f_chan = mdata['F_CHAN']
        n_chan_arr = mdata['N_CHAN']
        matrix_col = mdata['MATRIX']
        full_matrix = np.zeros((rmf['n_energy'], n_chan))

        for i in range(rmf['n_energy']):
            if n_grp[i] == 0:
                continue
            fc = np.atleast_1d(f_chan[i])
            nc = np.atleast_1d(n_chan_arr[i])
            mat = np.atleast_1d(matrix_col[i])
            idx = 0
            for g in range(int(n_grp[i])):
                start = int(fc[g]) - chan_offset
                num = int(nc[g])
                for j in range(num):
                    col = start + j
                    if 0 <= col < n_chan and idx < len(mat):
                        full_matrix[i, col] = mat[idx]
                    idx += 1

        rmf['matrix'] = full_matrix

        if ebounds_ext is not None:
            rmf['ch_emin'] = ebounds_ext.data['E_MIN'].astype(float)
            rmf['ch_emax'] = ebounds_ext.data['E_MAX'].astype(float)
        else:
            rmf['ch_emin'] = np.linspace(rmf['energ_lo'][0], rmf['energ_hi'][-1], n_chan)
            de = rmf['ch_emin'][1] - rmf['ch_emin'][0]
            rmf['ch_emax'] = rmf['ch_emin'] + de

    print(f"Loaded RMF: {filename}  ({rmf['n_energy']} energy × {rmf['n_chan']} channels)")
    return rmf


def load_arf(filename):
    """Load an ARF (Ancillary Response File)."""
    arf = {}
    with fits.open(filename) as hdul:
        for ext in hdul:
            if getattr(ext, 'name', '') == 'SPECRESP':
                arf['energ_lo'] = ext.data['ENERG_LO'].astype(float)
                arf['energ_hi'] = ext.data['ENERG_HI'].astype(float)
                arf['specresp'] = ext.data['SPECRESP'].astype(float)
                break
    if 'specresp' not in arf:
        raise ValueError(f"No SPECRESP extension in {filename}")
    print(f"Loaded ARF: {filename}  (max area: {np.max(arf['specresp']):.1f} cm²)")
    return arf


def find_response_files(pha_info, pha_path):
    """Try to locate RMF and ARF files near the PHA file."""
    pha_dir = os.path.dirname(os.path.abspath(pha_path))
    cwd = os.getcwd()
    search_dirs = list(set([pha_dir, cwd]))
    base = os.path.splitext(os.path.basename(pha_path))[0]

    def _find(ref_name, extensions):
        candidates = [ref_name] if ref_name else []
        candidates += [f"{base}{ext}" for ext in extensions]
        for c in candidates:
            if not c: continue
            for d in search_dirs:
                full = os.path.join(d, c)
                if os.path.exists(full):
                    return full
        # Brute force
        for d in search_dirs:
            for f in os.listdir(d):
                if any(f.lower().endswith(ext) for ext in extensions):
                    print(f"  Auto-detected: {f}")
                    return os.path.join(d, f)
        return None

    rmf = _find(pha_info['rmffile'], ['.rmf', '.rsp'])
    arf = _find(pha_info['arffile'], ['.arf'])
    return rmf, arf


# ─────────────────────────────────────────────
# PHYSICAL MODELS
# ─────────────────────────────────────────────

def phabs_cross_section(energy_keV):
    """Morrison & McCammon (1983) photoelectric cross-section.
    Returns sigma in 10^-24 cm^2 per H atom."""
    E = np.asarray(energy_keV, dtype=float)
    sigma = np.zeros_like(E)
    mm = [
        [0.030,0.100,17.3,608.1,-2150.0], [0.100,0.284,34.6,267.9,-476.1],
        [0.284,0.400,78.1,18.8,4.3],      [0.400,0.532,71.4,66.8,-51.4],
        [0.532,0.707,95.5,145.8,-61.1],   [0.707,0.867,308.9,-380.6,294.0],
        [0.867,1.303,120.6,169.3,-47.7],  [1.303,1.840,141.3,146.8,-31.5],
        [1.840,2.471,202.7,104.7,-17.0],  [2.471,3.210,342.7,18.7,0.0],
        [3.210,4.038,352.2,18.7,0.0],     [4.038,7.111,433.9,-2.4,0.75],
        [7.111,8.331,629.0,30.9,0.0],     [8.331,10.00,701.2,25.2,0.0],
    ]
    for el, eh, c0, c1, c2 in mm:
        m = (E >= el) & (E < eh)
        if np.any(m):
            sigma[m] = (c0 + c1*E[m] + c2*E[m]**2) * E[m]**(-3)
    m = E >= 10.0
    if np.any(m):
        sigma[m] = (701.2+25.2*10)*10**(-3) * (E[m]/10)**(-3)
    return sigma


def phabs(energies, nH):
    """Photoelectric absorption.  nH in 10^22 cm^-2."""
    return np.exp(-nH * phabs_cross_section(energies) * 1e-2)


def powerlaw_model(energies, params):
    """phabs*powerlaw.  params = [nH, norm, Gamma]"""
    nH, norm, gamma = params
    return phabs(energies, nH) * norm * (energies / 1.0)**(-gamma)


def bknpower_model(energies, params):
    """phabs*bknpower.  params = [nH, norm, G1, Ebreak, G2]"""
    nH, norm, g1, eb, g2 = params
    flux = np.where(energies <= eb,
                    norm * (energies/1.0)**(-g1),
                    norm * (eb/1.0)**(g2-g1) * (energies/1.0)**(-g2))
    return phabs(energies, nH) * flux


def apec_approx(energies, kT):
    """SIMPLIFIED thermal component, NOT the real APEC model.

    An exp(-E/kT) continuum plus three fixed Gaussian bumps near the
    O VII/O VIII and Fe-L energies. It only mimics the overall shape of a
    ~0.5-1 keV optically thin plasma; for publication-quality kT and
    abundances use XSPEC or Sherpa with the real APEC tables.
    """
    cont = np.exp(-energies/kT) / np.sqrt(energies*kT + 1e-30)
    lines = (0.3*np.exp(-0.5*((energies-0.85)/0.05)**2)
           + 0.2*np.exp(-0.5*((energies-0.57)/0.03)**2)
           + 0.15*np.exp(-0.5*((energies-0.65)/0.03)**2))
    if kT > 2.0:
        lines += 0.1*np.exp(-0.5*((energies-6.4)/0.05)**2)
    return cont + lines


def thermal_pl_model(energies, params):
    """phabs*(approx. thermal + powerlaw).  params = [nH, pl_norm, Gamma, apec_norm, kT]"""
    nH, pl_norm, gamma, apec_norm, kT = params
    return phabs(energies, nH) * (
        pl_norm * (energies/1.0)**(-gamma)
        + apec_norm * apec_approx(energies, kT))


# ─────────────────────────────────────────────
# RESPONSE FOLDING
# ─────────────────────────────────────────────

def fold_model(model_flux, rmf, arf=None, exposure=1.0):
    """Fold photon spectrum through instrument response → predicted counts."""
    de = rmf['energ_hi'] - rmf['energ_lo']
    if arf is not None:
        arf_emid = (arf['energ_lo'] + arf['energ_hi']) / 2.0
        rmf_emid = (rmf['energ_lo'] + rmf['energ_hi']) / 2.0
        if len(arf_emid) != len(rmf_emid) or not np.allclose(arf_emid, rmf_emid, rtol=0.01):
            area = interp1d(arf_emid, arf['specresp'], bounds_error=False, fill_value=0.0)(rmf_emid)
        else:
            area = arf['specresp']
    else:
        area = np.ones(rmf['n_energy'])
    return np.maximum(rmf['matrix'].T @ (model_flux * area * de * exposure), 0.0)


# ─────────────────────────────────────────────
# FIT STATISTIC
# ─────────────────────────────────────────────

def cstat(params, model_func, rmf, arf, counts, exposure,
          mask=None, bounds=None):
    """Modified Cash statistic for Poisson data."""
    if bounds is not None:
        for i, (lo, hi) in enumerate(bounds):
            if params[i] < lo or params[i] > hi:
                return 1e10
    emid = (rmf['energ_lo'] + rmf['energ_hi']) / 2.0
    model_cts = fold_model(model_func(emid, params), rmf, arf, exposure)
    if mask is not None:
        m, n = model_cts[mask], counts[mask]
    else:
        m, n = model_cts, counts
    m = np.maximum(m, 1e-20)
    c = 2.0 * np.sum(m - n)
    good = n > 0
    c += 2.0 * np.sum(n[good] * np.log(n[good] / m[good]))
    return c


# ─────────────────────────────────────────────
# REBINNING FOR PLOT
# ─────────────────────────────────────────────

def rebin_for_plot(emin, emax, counts, model_counts=None,
                   min_sigma=2.0, max_bins=200):
    """Significance-based rebinning (like XSPEC setplot rebin)."""
    n = len(counts)
    out = {'emin':[], 'emax':[], 'emid':[], 'de':[], 'counts':[], 'model':[]}
    i = 0
    while i < n:
        c_sum, m_sum, e_lo = 0.0, 0.0, emin[i]
        j = i
        while j < n and j - i < max_bins:
            c_sum += counts[j]
            if model_counts is not None: m_sum += model_counts[j]
            j += 1
            if np.sqrt(c_sum) >= min_sigma: break
        out['emin'].append(e_lo)
        out['emax'].append(emax[j-1])
        out['emid'].append((e_lo + emax[j-1])/2)
        out['de'].append(emax[j-1] - e_lo)
        out['counts'].append(c_sum)
        out['model'].append(m_sum)
        i = j
    return {k: np.array(v) for k, v in out.items()}


# ─────────────────────────────────────────────
# FIT AND PLOT
# ─────────────────────────────────────────────

def fit_and_plot(pha_file, rmf_file=None, arf_file=None,
                 model_name='powerlaw', energy_range=(0.3, 10.0),
                 rebin_sigma=2.0, rebin_max=200,
                 frozen_nH=None):
    """
    Full pipeline: load → fit → plot.
    Set frozen_nH to freeze the absorption column (like XSPEC freeze 1).
    """
    # --- Load ---
    pha = load_pha(pha_file)
    if rmf_file is None or arf_file is None:
        fr, fa = find_response_files(pha, pha_file)
        rmf_file = rmf_file or fr
        arf_file = arf_file or fa
    if rmf_file is None:
        raise FileNotFoundError(
            f"Cannot find RMF! PHA header says: '{pha['rmffile']}'\n"
            "Put the .rmf file next to the .pha file or pass --rmf.")
    rmf = load_rmf(rmf_file)
    arf = load_arf(arf_file) if arf_file else None

    counts = pha['counts']
    exposure = pha['exposure']
    quality = pha['quality']
    ch_emin, ch_emax = rmf['ch_emin'], rmf['ch_emax']
    ch_emid = (ch_emin + ch_emax) / 2.0

    mask = (ch_emid >= energy_range[0]) & (ch_emid <= energy_range[1]) & (quality == 0)
    n_ch = int(np.sum(mask))
    print(f"\nEnergy: {energy_range[0]:.1f}–{energy_range[1]:.1f} keV")
    print(f"Active channels: {n_ch},  Total counts: {np.sum(counts[mask]):.0f}")

    # --- Model selection ---
    models = {
        'powerlaw': {
            'func': powerlaw_model,
            'p0': [0.708, 1e-3, 1.8],
            'bounds': [(0.001, 50), (1e-8, 1.0), (0.1, 5.0)],
            'names': ['nH (10²²)', 'Norm', 'Γ'],
        },
        'bknpower': {
            'func': bknpower_model,
            'p0': [0.708, 1e-3, 1.5, 2.0, 2.5],
            'bounds': [(0.001, 50), (1e-8, 1.0), (0.1, 5.0), (0.5, 8.0), (0.1, 5.0)],
            'names': ['nH (10²²)', 'Norm', 'Γ₁', 'E_break', 'Γ₂'],
        },
        'thermal_pl': {
            'func': thermal_pl_model,
            'p0': [0.708, 1e-4, 1.8, 1e-4, 0.6],
            'bounds': [(0.001, 50), (1e-8, 1.0), (0.1, 5.0), (1e-8, 1.0), (0.1, 10.0)],
            'names': ['nH (10²²)', 'PL Norm', 'Γ', 'APEC Norm', 'kT (keV)'],
        },
    }
    cfg = models[model_name]
    model_func = cfg['func']
    param_bounds = list(cfg['bounds'])
    param_names = list(cfg['names'])

    # Freeze nH if requested (like XSPEC freeze 1)
    frozen_params = {}
    if frozen_nH is not None:
        frozen_params[0] = frozen_nH
        cfg['p0'][0] = frozen_nH
        param_bounds[0] = (frozen_nH - 1e-10, frozen_nH + 1e-10)
        print(f"\n*** nH FROZEN at {frozen_nH} × 10²² cm⁻² ***")

    print(f"Model: phabs × {model_name}")

    # --- Fit ---
    print("\nStage 1: Global search (differential evolution)...")
    de_res = differential_evolution(
        cstat, bounds=param_bounds,
        args=(model_func, rmf, arf, counts, exposure, mask, None),
        seed=42, maxiter=300, tol=1e-5, polish=False)
    print(f"  C-stat: {de_res.fun:.2f}")

    print("Stage 2: Local refinement...")
    result = minimize(cstat, de_res.x,
        args=(model_func, rmf, arf, counts, exposure, mask, param_bounds),
        method='L-BFGS-B', bounds=param_bounds, options={'maxiter': 2000})

    bp = result.x
    for i, v in frozen_params.items():   # pin frozen values exactly
        bp[i] = v
    c_val = cstat(bp, model_func, rmf, arf, counts, exposure, mask, None)
    n_free = sum(1 for i in range(len(bp)) if i not in frozen_params)
    dof = n_ch - n_free

    print(f"\n{'='*55}")
    print(f"  FIT RESULTS   C-stat = {c_val:.2f} / {dof} dof")
    print(f"  Reduced C-stat = {c_val/dof:.3f}")
    print(f"{'='*55}")
    for i, (nm, val) in enumerate(zip(param_names, bp)):
        frozen_tag = " [FROZEN]" if i in frozen_params else ""
        fmt = '.2e' if 'Norm' in nm else '.4f'
        print(f"  {nm:15s} = {val:{fmt}}{frozen_tag}")
    print()

    # --- Model counts ---
    emid = (rmf['energ_lo'] + rmf['energ_hi']) / 2.0
    model_cts = fold_model(model_func(emid, bp), rmf, arf, exposure)

    # --- Rebin & plot ---
    rb = rebin_for_plot(ch_emin[mask], ch_emax[mask], counts[mask],
                        model_cts[mask], rebin_sigma, rebin_max)
    rb['data_rate'] = rb['counts'] / (exposure * rb['de'])
    rb['data_rate_err'] = np.sqrt(np.maximum(rb['counts'], 1.0)) / (exposure * rb['de'])
    rb['model_rate'] = rb['model'] / (exposure * rb['de'])
    rb['resid'] = (rb['counts'] - rb['model']) / np.maximum(np.sqrt(rb['counts']), 1.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9), sharex=True,
                                    gridspec_kw={'height_ratios': [3, 1]})
    fig.subplots_adjust(hspace=0.05)

    xerr_lo = rb['emid'] - rb['emin']
    xerr_hi = rb['emax'] - rb['emid']

    ax1.errorbar(rb['emid'], rb['data_rate'], xerr=[xerr_lo, xerr_hi],
                 yerr=rb['data_rate_err'], fmt='none', ecolor='black',
                 elinewidth=1.0, capsize=0, label='Data', zorder=2)
    for i in range(len(rb['emin'])):
        ax1.plot([rb['emin'][i], rb['emax'][i]],
                 [rb['model_rate'][i]]*2, color='red', lw=1.5, zorder=3)
        if i > 0:
            ax1.plot([rb['emin'][i]]*2,
                     [rb['model_rate'][i-1], rb['model_rate'][i]],
                     color='red', lw=1.0, zorder=3)
    ax1.plot([], [], 'r-', lw=1.5, label=f'phabs×{model_name}')

    ax1.set_yscale('log'); ax1.set_xscale('log')
    ax1.set_ylabel('counts s$^{-1}$ keV$^{-1}$', fontsize=13)
    ax1.set_title('Nova Cas 2021 — X-ray Spectrum', fontsize=14)
    ax1.legend(fontsize=11); ax1.grid(True, alpha=0.2, which='both')
    ax1.set_xlim(energy_range)
    good = rb['data_rate'] > 0
    if np.any(good):
        ax1.set_ylim(0.3*np.min(rb['data_rate'][good]), 3*np.max(rb['data_rate'][good]))

    ptxt = f"C-stat = {c_val:.1f} / {dof} dof\n"
    for i, (nm, val) in enumerate(zip(param_names, bp)):
        tag = " [F]" if i in frozen_params else ""
        fmt = '.2e' if 'Norm' in nm else '.3f'
        ptxt += f"{nm} = {val:{fmt}}{tag}\n"
    ax1.text(0.97, 0.97, ptxt.strip(), transform=ax1.transAxes, fontsize=9,
             va='top', ha='right', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    ax2.errorbar(rb['emid'], rb['resid'], xerr=[xerr_lo, xerr_hi],
                 yerr=np.ones_like(rb['resid']), fmt='none', ecolor='black',
                 elinewidth=1.0, capsize=0)
    ax2.axhline(0, color='red', lw=1)
    ax2.axhline(2, color='gray', lw=0.5, ls='--', alpha=0.5)
    ax2.axhline(-2, color='gray', lw=0.5, ls='--', alpha=0.5)
    ax2.set_xlabel('Energy (keV)', fontsize=13)
    ax2.set_ylabel('Residual (σ)', fontsize=13)
    ax2.set_xscale('log'); ax2.grid(True, alpha=0.2, which='both'); ax2.set_ylim(-5, 5)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'nova_cas_2021_spectrum.png'), dpi=150, bbox_inches='tight')
    print("Saved: nova_cas_2021_spectrum.png")
    plt.close(fig)

    return {
        'best_params': bp, 'cstat': c_val, 'dof': dof,
        'param_names': param_names, 'param_bounds': param_bounds,
        'frozen_params': frozen_params,
        'model_func': model_func, 'model_name': model_name,
        'rmf': rmf, 'arf': arf, 'counts': counts,
        'exposure': exposure, 'mask': mask, 'energy_range': energy_range,
    }


# ─────────────────────────────────────────────
# CONFIDENCE INTERVALS (XSPEC "error")
# ─────────────────────────────────────────────

def compute_confidence_interval(ctx, param_index, confidence=0.90,
                                 n_steps=30, verbose=True):
    """
    Profile likelihood confidence interval for one parameter.
    Like XSPEC "error <param_number>".
    Fixes the parameter, re-fits the rest, finds ΔC-stat = threshold.
    """
    delta_threshold = chi2_dist.ppf(confidence, df=1)

    bp = ctx['best_params'].copy()
    c_best = ctx['cstat']
    bounds = list(ctx['param_bounds'])
    model_func, rmf, arf = ctx['model_func'], ctx['rmf'], ctx['arf']
    counts, exposure, mask = ctx['counts'], ctx['exposure'], ctx['mask']
    frozen = ctx.get('frozen_params', {})
    n_params = len(bp)
    p_best = bp[param_index]

    if param_index in frozen:
        if verbose:
            print(f"\n  Parameter {param_index+1} ({ctx['param_names'][param_index]}) "
                  f"is FROZEN — no error to compute.")
        return {
            'param_index': param_index, 'param_name': ctx['param_names'][param_index],
            'best': p_best, 'lo': p_best, 'hi': p_best,
            'delta_lo': 0.0, 'delta_hi': 0.0,
            'confidence': confidence, 'frozen': True,
        }

    if verbose:
        print(f"\nProfiling parameter {param_index+1}: "
              f"{ctx['param_names'][param_index]}  (best = {p_best:.6e})")
        print(f"  ΔC-stat threshold: {delta_threshold:.3f}")

    def profile_cstat(val):
        p_init = bp.copy(); p_init[param_index] = val
        free_idx = [i for i in range(n_params) if i != param_index]
        if not free_idx:
            return cstat(p_init, model_func, rmf, arf, counts, exposure, mask, bounds) - c_best
        red_bounds = [bounds[i] for i in free_idx]
        def red_obj(rp):
            full = np.empty(n_params); j = 0
            for i in range(n_params):
                if i == param_index: full[i] = val
                else: full[i] = rp[j]; j += 1
            return cstat(full, model_func, rmf, arf, counts, exposure, mask, bounds)
        red_p0 = [bp[i] for i in free_idx]
        res = minimize(red_obj, red_p0, method='L-BFGS-B', bounds=red_bounds,
                       options={'maxiter': 500})
        return res.fun - c_best

    p_lo_bound, p_hi_bound = bounds[param_index]

    # Search downward
    lo_vals = np.linspace(p_best, p_lo_bound, n_steps+1)[1:]
    p_lo = p_lo_bound
    for val in lo_vals:
        if profile_cstat(val) >= delta_threshold:
            idx = np.where(lo_vals == val)[0][0]
            a = lo_vals[idx-1] if idx > 0 else p_best
            try: p_lo = brentq(lambda v: profile_cstat(v)-delta_threshold,
                               a, val, xtol=abs(p_best)*1e-4+1e-10)
            except ValueError: p_lo = val
            break

    # Search upward
    hi_vals = np.linspace(p_best, p_hi_bound, n_steps+1)[1:]
    p_hi = p_hi_bound
    for val in hi_vals:
        if profile_cstat(val) >= delta_threshold:
            idx = np.where(hi_vals == val)[0][0]
            a = hi_vals[idx-1] if idx > 0 else p_best
            try: p_hi = brentq(lambda v: profile_cstat(v)-delta_threshold,
                               a, val, xtol=abs(p_best)*1e-4+1e-10)
            except ValueError: p_hi = val
            break

    d_lo, d_hi = p_lo - p_best, p_hi - p_best
    if verbose:
        print(f"  {confidence*100:.0f}% range: {p_lo:.6e}  to  {p_hi:.6e}")
        print(f"  Δ = ({d_lo:+.6e}, {d_hi:+.6e})")

    return {
        'param_index': param_index, 'param_name': ctx['param_names'][param_index],
        'best': p_best, 'lo': p_lo, 'hi': p_hi,
        'delta_lo': d_lo, 'delta_hi': d_hi,
        'confidence': confidence, 'frozen': False,
    }


def compute_all_errors(ctx, param_indices=None, confidence=0.90):
    """Compute confidence intervals for multiple params (XSPEC "error 2-3")."""
    if param_indices is None:
        param_indices = list(range(len(ctx['best_params'])))

    frozen = ctx.get('frozen_params', {})
    threshold = chi2_dist.ppf(confidence, 1)
    print("=" * 60)
    print(f"  CONFIDENCE INTERVALS ({confidence*100:.0f}%,  ΔC-stat = {threshold:.3f})")
    print("=" * 60)

    results = []
    for idx in param_indices:
        r = compute_confidence_interval(ctx, idx, confidence=confidence)
        results.append(r)

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Parameter':<15s}  {'Best':>12s}  {'−err':>12s}  {'+err':>12s}")
    print(f"  {'-'*15}  {'-'*12}  {'-'*12}  {'-'*12}")
    for r in results:
        if r.get('frozen'):
            print(f"  {r['param_name']:<15s}  {'FROZEN':>12s}")
        elif abs(r['best']) > 0.01:
            print(f"  {r['param_name']:<15s}  {r['best']:12.4f}  "
                  f"{r['delta_lo']:+12.4f}  {r['delta_hi']:+12.4f}")
        else:
            print(f"  {r['param_name']:<15s}  {r['best']:12.4e}  "
                  f"{r['delta_lo']:+12.4e}  {r['delta_hi']:+12.4e}")
    print()
    return results


# ─────────────────────────────────────────────
# FLUX MEASUREMENT (XSPEC "flux" / "cflux")
# ─────────────────────────────────────────────

def compute_flux(ctx, emin=0.2, emax=2.0, absorbed=True, n_energy=1000):
    """Compute model flux in an energy band (like XSPEC flux)."""
    bp = ctx['best_params']
    model_func = ctx['model_func']
    energies = np.logspace(np.log10(emin), np.log10(emax), n_energy)
    de = np.diff(energies)
    emid = (energies[:-1] + energies[1:]) / 2.0

    flux_density = model_func(emid, bp)
    if not absorbed:
        trans = np.maximum(phabs(emid, bp[0]), 1e-30)
        flux_density = flux_density / trans

    photon_flux = np.sum(flux_density * de)
    keV_to_erg = 1.602e-9
    energy_flux = np.sum(emid * flux_density * de) * keV_to_erg

    return {
        'emin': emin, 'emax': emax, 'absorbed': absorbed,
        'photon_flux': photon_flux, 'energy_flux_erg': energy_flux,
        'log10_flux': np.log10(energy_flux) if energy_flux > 0 else -99,
    }


def compute_flux_with_errors(ctx, emin=0.2, emax=2.0, absorbed=True,
                              confidence=0.90, n_samples=500):
    """Flux with uncertainty via MC parameter sampling (like XSPEC cflux)."""
    bp = ctx['best_params'].copy()
    bounds = ctx['param_bounds']
    frozen = ctx.get('frozen_params', {})
    n_params = len(bp)

    flux_best = compute_flux(ctx, emin, emax, absorbed)
    print(f"\nComputing flux uncertainties (MC, {n_samples} samples)...")

    # Get parameter sigmas from profile likelihood
    sigmas = np.zeros(n_params)
    for i in range(n_params):
        if i in frozen:
            sigmas[i] = 0.0
            continue
        r = compute_confidence_interval(ctx, i, confidence=confidence, verbose=False)
        scale = np.sqrt(chi2_dist.ppf(confidence, 1))
        sigmas[i] = (abs(r['delta_lo']) + abs(r['delta_hi'])) / (2 * scale)

    flux_samples = []
    for _ in range(n_samples):
        p_trial = bp + np.random.randn(n_params) * sigmas
        for i in frozen:
            p_trial[i] = frozen[i]  # keep frozen params fixed
        for i in range(n_params):
            p_trial[i] = np.clip(p_trial[i], bounds[i][0], bounds[i][1])
        ctx_trial = dict(ctx); ctx_trial['best_params'] = p_trial
        try:
            f = compute_flux(ctx_trial, emin, emax, absorbed, n_energy=500)
            if f['energy_flux_erg'] > 0:
                flux_samples.append(f['energy_flux_erg'])
        except Exception:
            pass

    flux_arr = np.array(flux_samples)
    lo_pct, hi_pct = (1-confidence)/2*100, (1+confidence)/2*100
    flux_lo = np.percentile(flux_arr, lo_pct)
    flux_hi = np.percentile(flux_arr, hi_pct)

    log_b = flux_best['log10_flux']
    log_lo = np.log10(flux_lo) if flux_lo > 0 else -99
    log_hi = np.log10(flux_hi) if flux_hi > 0 else -99
    tag = "Absorbed" if absorbed else "Unabsorbed"

    print(f"\n{'='*60}")
    print(f"  {tag.upper()} FLUX  ({emin:.1f}–{emax:.1f} keV)")
    print(f"{'='*60}")
    print(f"  Photon flux:  {flux_best['photon_flux']:.4e} photons/cm²/s")
    print(f"  Energy flux:  {flux_best['energy_flux_erg']:.4e} erg/cm²/s")
    print(f"  log₁₀(flux):  {log_b:.4f}")
    print(f"  {confidence*100:.0f}% range:   {log_lo:.4f} to {log_hi:.4f}")
    print(f"  Δlog₁₀:       ({log_lo-log_b:+.4f}, {log_hi-log_b:+.4f})")
    print()

    return {
        'emin': emin, 'emax': emax, 'absorbed': absorbed,
        'flux_best': flux_best['energy_flux_erg'],
        'flux_lo': flux_lo, 'flux_hi': flux_hi,
        'log10_best': log_b, 'log10_lo': log_lo, 'log10_hi': log_hi,
        'photon_flux': flux_best['photon_flux'],
    }


# ─────────────────────────────────────────────
# LUMINOSITY  (L = 4πD²F)
# ─────────────────────────────────────────────

def compute_luminosity(flux_result, distance_Mpc=None, redshift=None):
    """Convert flux to luminosity.  L = 4πD²F."""
    if distance_Mpc is None and redshift is None:
        raise ValueError("Provide distance_Mpc or redshift")
    if distance_Mpc is None:
        distance_Mpc = 3.0e5 * redshift / 70.0  # H0=70

    D_cm = distance_Mpc * 3.0857e24  # 1 Mpc = 3.0857e24 cm
    F, F_lo, F_hi = flux_result['flux_best'], flux_result['flux_lo'], flux_result['flux_hi']
    L = 4*np.pi*D_cm**2 * F
    L_lo = 4*np.pi*D_cm**2 * F_lo
    L_hi = 4*np.pi*D_cm**2 * F_hi
    tag = "Absorbed" if flux_result['absorbed'] else "Unabsorbed"

    print(f"\n{'='*60}")
    print(f"  {tag.upper()} LUMINOSITY  ({flux_result['emin']:.1f}–{flux_result['emax']:.1f} keV)")
    print(f"{'='*60}")
    print(f"  Distance:  {distance_Mpc} Mpc  =  {distance_Mpc*1e3:.1f} kpc  =  {D_cm:.3e} cm")
    print(f"  L = 4πD²F")
    print(f"  L_best:    {L:.4e} erg/s")
    print(f"  L_range:   {L_lo:.4e}  to  {L_hi:.4e} erg/s")
    print(f"  log₁₀(L):  {np.log10(L):.2f}")
    print()
    return {'L': L, 'L_lo': L_lo, 'L_hi': L_hi,
            'distance_Mpc': distance_Mpc, 'log10_L': np.log10(L)}



def goodness_of_fit(ctx, n_simulations=1000, min_sigma=2.0, max_bins=200):
    """
    Monte Carlo goodness-of-fit test on REBINNED data.
    Equivalent to XSPEC "goodness <n_simulations>".

    Uses chi-squared on rebinned data (same rebinning as the plot)
    so the test reflects what you actually see in the spectrum figure.

    1. Rebin observed data + model (significance-based, like setplot rebin)
    2. Compute chi² on the rebinned bins
    3. For each simulation: draw Poisson counts, rebin, compute chi²
    4. Compare: what fraction of simulated chi² < observed chi²?
    """
    bp = ctx['best_params']
    model_func = ctx['model_func']
    rmf, arf = ctx['rmf'], ctx['arf']
    counts = ctx['counts']
    exposure = ctx['exposure']
    mask = ctx['mask']

    # Predicted model counts per channel
    emid = (rmf['energ_lo'] + rmf['energ_hi']) / 2.0
    model_flux = model_func(emid, bp)
    model_counts = fold_model(model_flux, rmf, arf, exposure)

    ch_emin = rmf['ch_emin']
    ch_emax = rmf['ch_emax']

    # --- Rebin the observed data (same as the plot) ---
    rb = rebin_for_plot(ch_emin[mask], ch_emax[mask],
                        counts[mask], model_counts[mask],
                        min_sigma=min_sigma, max_bins=max_bins)

    n_bins = len(rb['counts'])
    n_free = sum(1 for i in range(len(bp))
                 if i not in ctx.get('frozen_params', {}))

    # Chi² on rebinned data (Gehrels variance for low counts)
    def rebinned_chi2(obs_counts, mod_counts):
        sigma = 1.0 + np.sqrt(obs_counts + 0.75)
        return np.sum((obs_counts - mod_counts)**2 / sigma**2)

    chi2_observed = rebinned_chi2(rb['counts'], rb['model'])
    dof = n_bins - n_free

    print(f"Rebinned to {n_bins} bins (min {min_sigma}σ, max {max_bins} ch)")
    print(f"Observed χ² = {chi2_observed:.2f}  (dof = {dof})")
    print(f"Reduced χ² = {chi2_observed/dof:.3f}")
    print(f"\nRunning {n_simulations} Monte Carlo simulations...")

    sim_chi2s = []

    for i in range(n_simulations):
        if (i + 1) % 200 == 0:
            print(f"  Simulation {i+1}/{n_simulations}...")

        # Draw fake data from the model (Poisson per channel)
        fake_counts = np.random.poisson(
            np.maximum(model_counts, 0)).astype(float)

        # Rebin the fake data using the SAME bin boundaries
        # (group channels the same way as the observed data)
        fake_rebinned = np.zeros(n_bins)
        obs_masked = counts[mask]
        fake_masked = fake_counts[mask]

        # Reproduce the same grouping
        idx = 0
        for b in range(n_bins):
            e_lo = rb['emin'][b]
            e_hi = rb['emax'][b]
            ch_lo = ch_emin[mask]
            ch_hi = ch_emax[mask]
            grp_mask = (ch_lo >= e_lo - 1e-6) & (ch_hi <= e_hi + 1e-6)
            fake_rebinned[b] = np.sum(fake_masked[grp_mask])

        sim_chi2s.append(rebinned_chi2(fake_rebinned, rb['model']))

    sim_chi2s = np.array(sim_chi2s)
    n_valid = len(sim_chi2s)

    pct_below = 100.0 * np.sum(sim_chi2s < chi2_observed) / n_valid

    print(f"\n{'='*60}")
    print(f"  GOODNESS-OF-FIT TEST  ({n_valid} simulations, {n_bins} rebinned bins)")
    print(f"{'='*60}")
    print(f"  Observed χ²:    {chi2_observed:.2f}  ({dof} dof)")
    print(f"  Reduced χ²:     {chi2_observed/dof:.3f}")
    print(f"  Simulated range:{np.min(sim_chi2s):.2f} – {np.max(sim_chi2s):.2f}")
    print(f"  Simulated mean: {np.mean(sim_chi2s):.2f} ± {np.std(sim_chi2s):.2f}")
    print(f"  {pct_below:.1f}% of simulations have χ² < observed")
    print()
    if pct_below > 95:
        print(f"  → The model may not fully describe the data ({pct_below:.1f}%)")
    elif pct_below > 50:
        print(f"  → Acceptable fit ({pct_below:.1f}%)")
    else:
        print(f"  → Consistent with the model ({pct_below:.1f}%)")
    print()

    # ── Plot ──
    fig, ax = plt.subplots(figsize=(10, 6))

    n_hist_bins = min(50, max(20, n_valid // 20))
    counts_hist, bin_edges, patches = ax.hist(
        sim_chi2s, bins=n_hist_bins, density=True,
        color='steelblue', edgecolor='white', linewidth=0.5,
        alpha=0.8, label=f'Simulated χ² ({n_valid} realizations)')

    ax.axvline(chi2_observed, color='red', linewidth=2.5, linestyle='-',
               label=f'Observed χ² = {chi2_observed:.2f}', zorder=5)

    for patch, left_edge in zip(patches, bin_edges[:-1]):
        right_edge = left_edge + (bin_edges[1] - bin_edges[0])
        if right_edge <= chi2_observed:
            patch.set_facecolor('indianred')
            patch.set_alpha(0.7)

    ax.set_xlabel('χ²', fontsize=13)
    ax.set_ylabel('Probability Density', fontsize=13)
    ax.set_title(
        f'Goodness-of-Fit ({n_bins} rebinned bins): '
        f'{pct_below:.1f}% of simulations below observed',
        fontsize=14)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.2)

    ax.text(0.03, 0.95,
            f'Model: phabs×{ctx["model_name"]}\n'
            f'Bins: {n_bins} (rebin {min_sigma}σ/{max_bins})\n'
            f'Observed χ²: {chi2_observed:.2f}\n'
            f'dof: {dof}\n'
            f'Reduced χ²: {chi2_observed/dof:.3f}\n'
            f'{pct_below:.1f}% below observed',
            transform=ax.transAxes, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
            fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, 'goodness_of_fit.png'), dpi=150, bbox_inches='tight')
    print("Saved: goodness_of_fit.png")
    plt.close(fig)

    return {
        'observed_chi2': chi2_observed,
        'dof': dof,
        'reduced_chi2': chi2_observed / dof,
        'sim_chi2s': sim_chi2s,
        'pct_below': pct_below,
        'n_simulations': n_valid,
        'n_bins': n_bins,
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Fit a Swift/XRT spectrum of Nova Cas 2021.")
    ap.add_argument("pha", nargs="?", default="data/sw00014197034xpcw3posr.pha", help="source spectrum (.pha)")
    ap.add_argument("--rmf", default=None, help="response matrix (.rmf); auto-detected if omitted")
    ap.add_argument("--arf", default=None, help="ancillary response (.arf); auto-detected if omitted")
    ap.add_argument("--model", default="thermal_pl", choices=["powerlaw", "bknpower", "thermal_pl"])
    ap.add_argument("--emin", type=float, default=0.3, help="lower energy bound, keV")
    ap.add_argument("--emax", type=float, default=10.0, help="upper energy bound, keV")
    ap.add_argument("--nh", type=float, default=0.1,
                    help="frozen absorption column in 1e22 cm^-2 (negative value = fit it)")
    ap.add_argument("--distance-kpc", type=float, default=1.0, help="distance used for the luminosity")
    ap.add_argument("--n-sim", type=int, default=1000, help="goodness-of-fit simulations")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    frozen = args.nh if args.nh >= 0 else None
    dist_mpc = args.distance_kpc / 1000.0

    ctx = fit_and_plot(args.pha, rmf_file=args.rmf, arf_file=args.arf,
                       model_name=args.model, energy_range=(args.emin, args.emax),
                       frozen_nH=frozen)
    errors = compute_all_errors(ctx, confidence=0.90)
    f_abs = compute_flux_with_errors(ctx, emin=0.2, emax=2.0, absorbed=True)
    f_unabs = compute_flux_with_errors(ctx, emin=0.2, emax=2.0, absorbed=False)
    l_abs = compute_luminosity(f_abs, distance_Mpc=dist_mpc)
    l_unabs = compute_luminosity(f_unabs, distance_Mpc=dist_mpc)

    print("=" * 65)
    print("  NOVA CAS 2021 — SUMMARY")
    print("=" * 65)
    print(f"  Model:          phabs × {ctx['model_name']}")
    print(f"  Energy range:   {args.emin:.1f}–{args.emax:.1f} keV,  exposure {ctx['exposure']:.1f} s")
    print(f"  C-stat / dof:   {ctx['cstat']:.2f} / {ctx['dof']}")
    for e in errors:
        if e.get('frozen'):
            print(f"  {e['param_name']:<15s} = {e['best']:.4g}  [frozen]")
        else:
            print(f"  {e['param_name']:<15s} = {e['best']:.4g}  ({e['delta_lo']:+.3g}, {e['delta_hi']:+.3g})")
    print(f"  F(0.2–2 keV) absorbed   = {f_abs['flux_best']:.3e} erg/cm²/s")
    print(f"  F(0.2–2 keV) unabsorbed = {f_unabs['flux_best']:.3e} erg/cm²/s")
    print(f"  L (D = {args.distance_kpc:g} kpc): absorbed {l_abs['L']:.3e}, unabsorbed {l_unabs['L']:.3e} erg/s")

    goodness_of_fit(ctx, n_simulations=args.n_sim)


if __name__ == "__main__":
    main()
