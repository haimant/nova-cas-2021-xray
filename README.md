# Nova Cas 2021: Swift/XRT X-ray spectral analysis

X-ray spectral analysis of the classical nova **V1405 Cas (Nova Cas 2021)** using Swift/XRT data, written in plain Python (NumPy, SciPy and Astropy). It follows the standard XSPEC workflow step by step, so every part of the fit can be inspected:

1. Read the source spectrum (PHA) and the instrument response (RMF + ARF).
2. Fold the photon model through the response to get predicted counts per channel.
3. Fit with the **Cash statistic**, which is suited to Poisson data with few counts. The fit runs in two stages: a global search (differential evolution), then a local refinement (L-BFGS-B).
4. Compute **90% confidence intervals** by profile likelihood: fix one parameter, re-fit the others, and find where ΔC = 2.706. This is the equivalent of XSPEC `error`.
5. Compute the **absorbed and unabsorbed flux** in 0.2–2 keV, with Monte-Carlo uncertainties (the equivalent of XSPEC `flux` / `cflux`).
6. Convert flux to **luminosity**, L = 4πD²F.
7. Run a **Monte-Carlo goodness-of-fit test**: simulate Poisson realisations of the best-fit model and compare their χ² with the observed value.

![spectrum](figures/nova_cas_2021_spectrum.png)

## Models

| Name | Model | Free parameters |
|---|---|---|
| `powerlaw` | phabs × power law | N_H, norm, Γ |
| `bknpower` | phabs × broken power law | N_H, norm, Γ₁, E_break, Γ₂ |
| `thermal_pl` | phabs × (thermal + power law) | N_H, PL norm, Γ, thermal norm, kT |

Absorption uses the Morrison & McCammon (1983) photoelectric cross-sections, the same as XSPEC `phabs`/`wabs`.
**Note:** the thermal component is a simplified approximation: an exp(−E/kT) continuum plus fixed O/Fe-L line bumps. It is **not** the full APEC plasma model. It is good enough to show the shape of a soft thermal component, but measuring kT or abundances properly needs XSPEC or Sherpa with the real APEC tables.

## Data

Swift observation **00014197034**, XRT in photon-counting mode. The data are public on [HEASARC](https://heasarc.gsfc.nasa.gov/cgi-bin/W3Browse/swift.pl). Extract the source spectrum with `xrtpipeline`/`xselect`, or download it with the [UKSSDC XRT product builder](https://www.swift.ac.uk/user_objects/). Then put these files in `data/`:

```
data/sw00014197034xpcw3posr.pha   # source spectrum
data/*.rmf                        # response matrix (from CALDB)
data/*.arf                        # ancillary response (xrtmkarf)
```

The data files are not included in this repository.

## Usage

```bash
pip install -r requirements.txt

# default: phabs*(thermal+powerlaw), N_H frozen, 0.3–10 keV, D = 1 kpc
python novacas_xray_fit.py data/sw00014197034xpcw3posr.pha

# other options
python novacas_xray_fit.py data/sw00014197034xpcw3posr.pha --model powerlaw --nh 0.708 --n-sim 1000
python novacas_xray_fit.py --help
```

Figures are written to `figures/`.

## Validation

I tested the pipeline on a simulated spectrum with known input values: a power law with Γ = 1.8 and 15k counts. It recovered Γ = 1.79 ± 0.02, which is consistent with the input.

## Context

This was a project for the MSc in Astrophysics and Cosmology at the University of Padova, 2024–25.
