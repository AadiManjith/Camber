# Camber — Airfoil geometry optimiser

Camber is a local Streamlit application for exploring continuous NACA four-digit-style aerofoil sections and optimising their geometry with XFOIL.

## Features

- Interactive aerofoil section preview and `.dat` coordinate export.
- Random-restart steepest-ascent search over camber, camber position and thickness.
- Multi-angle operating envelope: each candidate geometry is evaluated at every selected angle of attack.
- Uniform, central-angle emphasis and custom operating-point weights.
- Robust objective that subtracts a weighted L/D variation penalty from the weighted mean.
- Empirical local-plateau diagnostic based on already-evaluated nearby geometries.
- Search history export as CSV and best geometry export as JSON / XFOIL coordinate file.
- Separate pages for search methodology and the mathematical / physical principles behind the objective.

## Install

1. Install Python 3.10 or newer.
2. Install XFOIL separately and note the full path to `xfoil.exe` (Windows) or the XFOIL executable (Linux/macOS).
3. In a terminal, change to this folder and run:

   ```bash
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

4. Enter the XFOIL executable path in the sidebar. Alternatively, set the `XFOIL_PATH` environment variable.

On Windows, `run_windows.bat` can be used after dependencies and XFOIL are installed.

## Objective function

The geometry variables are maximum camber, camber position and thickness. Angle of attack is an operating condition, not a geometry variable. For each candidate geometry, XFOIL evaluates each selected angle of attack and returns pointwise lift and drag coefficients. The objective is:

`J = weighted_mean(L/D) - variation_penalty * weighted_std(L/D)`

The weights are normalised internally. The UI offers uniform, central-angle emphasis and custom weighting profiles. The variation penalty ranges from 0 to 1; increasing it makes inconsistent L/D performance across the operating envelope more costly.

A candidate must converge at every requested angle to be considered. The geometry evaluation budget counts candidate geometries, not individual XFOIL analyses. For example, 160 geometries evaluated at 7 angles can require up to 1,120 XFOIL analyses. The maximum AoA is included even if the increment does not divide the range exactly.

## Search method

At each iteration the algorithm tests positive and negative steps in each of the three geometry variables (up to six neighbouring geometries). It moves to the converged neighbour with the greatest increase in the robust objective `J`. If no neighbour improves the objective, all step sizes are reduced. Multiple random starts reduce dependence on one initial geometry but do not guarantee a global optimum.

## Robustness diagnostic

After the search, Camber examines the already-evaluated candidates within a normalised design-space distance of 0.20 from the best design. It reports the number of nearby candidates and the fraction whose objective lies within 2% of the best value. A larger fraction can indicate a broad, forgiving local peak. This is an empirical diagnostic only: the search history may not sample the neighbourhood uniformly, so it is not a formal robustness guarantee or a substitute for a dedicated perturbation study.

## Engineering limitations

- The geometry is a continuous NACA four-digit-style construction; the displayed nearest four-digit designation is only a rounded label.
- XFOIL is a two-dimensional panel / boundary-layer method, not validated CFD or wind-tunnel data.
- The configured solver workflow is intended for subsonic Mach numbers below 0.8.
- The objective is only as representative as the selected Reynolds number, Mach number, angle range and weighting profile.
- A geometry that fails to converge at any requested angle is rejected for the envelope objective.
- Treat the reported optimum as a candidate for further analysis and validation, not a verified real-world optimum.

## Interface design

The interface uses Fraunces for display headings, Source Sans 3 for interface text, and IBM Plex Mono for technical labels. The palette uses warm neutral backgrounds, a deeper engineering blue, muted sage and a restrained burnt-orange accent. Layouts use simple dividers and asymmetric working areas rather than repeated decorative card grids.
