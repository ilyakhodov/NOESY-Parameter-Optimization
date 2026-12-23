# NOESY Parameter Optimization

Python tools for automated processing and evaluation of two-dimensional ¹H–¹H NOESY spectra. The scripts focus on **data-processing parameters**, not the optimization of acquisition mixing times.

## Scripts

- **`noesy_auto_ts.py`** — TopSpin 4 / Jython 2.7 integration. Reads the currently selected Bruker dataset, runs a numerical engine with external Python 3, compares processing recipes, exports the selected 2rr spectrum to a new PROCNO, and generates a PDF report when plotting is available. Supports States-TPPI (FnMODE=5) with int32 acquisition data.
- **`processing_2d_noesy_auto.py`** — standalone Python 3 analysis of MATLAB MAT files and Bruker processed spectra. Its raw `ser` reconstruction and comparison routines were designed around a specific ibuprofen/CDCl3 experiment (512 × 2048, MC2=4); they are not a general raw-data reader.

## Dependencies

Install the scientific Python dependencies in a dedicated Python 3 environment:

```bash
python -m pip install -r requirements.txt
```

The TopSpin script requires the TopSpin 4 Jython environment and an external Python 3 interpreter. Set the environment variable `NOESY_PYTHON3` to the interpreter path if it is not on TopSpin's PATH.

## Usage

Standalone:

```bash
python processing_2d_noesy_auto.py NOESY.mat
python processing_2d_noesy_auto.py /path/to/experiment/pdata/1
python processing_2d_noesy_auto.py /path/to/experiment/ser --diagonal
```

MAT files must contain `fid`, `XAxis`, and `YAxis`. TopSpin users should install the Jython script in their user Python script directory, open a compatible 2D dataset, and execute `noesy_auto_ts` from the TopSpin command line.

## Notes

The processing workflow compares phase corrections, apodization, baseline correction, and spectral quality metrics (peak integrals, widths, noise and signs). Confirm the selected processing recipe against the experimental data; use copies of datasets when validating the workflow. The original numerical algorithms are preserved. Comments and docstrings are in English; existing runtime messages and plot labels are retained. The integrated TopSpin workflow has not been tested on an instrument as part of this publication.

No experimental spectra or instrument data are included.


## Related publications

Selected studies illustrating the application of NOESY to the conformational analysis of flexible drug molecules:

1. Khodov, I. A.; Efimov, S. V.; Klochkov, V. V.; Alper, G. A.; Batista de Carvalho, L. A. E. [Determination of preferred conformations of ibuprofen in chloroform by 2D NOE spectroscopy](https://doi.org/10.1016/j.ejps.2014.08.005). *European Journal of Pharmaceutical Sciences* **65** (2014), 65–73. An investigation of solution conformer populations using interproton distances derived from 2D NOESY.
2. Kovalev, A.; Belov, K.; Barrera, Y.; Kaya, S.; Khodov, I. [Syn–Anti Conformational Equilibrium of Indomethacin: A Combined NOESY and Quantum Chemical Study](https://doi.org/10.1007/s11095-026-04162-9). *Pharmaceutical Research* **43** (2026), 3317–3332. A combined experimental and computational approach to conformational equilibrium.
