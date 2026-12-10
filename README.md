# VelociHub

VelociHub takes a set of PIV images all the way to velocity fields and their figures, in one interface or from Python:

| Part | What it does |
|---|---|
| **1. Pre-processing** | Masks, contrast enhancement and POD-based background removal of the images (Mendez et al. 2017). |
| **2. Processing (PIV / PTV)** | Cross-correlation PIV with PaIRS-UniNa, or particle tracking (PTV) with TracTrac; optional regression of the fields with SPICY. |
| **3. Post-processing** | Statistics, vorticity, the out-of-plane gradient and velocity of an incompressible flow, turbulence, moments, gradients, displacements, quality (valid vectors, peak ratio, peak locking, convergence), PTV tracks and accelerations, images and POD modes. Figures, comparisons, videos and exports. |
| **Batch processing** | Any step on many projects of a workspace, each with its own settings (window Batch, command line or API). |
| **Jet theory (add-on)** | The potential core of a jet (velocity level or peak skewness), its profiles and centreline, and the presets of the jet measurements (`velocihub/jet`, `PostSettings(jet_theory=True)`). |
| **Archiving (add-on)** | Projects packed into ZIP/TAR archives, and the post-processing + stitching of several fields of view of an archive. |

![The page Post-processing of VelociHub](docs/images/postprocessing.png)

*The page Post-processing on the synthetic turbulence of the benchmark: instantaneous velocity and vorticity, mean
velocity and its standard deviation, with the projects of the workspace on the left and the settings on the right.*

Every setting and result is kept in a project file (`VelociHub_project.json`) next to the images, so a folder opened
again comes back as you left it. Everything also has a Python API that does exactly what the interface does, with the
same parameters:

```python
import velocihub as vh

p = vh.Project("D:/Jet/Run_30")
p.set_piv(engine="PaIRS-UniNa", windows=(128, 64, 32), overlap=50)
p.set_postprocessing(camera=vh.Camera(196.1, frame_rate_hz=150, y_shift=0.5), outlier_k=4,
                     figures=["mean_velocity", "u_rms"])
p.save()          # opens in the interface with these settings
p.run()           # pre-processing, PIV, post-processing
```

## Quick start

VelociHub needs two Python environments: its own (Python 3.12 or later), and one for the PIV engine PaIRS-UniNa
(Python 3.10 to 3.13, the only versions it exists for), which VelociHub runs in its own process. The PTV (TracTrac)
needs no second environment.

| Package | Needed for | Installed by |
|---|---|---|
| Python 3.12+ | VelociHub | — |
| numpy, scipy, matplotlib, contourpy, pillow, opencv-python, psutil | VelociHub | `pip install -e .` (or `environment.yml`) |
| Tkinter | The interface | Included with Python on Windows and macOS, and with conda; `python3-tk` on Debian/Ubuntu |
| imutils, parse, h5py | The PTV with TracTrac (vendored in VelociHub) | `pip install -e ".[ptv]"` |
| spicy_vki | The regression of the vector fields (SPICY) | `pip install -e ".[regression]"` |
| imageio-ffmpeg | MP4 videos (GIF without it) | `pip install -e ".[video]"` |
| pytest | The tests | `pip install -e ".[test]"` |
| Python 3.10-3.13 with PaIRS-UniNa (it brings numpy, scipy, matplotlib, PySide6) | The PIV | `environment-pairs.yml`, or `pip install PaIRS-UniNa` in that Python |

`.[all]` installs the PTV, regression and video extras together. Tested on Windows 11 with Python 3.12-3.14, numpy
2.5, scipy 1.18, matplotlib 3.11, opencv-python 5.0, spicy_vki 1.1.2, and PaIRS-UniNa 0.2.12 on Python 3.13. The tested
version of each package is in [docs/installation.md](docs/installation.md).

```bash
# 1. VelociHub (Python 3.12 or later)
git clone https://github.com/trimontagna/VelociHub.git
cd VelociHub
pip install -e ".[all]"            # or: conda env create -f environment.yml

# 2. The PIV engine PaIRS-UniNa, in its own environment (it supports Python 3.10-3.13 only)
conda env create -f environment-pairs.yml

# 3. Run
velocihub                          # or: python run_VelociHub.py
```

Then choose the folder of your images in **Pre-processing > Images folder** and follow the pages from left to right.
The full tutorial is in [docs/installation.md](docs/installation.md).

## Documentation

| Document | Contents |
|---|---|
| [Installation and tutorial](docs/installation.md) | Install (pip, conda), the PaIRS environment, dependencies, first project step by step |
| [Pre-processing](docs/preprocessing.md) | Masks, contrast filters, POD background removal: features and every parameter |
| [Processing (PIV/PTV)](docs/processing.md) | PaIRS-UniNa, TracTrac, SPICY regression, particle diagnostic: features and every parameter |
| [Post-processing](docs/postprocessing.md) | Camera, scale space, reference quantities, recipe, figure catalogue, exports and videos |
| [Batch processing](docs/batch-processing.md) | Workspace, window Batch, `velocihub-batch`, batch API |
| [Archiving (add-on)](docs/archiving.md) | Archives of projects, post-processing and stitching of fields of view, alignment |
| [Benchmark](docs/benchmark.md) | Analytic flows run through VelociHub and checked against their exact fields: menu Tests, `python -m velocihub.benchmark`, the report, the known issues |
| [Python API](docs/api.md) | `vh.Project` (a measurement as the interface sees it: settings, save, run), batch and stitching helpers, and the objects of each step: every action of the interface from Python, with the same parameters |
| [Packaging](docs/packaging.md) | Building and installing VelociHub with pip and conda |
| [Credits](CREDITS.md) | Authors and licences of all the software VelociHub uses |

The pictures of this documentation show the synthetic turbulence of the [benchmark](docs/benchmark.md) (512 x 320 px,
201 frames), pre-processed, processed by PIV and PTV and post-processed; `python tools/doc_screenshots.py` makes them
again.

## Commands

| Command | Script in the repository | Does |
|---|---|---|
| `velocihub [folder [pattern]] [--masks file]` | `run_VelociHub.py` | The interface |
| `velocihub-batch roots... [--pattern] [--masks] [--force] [--list]` | `run_VelociHub_batch.py` | Pre-processing + PIV of measurement folders |
| `velocihub-archive [folders.txt] [--output] [--format] [--no-gui]` | `run_VelociHub_archive.py` | Archive of projects |
| `velocihub-post-archive [archive] [--setups] [--export-root] [--stitched]` | `run_VelociHub_post_archive.py` | Post-processing + stitching of an archive |
| `velocihub-post-archive-gui` | `run_VelociHub_post_archive_gui.py` | Its interface |

`python -m velocihub` also opens the interface.

## Tests

`pip install velocihub[test]`, then `python -m pytest` in the repository (about a minute). The tests make their own
synthetic images of a jet (no data needed): the library, the Python API and batch, the interface (skipped without a
display) and the PIV/PTV engines installed (PaIRS-UniNa, TracTrac; skipped otherwise).

The benchmark on analytic flows (`tests/test_benchmark.py`, also **Tests > Benchmark** in the interface) writes its
report to `benchmark_reports/report_<date>_<time>` in the repository (left out of git), one folder per run; its
levels on particle images (pre-processing → PIV/PTV → post, about 20 minutes) run with `--benchmark-images`. See
[docs/benchmark.md](docs/benchmark.md).

## Authors and licence

VelociHub was developed by **Tristan Montagnier** (tristanmontagnier@gmail.com), made with
[Claude](https://www.anthropic.com/claude) (Anthropic), with input from Filippo Vaselli, Reda Lamrani and M.A. Mendez, as part of a PIV
Laboratory at the [von Karman Institute for Fluid Dynamics](https://www.vki.ac.be). It uses open-source code from the
POD-based background removal of Mendez et al. (2017), PaIRS-UniNa (Paolillo & Astarita, University of Naples Federico
II), TracTrac (Heyman 2019), SPICY (Sperotto, Ratz & Mendez, VKI) and the scientific Python stack: see
[CREDITS.md](CREDITS.md), also shown in the interface under **Help > Credits**.

VelociHub is distributed under the [CC BY-NC-SA 4.0](LICENSE) licence, the licence of the POD-based background removal
it ports: share and adapt it with attribution, not for commercial purposes, under the same licence. The vendored
TracTrac keeps its MIT licence ([NOTICE.md](NOTICE.md)).

If you use VelociHub in a publication, please cite the methods it relies on (references in [CREDITS.md](CREDITS.md)).
