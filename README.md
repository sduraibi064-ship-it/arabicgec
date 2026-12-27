# Uncertainty-evaluated inference time and a risk-controlled conformity decision rule for Arabic GEC

Code and data for measuring the processor time of neural Arabic grammatical error correction models with a full
uncertainty evaluation (GUM, JCGM 101 Monte Carlo, ISO 5725 components) and for risk-controlled conformity decisions
(Learn-then-Test threshold selection, JCGM 106 terms).


Environment: Python 3.13.18, PyTorch 2.15.0 (CPU), NumPy 2.5.3, SciPy 1.18.1, pandas; one intra-operator thread.
Host A: Intel Xeon @ 2.30 GHz; host B: Intel Xeon @ 2.10 GHz (KVM); 2 vCPU each, no GPU, no RAPL counters.

## Data
The corpora are not redistributed (see `data/README.md`). The files in `results/` contain only derived numbers
(counts, scores, times); they contain no sentence text.

## Licence
Code: MIT. Corpora: see their own licences.
