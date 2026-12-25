# Reproducibility and release scope

Evoformer 3.8.0 is an independent, MIT-licensed research software package for heterogeneous regression graphs. Experimental findings do not establish universal superiority.

This public snapshot contains Python source, examples, tests, technical documentation, derived experimental records, analysis scripts, figures and tables. Original third-party datasets and private quantity/price data are not redistributed. Manuscript text, PDF/DOCX drafts and document rendering scripts remain with the author pending publication. See the documented dataset sources for applicable terms.

Install with Python 3.12 and the pinned `requirements-tested.txt` environment. The GitHub Actions workflow checks code and regenerates analysis; the complete pinned CI must pass before a stable release. CPU timings are hardware-dependent. Re-running a time-budget experiment does not guarantee the identical trajectory.

In a limited local smoke check, all 149 source Python files in the full source archive parsed, version 3.8.0 imported, `evoformer.audit_study` completed, and an adaptive controller produced 20 candidate events without refit. Full pytest/replay was not run on that host because optional dependencies were unavailable.
