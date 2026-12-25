# Release review

## Publication checks

- The project name overlaps with AlphaFold's Evoformer and the distribution name may collide with existing packages. The README explains the distinction. Check naming and distribution availability before publishing.
- Confirm the copyright holder and permission to apply the MIT license. The current notice uses a prototype contributor label. Review authorship, affiliations, contributions and historical manuscript overlap before submitting.
- Check redistribution terms for the diabetes dataset loaded via scikit-learn and historical results. Synthetic results and graph traces are included. No obvious credentials, personal email addresses or absolute user paths were found in a text-pattern scan. This is not a full secret or provenance audit.
- Historical bibliography entries have not all been checked against primary sources. Verify titles, authors, identifiers and claim support before submission. The working paper explicitly identifies exploratory analyses and limits on generalization.

## Reproduction and packaging

- CI installs the pinned Linux environment on Python 3.12 and runs tests and the evidence audit from the source tree. Hosted CI has not been verified here. Optional backends and private-price tests may be skipped.
- The audit recomputes stored summaries and checks graph fingerprints. It does not retrain historical models. The local test record reports 307 passed and one private-data skip. CPU timings depend on hardware.
- The wheel contains the Python package. Research results, examples and documents are supplied in the source tree. Run the audit from the repository root with the tested dependencies installed.
- The development version is 3.5.0.dev2. Review dependency compatibility and build artifacts in a clean environment before publishing a distribution.

## Scientific interpretation

The pilot uses five tasks and three splits per task. Repeated splits are not independent datasets. Guidance changed some selected graphs, and the calibrated search did not beat unguided evolution in the aggregate. The fixed-graph benefit is sensitive to Friedman 1. The historical selector comparisons include whole-model alternatives and cannot isolate the value of graph search. The proposed protocol remains unexecuted.
