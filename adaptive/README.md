# Adaptive benchmark

The controller uses the last twelve completed edits, with four edits of warmup. It independently selects marginal credit and the paired incumbent gate. Decisions use internal validation only.

Run the commands in the root README. The raw directory stores complete trajectories. The short_raw directory stores independent runs with a six-second horizon. CPU checkpoints at 5, 8 and 12 seconds share one trajectory. The analysis checks eligibility and replays controller decisions. Results use pooled test errors within each task and geometric mean ratios across tasks.

Flights uses expanding quarterly splits. Scorecard groups by institution and InstEval groups by student. Other tasks use shuffled folds. Internal validation is row-based. The benchmark is exploratory, with no public preregistration.
