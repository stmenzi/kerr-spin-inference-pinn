# Computational cost and reproducibility supplement — ASCOM-D-26-00358 R2

This supplement accompanies *Identifiability Limits of Inverse Physics-Informed Neural Networks for Reduced Black-Hole Spin Inference* by Stella Menziltsidou, Democritus University of Thrace. The original R1 gravitational implementation and historical results are pinned at:

https://github.com/stmenzi/kerr-spin-inference-pinn/tree/23e62cabe9205fd2c153b398a684c3b1dec2943f

The complete original `kerr_teukolsky_study.py` used for the R2 measurements matches Git blob `9a18360b3ab489c97a133817c5994504f27f4983` (SHA-256 `4c07b011bf7529c240e873e6b71df9b9d310bacf3cdc34bc3dc5bbc097ec7a3d`). The file was recovered via the GitHub connector, and the reconstructed bytes were verified against that blob because direct network clone was unavailable in the timing environment. The original R1 CSV data must remain unchanged.

## Computational benchmark

The full grid comprises 5 spins × 5 Gaussian noise standard deviations × 5 seeds × 4 methods = 500 fits. All neural runs use 800 Adam epochs; the refined method adds up to 50 L-BFGS iterations. Both spectral fits use the order-22 reference family, the same observation coordinates and identical synthetic observations as the neural fits. The original estimator code is imported, not reimplemented.

The reported benchmark uses CPU wall-clock time and four concurrently launched independent single-threaded batches pinned to distinct logical CPU cores (0, 1, 2, 3 in the recorded environment). The CPU quota permits four cores. Within a batch, fits run sequentially in randomized method order. Concurrent batches may share memory/cache/host resources; the reported runtimes are therefore conditional on this protocol and are not an isolated single-process performance claim. The environment JSON records affinity, software, hardware, and cache policy. The original historical PyTorch 2.8.0 was recorded for SOAP and sigmoid experiments, not necessarily every core run; the full historical environment was not archived. The R2 timing environment is explicitly separate.

The timing excludes imports, warm-up, synthetic data generation, and CSV writing. Neural model/optimizer initialization, training and final loss evaluation are included. Spectral matrix assembly is timed separately and the eigenpair cache is cleared before each fit. Both fit-only and fit-plus-matrix-setup times are reported. Runtime results are hardware- and implementation-specific.

### Reproduce the timing benchmark

From the final repository root, install the runtime dependencies in a dedicated environment. `requirements-r2.txt` lists dependencies required by the benchmark; `runtime_full/pip_freeze.txt` lists the recorded experiment-related dependency versions; unrelated host packages and local installation URLs are omitted. Per-batch environment records capture hardware, libraries and execution settings. To replicate the recorded concurrency protocol, use Linux with four distinct available cores and sufficient CPU quota. Adapt core IDs to the host and adapt `merge_runtime.py` accordingly if they differ; do not compare absolute wall times across machines without qualification.

```bash
python -m pip install -r requirements-r2.txt
# Use the actual dependency versions recorded in runtime_full/environment.json and pip_freeze.txt.
taskset -c 0 python benchmark_computational_cost.py --out batch_0 --offset 0  --limit-cases 32 > batch_0.log 2>&1 &
p0=$!
taskset -c 1 python benchmark_computational_cost.py --out batch_1 --offset 32 --limit-cases 31 > batch_1.log 2>&1 &
p1=$!
taskset -c 2 python benchmark_computational_cost.py --out batch_2 --offset 63 --limit-cases 31 > batch_2.log 2>&1 &
p2=$!
taskset -c 3 python benchmark_computational_cost.py --out batch_3 --offset 94 --limit-cases 31 > batch_3.log 2>&1 &
p3=$!
wait "$p0"; wait "$p1"; wait "$p2"; wait "$p3"
python merge_runtime.py --out runtime_full
python compare_r1.py --runtime runtime_full --r1-csv kerr_core.csv
```

All output directories must be new. Use a disposable clone or new working directory; do not overwrite archived records. Before running the commands above in that disposable clone, move the archived `batch_0` through `batch_3` and `runtime_full` directories elsewhere. The merge script checks source integrity, batch configuration, uniqueness, complete grid coverage, numerical finiteness, and matching run configuration. It rejects incomplete or failed batches. `compare_r1.py` compares all new spin predictions to the original R1 core CSV (verified Git blob). In the supplied comparison, the connector-extracted R1 predictions were rounded to 10 decimal places; for a full-precision comparison use the original CSV and `--r1-csv`.

A single-process alternative (also usable on Windows) is `python benchmark_computational_cost.py --out runtime_sequential`. This changes the timing protocol; report the resulting environment separately. Do not mix those results with the four-batch measurements.

### Reproduce original gravitational results

Use a separate disposable clone or worktree so that historical saved CSVs and figures are not overwritten. Run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip freeze > reproduction_environment.txt
python kerr_teukolsky_study.py --mode all --force --epochs 800 --lbfgs 50 --profile-points 9 --omega 0.5
python validate_independent.py
python validate_external.py
# These two scripts resume from existing CSVs. Remove ONLY disposable-copy outputs first.
rm -f kerr_soap_core.csv kerr_sigmoid_k.csv
python run_soap.py
python sigmoid_k.py
python plot_kerr_profile_inset.py
```

On Windows PowerShell, replace `rm -f ...` with `Remove-Item kerr_soap_core.csv,kerr_sigmoid_k.csv -ErrorAction SilentlyContinue` **in the disposable copy only**. Preserve the repository-provided `soap.py` and do not rely on its upstream download fallback. Run the inset plotting script last, because the core figure generator can overwrite the spectral profile PDF. Inspect historical and newly produced CSVs separately. Expected stored-record counts: core 1,125; architecture 125; fixed-spin 225; multistart 125; SOAP 125; sigmoid 100 (total 1,825). These historical counts, unique keys, and finite predictions were inspected, and the core clean-data MAEs were recalculated from saved CSVs. A complete fresh rerun of all 1,825 historical configurations and the third-party `spheroidal` check has not been performed in the R2 timing environment. Do not claim complete reproduction or exact historical dependency reconstruction. The order-16 reference is a convergence check; the direct inversion uses order 22.

### Archive and manuscript

The R2 supplement is intended to accompany the original R1 files in the same repository. Cite the immutable commit containing the supplement and the original files together. The original source and historical CSVs should remain unchanged. The R2 timing study reran the four estimators on all 125 paired cases, not every historical configuration. The recorded timing CSVs are unmodified; the public dependency snapshots omit unrelated host packages and local installation URLs, and per-batch logs omit an unrelated local pip-cache warning.

The original internal angular consistency check was also rerun for the five spins in the timing environment; see `runtime_full/angular_consistency_recheck.csv`. This rechecks spectral-order convergence and the strong-form residual, not the independent BVP or third-party validations.
