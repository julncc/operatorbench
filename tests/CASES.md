# Test catalog

Each test checks one behavior; see the test file for its executable assertions.


## test_training_benchmark.py

### BenchmarkArithmeticTests.test_trial_parser_preserves_workers_and_per_rank_batch

This test aims to verify that parse_trial preserves declared worker and batch counts.

- **Test ID:** BMT01
- **Given:** Trial declarations 4:8, 1:8, 1:16 and 0:8.
- **When:** Parse each workers:batch declaration.
- **Expect:** Exact integer tuples including the supported zero-worker case.
- **Why:** The benchmark must vary only the requested loader and batch settings.

### BenchmarkArithmeticTests.test_trial_parser_rejects_malformed_or_out_of_range_counts

This test aims to verify that parse_trial rejects unusable trial declarations.

- **Test ID:** BMT02
- **Given:** Negative workers, nonpositive batches, missing components and noninteger counts.
- **When:** Parse each malformed workers:batch declaration.
- **Expect:** An argparse.ArgumentTypeError for every declaration.
- **Why:** Invalid trial settings must fail before loading data or starting distributed processes.

### BenchmarkArithmeticTests.test_statistics_uses_known_linear_percentile

This test aims to verify that _statistics reports independently known timing summaries.

- **Test ID:** BMT03
- **Given:** Five observed latencies of 1, 3, 5, 7 and 9 milliseconds.
- **When:** Summarize the observations.
- **Expect:** Mean and median 5, linearly interpolated p95 8.6 and maximum 9.
- **Why:** An average alone hides the intermittent stalls this benchmark is intended to measure.

### BenchmarkArithmeticTests.test_statistics_rejects_empty_observations

This test aims to verify that _statistics rejects an absent measured interval.

- **Test ID:** BMT04
- **Given:** An empty list of timing observations.
- **When:** Request latency statistics.
- **Expect:** A ValueError rather than empty-sample NaNs or invented zero timings.
- **Why:** A trial with no measured work cannot provide a valid throughput comparison.

### BenchmarkArithmeticTests.test_statistics_rejects_nonfinite_observations

This test aims to verify that _statistics rejects nonfinite measured latencies.

- **Test ID:** BMT05
- **Given:** A timing series containing NaN, positive infinity or negative infinity.
- **When:** Summarize each series.
- **Expect:** A ValueError for each nonfinite observation.
- **Why:** A nonfinite clock value must not silently poison exported benchmark comparisons.

### BenchmarkArithmeticTests.test_statistics_rejects_negative_observations

This test aims to verify that _statistics rejects a negative measured duration.

- **Test ID:** BMT06
- **Given:** A timing series containing negative one millisecond.
- **When:** Summarize the observations.
- **Expect:** A ValueError rather than a physically impossible latency statistic.
- **Why:** Negative elapsed times indicate malformed measurements or clock bookkeeping errors.

### BenchmarkArithmeticTests.test_global_throughput_uses_actual_counts_and_slowest_rank

This test aims to verify that summarize_trial uses distributed wall time and actual windows.

- **Test ID:** BMT07
- **Given:** Rank zero measures 24 windows in three seconds and rank one 16 in five seconds.
- **When:** Summarize the two rank reports.
- **Expect:** Forty total windows, five elapsed seconds and eight windows per second.
- **Why:** Summing rank times or assuming full batches would misstate end-to-end distributed throughput.

### BatchProfilerTests.test_cpu_scopes_preserve_independently_declared_wall_durations

This test aims to verify that BatchProfiler records complete CPU scopes without CUDA events.

- **Test ID:** BMT14
- **Given:** CPU fetch, transfer and update scopes with clocks defining two, three and five milliseconds.
- **When:** Start and stop each active scope and consume the batch timings.
- **Expect:** Exact host intervals, absent device events and no residual completed scopes.
- **Why:** CPU trials must use observed wall time without reporting invented GPU timings.

### BatchProfilerTests.test_inactive_profiler_excludes_warmup_scopes

This test aims to verify that inactive BatchProfiler scopes contribute no measurements.

- **Test ID:** BMT15
- **Given:** A fresh inactive profiler and a complete training update scope.
- **When:** Start and stop the scope while the clock deliberately raises if consulted.
- **Expect:** No pending or completed scope and no clock read.
- **Why:** Warmup work must not enter measured batch latency statistics.

### BatchProfilerTests.test_missing_scope_rejects_incomplete_batch_measurement

This test aims to verify that BatchProfiler refuses an incomplete measured batch.

- **Test ID:** BMT16
- **Given:** An active profiler with only a completed training update and no fetch or transfer scopes.
- **When:** Request the completed batch timings.
- **Expect:** A RuntimeError identifies the incomplete profiling scopes.
- **Why:** Changes in Lightning scope names must fail visibly instead of fabricating zero loader wait.

### BatchProfilerTests.test_duplicate_phase_rejects_ambiguous_batch_measurement

This test aims to verify that BatchProfiler rejects repeated update scopes for one batch.

- **Test ID:** BMT17
- **Given:** An active profiler with one completed training update and a second update before consumption.
- **When:** Stop the second update scope.
- **Expect:** A RuntimeError identifying multiple train scopes.
- **Why:** Overwriting an earlier scope would silently undercount the batch's measured host work.

### BatchProfilerTests.test_device_events_are_drained_only_after_measurement_boundary

This test aims to verify that GPU timing drains events after the measured interval without per-batch synchronization.

- **Test ID:** BMT18
- **Given:** Two callback-driven batches, mocked CUDA stream events with known transfer/update intervals and an event reader that rejects undrained work.
- **When:** Measure both complete batches and request the rank report.
- **Expect:** Only beginning/end synchronization, no early event reads and reported intervals 2.5/7.5 and 3.5/9.5 milliseconds.
- **Why:** Per-batch synchronization would distort throughput, while reading incomplete events would invalidate device timings.

### BenchmarkOutputTests.test_separate_output_is_validated_without_creating_artifacts

This test aims to verify that benchmark_output accepts a separate uncreated output tree.

- **Test ID:** BMT08
- **Given:** Ordinary saved-run and raw-data directories with a new sibling benchmark destination.
- **When:** Validate the benchmark destination.
- **Expect:** Its absolute Path is returned and the complete existing tree is unchanged.
- **Why:** Read-only benchmark validation must not alter either experiment state or source data.

### BenchmarkOutputTests.test_output_cannot_overlap_saved_run_in_either_direction

This test aims to verify that benchmark_output excludes saved-run ancestors and descendants.

- **Test ID:** BMT09
- **Given:** Destinations equal to, nested below or containing the existing saved run.
- **When:** Validate each benchmark destination.
- **Expect:** A ValueError and unchanged saved-run and raw-data bytes.
- **Why:** Profiling must not overwrite checkpoints or publish its files inside a training run.

### BenchmarkOutputTests.test_output_excludes_every_declared_raw_collection

This test aims to verify that benchmark_output protects every configured raw collection.

- **Test ID:** BMT10
- **Given:** Two declared Well sources and destinations inside each raw collection.
- **When:** Validate the destinations while the first source is the selected case.
- **Expect:** Both destinations are rejected with the entire tree unchanged.
- **Why:** Protecting only the selected source could allow a benchmark to write into another dataset.

### BenchmarkOutputTests.test_output_cannot_contain_a_declared_raw_collection

This test aims to verify that benchmark_output excludes an ancestor of raw data.

- **Test ID:** BMT11
- **Given:** A raw collection below a prospective benchmark root and a separate saved run.
- **When:** Validate the prospective benchmark root.
- **Expect:** A ValueError and unchanged raw-data membership and bytes.
- **Why:** Recursive benchmark publication must not take ownership of a tree already containing inputs.

### BenchmarkOutputTests.test_output_rejects_nested_symbolic_link_artifact

This test aims to verify that benchmark_output rejects a nested artifact alias.

- **Test ID:** BMT12
- **Given:** A benchmark output tree whose nested report filename links to native input bytes.
- **When:** Validate the whole benchmark output tree.
- **Expect:** A ValueError before any path or source bytes change.
- **Why:** Checking only the destination root would miss report leaves that redirect future writes.

### BenchmarkOutputTests.test_output_rejects_nested_hardlinked_artifact

This test aims to verify that benchmark_output rejects a multiply linked report file.

- **Test ID:** BMT13
- **Given:** A nested benchmark report hardlinked to the native input file.
- **When:** Validate the output tree.
- **Expect:** A ValueError with both links retaining the original source bytes.
- **Why:** Ordinary path resolution cannot detect that a report and raw file share an inode.

## test_training_benchmark_pipeline.py

### NativeBenchmarkTests.test_real_native_training_excludes_warmup_and_preserves_inputs

This test aims to verify that the benchmark measures native training without mutating its inputs.

- **Test ID:** BMP01
- **Given:** Both native datasets with three training trajectories, three starts each, batch two and one warmup update.
- **When:** Measure six real LSNO updates while recording every Well read and reusing saved normalization.
- **Expect:** Eleven measured windows across two epochs, six finite timing rows, train-only reads, matching CSV/JSON, and unchanged raw files and saved-run bytes with no training checkpoints or plots.
- **Why:** Real model execution must validate timing scope, partial batches, stage isolation and source safety together.

### NativeBenchmarkTests.test_zero_warmup_times_the_first_native_batch

This test aims to verify that zero warmup captures the first fetch and update.

- **Test ID:** BMP02
- **Given:** A saved Helmholtz case and zero warmup updates with batch two.
- **When:** Measure two actual native LSNO training updates.
- **Expect:** Exactly four windows and two complete first-epoch rows starting at batch zero.
- **Why:** Optional warmup must not omit the first fetch or fabricate a missing timing scope.

### NativeBenchmarkTests.test_cli_launches_isolated_trials_and_aggregates_their_counts

This test aims to verify that the public CLI launches and summarizes separate real training trials.

- **Test ID:** BMP03
- **Given:** A saved Helmholtz case and trials 0:2 and 0:3 with one warmup and three measured updates.
- **When:** Run the actual script in a new subprocess using one CPU device.
- **Expect:** Separate rank reports and settings yield six and nine measured windows, matching throughput summaries, with their requested per-rank batches and the same seed and no changed source or saved-run bytes.
- **Why:** Unit timing arithmetic alone cannot establish orchestration, argument forwarding or fresh-process execution.

### NativeBenchmarkTests.test_spawned_loader_produces_complete_benchmark_rows

This test aims to verify that the benchmark retains working spawned native data loading.

- **Test ID:** BMP04
- **Given:** A saved Helmholtz case and one spawn worker with batch two.
- **When:** Run the actual CLI for one warmup and three measured CPU updates.
- **Expect:** Six measured windows with three complete timing rows and explicit spawn in the saved settings.
- **Why:** The proposed worker comparison must exercise actual HDF5 worker processes, not only serial fixtures.

### NativeBenchmarkTests.test_distributed_cli_writes_both_rank_reports

This test aims to verify that the benchmark launches distributed workers and includes every rank.

- **Test ID:** BMP05
- **Given:** A saved Helmholtz case and two CPU ranks, batch two and padded five-window rank assignments.
- **When:** Run the real DDP CLI with one warmup and three measured updates.
- **Expect:** Both rank reports contain three rows and five windows, yielding ten global windows and global batch four.
- **Why:** A single-rank smoke test cannot validate DDP relaunch arguments or slowest-rank throughput aggregation.


## test_pretraining_plot_pipeline.py

### PretrainingPlotPipelineTests.test_well_campaign_includes_pretraining_curves_only_for_lsno

This test aims to verify that the Well driver compares all recorded stage diagnostics.

- **Test ID:** PCP01
- **Given:** One seed's complete FNO/SNO/LSNO runs with two joint epochs and three LSNO transport epochs.
- **When:** Generate campaign loss curves using the real Well driver and figure writers.
- **Expect:** Nine LSNO pretraining CSV rows match the saved values, no other model gains stage rows, and distinct joint and pretraining figures decode successfully.
- **Why:** Per-seed campaign comparisons must expose the same diagnostics as individual and seed-aggregate reports.

### PretrainingPlotPipelineTests.test_aggregate_pretraining_image_alias_is_rejected_before_publication

This test aims to verify that the new pretraining image cannot redirect aggregate output to raw data.

- **Test ID:** PCP02
- **Given:** Complete enabled-stage reports and aggregate pretraining.png symlinked to a native HDF5 shard.
- **When:** Aggregate both seeds using the normal report writer.
- **Expect:** ValueError before any report is published, with exact source bytes and directory entries unchanged.
- **Why:** Every new diagnostic artifact must obey the existing output-path protections.


## test_pretraining_diagnostics.py

### PretrainingDiagnosticTests.test_pretraining_epoch_zero_and_zero_values_are_retained

This test aims to verify that pretraining_series retains epoch zero and zero-valued metrics.

- **Test ID:** PD01
- **Given:** A complete pretraining epoch zero with all three losses equal to zero.
- **When:** Read the saved pretraining history without any joint logs.
- **Expect:** Each of the three metric dictionaries contains exactly epoch zero with value zero.
- **Why:** A valid zero objective must not be mistaken for an absent CSV entry.

### PretrainingDiagnosticTests.test_resume_prunes_each_stage_in_numeric_version_order

This test aims to verify that loss_series prunes resumed histories independently by stage.

- **Test ID:** PD02
- **Given:** Pretraining versions zero, two and ten restart at epochs zero, two and one; a separate joint version ten restarts joint training at epoch zero.
- **When:** Read both histories from the run directory.
- **Expect:** Pretraining retains epochs zero and one with totals eight and five; joint training retains only its resumed epoch zero with value eleven.
- **Why:** Numeric version ordering and stage-local pruning must prevent stale tails or joint epochs from changing pretraining.

### PretrainingDiagnosticTests.test_unrelated_new_versions_do_not_erase_pretraining_history

This test aims to verify that pretraining_series ignores versions without epoch pretraining metrics.

- **Test ID:** PD03
- **Given:** A valid two-epoch history followed by an empty CSV, a step-only row or a test-only row.
- **When:** Read the saved pretraining history for each newer-version case.
- **Expect:** Total pretraining losses remain three and two at epochs zero and one.
- **Why:** Logger creation, step records and evaluation must not erase a completed stage's epoch history.

### PretrainingDiagnosticTests.test_joint_only_run_keeps_its_existing_plot

This test aims to verify that absent pretraining logs preserve ordinary joint-run diagnostics.

- **Test ID:** PD04
- **Given:** A run with complete joint training and validation metrics and no pretraining logs.
- **When:** Read both metric stages and save its ordinary loss plot.
- **Expect:** All pretraining series are empty, joint values are unchanged, loss.png exists and no pretraining.png is created.
- **Why:** FNO, SNO and runs with disabled pretraining must retain their existing reporting path.

### PretrainingDiagnosticTests.test_nonfinite_pretraining_epoch_values_are_rejected

This test aims to verify that pretraining_series rejects every nonfinite diagnostic value.

- **Test ID:** PD05
- **Given:** Each recorded pretraining metric in turn contains NaN or either infinity at epoch zero.
- **When:** Read the complete three-metric history.
- **Expect:** ValueError identifies the affected metric for every nonfinite example.
- **Why:** Invalid saved objectives must not silently produce misleading curves or seed summaries.

### PretrainingDiagnosticTests.test_partial_or_misaligned_pretraining_histories_are_rejected

This test aims to verify that pretraining_series requires all three diagnostics on identical epoch axes.

- **Test ID:** PD06
- **Given:** One pretraining metric is absent entirely or misses the second of two epochs.
- **When:** Read each incomplete saved history.
- **Expect:** Every case raises ValueError identifying pretraining instead of returning partial curves.
- **Why:** Total, task and velocity diagnostics must describe the same recorded training epochs.

### PretrainingDiagnosticTests.test_pretraining_panels_show_their_own_metric_values

This test aims to verify that plot_pretraining_curves labels and plots each diagnostic independently.

- **Test ID:** PD07
- **Given:** Unordered epochs two and zero with distinct total, task and weighted-velocity values.
- **When:** Create the dedicated pretraining figure.
- **Expect:** Its three panels contain the correct sorted values, explicit diagnostic titles and the Pretraining epoch horizontal label.
- **Why:** A total objective, prediction loss and weighted penalty must not be confused or share joint-stage epochs.

### PretrainingDiagnosticTests.test_pretraining_png_can_be_saved_before_joint_training

This test aims to verify that save_pretraining_plot publishes a standalone PNG before joint logs exist.

- **Test ID:** PD08
- **Given:** Complete two-epoch pretraining metrics and no joint metric directory.
- **When:** Save the dedicated pretraining figure.
- **Expect:** plots/pretraining.png decodes as a finite nonempty image and joint logs remain absent.
- **Why:** Completed pretraining diagnostics must be available even if joint training has not started or fails.

### PretrainingDiagnosticTests.test_loss_replot_also_saves_a_separate_pretraining_png

This test aims to verify that save_loss_plot regenerates separate joint and pretraining figures.

- **Test ID:** PD09
- **Given:** A run with complete saved joint and pretraining histories.
- **When:** Regenerate its loss figures.
- **Expect:** Both loss.png and pretraining.png decode as finite nonempty images.
- **Why:** Saved-run plotting must expose pretraining diagnostics while preserving the existing joint loss artifact.

### PretrainingDiagnosticTests.test_standalone_pretraining_plot_requires_history

This test aims to verify that save_pretraining_plot rejects an absent history.

- **Test ID:** PD10
- **Given:** A run directory containing no pretraining metric CSVs.
- **When:** Explicitly request its dedicated pretraining plot.
- **Expect:** ValueError identifies missing pretraining and no pretraining.png is published.
- **Why:** An explicit stage diagnostic must not fabricate a blank plot as evidence of completed training.


## test_pretraining_seed_reports.py

### PretrainingSeedReportTests.test_pretraining_curves_average_seed_means_with_independent_epoch_axes

This test aims to verify that seed reports publish all LSNO pretraining means and population SDs.

- **Test ID:** PSR01
- **Given:** Two LSNO seeds with three pretraining epochs and three diagnostics, alongside two joint epochs.
- **When:** Aggregate complete saved reports using the actual CSV and figure writers.
- **Expect:** Hand-computed means/SDs, only LSNO pretraining rows, unchanged joint axes and a rendered PNG.
- **Why:** Optional stage diagnostics must average seeds without adding FNO/SNO zeros or reusing joint epochs.

### PretrainingSeedReportTests.test_enabled_pretraining_without_stage_logs_is_rejected_before_publication

This test aims to verify that seed aggregation requires logs for enabled LSNO pretraining.

- **Test ID:** PSR02
- **Given:** Both LSNO configurations enable pretraining, but seed 29 has no stage CSV.
- **When:** Aggregate their otherwise complete model reports.
- **Expect:** A diagnostic ValueError before the aggregate output directory exists.
- **Why:** Missing repetition diagnostics must not silently remove an enabled stage from comparisons.

### PretrainingSeedReportTests.test_partial_diagnostic_epochs_are_rejected_before_publication

This test aims to verify that each pretraining diagnostic has the same complete stage epoch axis.

- **Test ID:** PSR03
- **Given:** Seed 29 records all loss/task epochs but omits velocity at epoch one.
- **When:** Aggregate the two declared pretraining runs.
- **Expect:** A diagnostic ValueError before writing any aggregate file.
- **Why:** Independently dropping a diagnostic epoch would produce means from different training states.

### PretrainingSeedReportTests.test_pretraining_epoch_mismatch_between_seeds_is_rejected_before_publication

This test aims to verify that pretraining seed curves require exactly matching stage epochs.

- **Test ID:** PSR04
- **Given:** Complete three-diagnostic axes zero/one/two for seed 17 and zero/one for seed 29.
- **When:** Aggregate the two enabled LSNO pretraining stages.
- **Expect:** A stage epoch ValueError before any aggregate output is created.
- **Why:** Missing seed epochs must not be interpolated or pooled into a changing seed population.

### PretrainingSeedReportTests.test_resumed_pretraining_logs_replace_the_previous_epoch_tail

This test aims to verify that seed aggregation uses resumed pretraining values for replayed epochs.

- **Test ID:** PSR05
- **Given:** Seed 29 resumes at epoch one with new loss/task/velocity values for epochs one and two.
- **When:** Aggregate after reading both numeric logger versions of that stage.
- **Expect:** Epoch zero survives while all resumed means and population SDs use the replacement tail.
- **Why:** Interrupted stage logs must not retain stale diagnostics or double-count a repeated epoch.

### PretrainingSeedReportTests.test_disabled_pretraining_with_unexpected_stage_logs_is_rejected

This test aims to verify that seed aggregation rejects stage logs excluded by saved configurations.

- **Test ID:** PSR06
- **Given:** Both LSNO configurations disable pretraining while complete pretraining CSVs remain present.
- **When:** Aggregate their saved reports.
- **Expect:** A pretraining ValueError before any output directory is created.
- **Why:** A diagnostic directory cannot silently override the declared experiment stage selection.


## test_lsno_preflight.py

### LSNOGridPreflightTests.test_default_modes_are_rejected_on_an_eight_by_eight_grid

This test aims to verify that LSNO rejects its default eight modes on an eight-by-eight grid.

- **Test ID:** LGP01
- **Given:** An eight-by-eight grid and the default warp_modes value of eight; layer constructors deliberately fail if called.
- **When:** Construct LSNO without running a forward pass.
- **Expect:** ValueError identifies modes and the incompatible grid before layer allocation.
- **Why:** A model with two eight-row Fourier blocks cannot execute on eight rows.

### LSNOGridPreflightTests.test_height_must_fit_both_fourier_blocks

This test aims to verify that LSNO checks the independent Fourier height limit during construction.

- **Test ID:** LGP02
- **Given:** Four modes on a seven-by-twenty grid whose real-FFT width is sufficient.
- **When:** Construct LSNO.
- **Expect:** ValueError identifies modes before a model can be used.
- **Why:** Positive and negative row blocks each need four of the seven rows.

### LSNOGridPreflightTests.test_even_and_odd_widths_must_fit_real_fft_columns

This test aims to verify that LSNO checks the real-FFT width limit for even and odd widths.

- **Test ID:** LGP03
- **Given:** Four modes on twelve-by-four and twelve-by-five grids, each with three real-FFT columns.
- **When:** Construct each LSNO.
- **Expect:** Both constructions raise ValueError identifying modes.
- **Why:** Sufficient height must not conceal a missing Fourier column on either width parity.

### LSNOGridPreflightTests.test_exact_fourier_limits_accept_even_and_odd_widths

This test aims to verify that LSNO executes at the exact Fourier mode limits.

- **Test ID:** LGP04
- **Given:** Four modes on eight-by-six and eight-by-seven grids, each with four real-FFT columns.
- **When:** Construct each model and predict a known nonconstant frame.
- **Expect:** All four modes remain configured and the zero-initialized model reproduces the frame.
- **Why:** Constructor checks must accept equality at both row-block and real-FFT column boundaries.

### LSNOGridPreflightTests.test_gaussian_height_radius_must_fit_current_grid

This test aims to verify that LSNO rejects an oversized Gaussian height radius during construction.

- **Test ID:** LGP05
- **Given:** An eight-by-twenty grid and Gaussian sigmas three and one half, requiring radii nine and two.
- **When:** Construct LSNO.
- **Expect:** ValueError identifies sigma before any forward pass.
- **Why:** Circular padding cannot apply a height radius of nine to eight rows.

### LSNOGridPreflightTests.test_gaussian_width_radius_must_fit_current_grid

This test aims to verify that LSNO rejects an oversized Gaussian width radius during construction.

- **Test ID:** LGP06
- **Given:** A twenty-by-eight grid and Gaussian sigmas one half and three, requiring radii two and nine.
- **When:** Construct LSNO.
- **Expect:** ValueError identifies sigma before any forward pass.
- **Why:** Sufficient height must not conceal a circular-padding radius larger than the width.

### LSNOGridPreflightTests.test_gaussian_radius_equal_to_each_axis_is_executable

This test aims to verify that LSNO executes when each Gaussian radius equals its grid dimension.

- **Test ID:** LGP07
- **Given:** A six-by-nine grid with Gaussian sigmas two and three, requiring radii six and nine.
- **When:** Construct LSNO and predict a known nonconstant frame.
- **Expect:** Both sigmas remain unchanged and the zero-initialized model reproduces the frame.
- **Why:** Circular padding permits equality, so constructor checks must not reject valid boundary radii.

### LSNOGridPreflightTests.test_downscaled_training_sigmas_are_validated_after_scaling

This test aims to verify that LSNO accepts training-grid sigmas whose scaled radii fit the current grid.

- **Test ID:** LGP08
- **Given:** An eight-by-sixteen current grid, a thirty-two-by-thirty-two training grid and sigmas eight and six.
- **When:** Construct LSNO and run a prediction after per-axis sigma scaling.
- **Expect:** Effective sigmas are exactly two and three, and the known frame is reproduced.
- **Why:** Checking unscaled sigmas against the smaller current grid would reject a valid transfer.

### LSNOGridPreflightTests.test_upscaled_height_sigma_is_rejected_during_construction

This test aims to verify that LSNO checks the effective height sigma after resolution scaling.

- **Test ID:** LGP09
- **Given:** A sixteen-by-twenty-four current grid, a four-by-twelve training grid and sigmas two and one.
- **When:** Construct LSNO with effective sigmas eight and two.
- **Expect:** ValueError identifies sigma because height radius twenty-four exceeds sixteen.
- **Why:** An unscaled sigma can fit even though its correctly transferred Gaussian cannot execute.

### LSNOGridPreflightTests.test_upscaled_width_sigma_is_rejected_during_construction

This test aims to verify that LSNO checks the effective width sigma after resolution scaling.

- **Test ID:** LGP10
- **Given:** A twenty-four-by-sixteen current grid, a twelve-by-four training grid and sigmas one and two.
- **When:** Construct LSNO with effective sigmas two and eight.
- **Expect:** ValueError identifies sigma because width radius twenty-four exceeds sixteen.
- **Why:** Width scaling must be checked independently of the valid height radius.

### LSNOGridPreflightTests.test_auto_sigmas_preserve_current_grid_scaling

This test aims to verify that LSNO preserves automatic per-axis smoothing scales.

- **Test ID:** LGP11
- **Given:** An eight-by-twenty current grid, a sixteen-by-eighty training grid and no explicit sigma.
- **When:** Construct LSNO.
- **Expect:** Effective sigmas remain exactly one eighth and five sixteenths.
- **Why:** Preflight must preserve the current-grid automatic sigma rule instead of clamping or rescaling it again.

### LSNOGridPreflightTests.test_mode_types_keep_clear_integer_errors

This test aims to verify that LSNO rejects noninteger warp mode declarations clearly.

- **Test ID:** LGP12
- **Given:** Warp modes declared as True, 2.0, a string or None.
- **When:** Construct LSNO for each declaration.
- **Expect:** TypeError identifies modes and the integer requirement.
- **Why:** Shape compatibility arithmetic must not mask the existing mode type contract.

### LSNOGridPreflightTests.test_nonpositive_modes_keep_clear_range_errors

This test aims to verify that LSNO rejects nonpositive warp mode counts clearly.

- **Test ID:** LGP13
- **Given:** Warp mode counts zero and negative one.
- **When:** Construct LSNO for each count.
- **Expect:** ValueError identifies modes and requires at least one.
- **Why:** The fixed-grid preflight must preserve the existing positive-mode contract.

### LSNOGridPreflightTests.test_modes_are_checked_against_current_grid_only

This test aims to verify that LSNO permits modes that fit the current grid but not the training reference grid.

- **Test ID:** LGP14
- **Given:** Four warp modes on an eight-by-twelve current grid with a two-by-two training reference grid.
- **When:** Construct LSNO with automatic smoothing scales.
- **Expect:** Construction succeeds with all four warp modes unchanged.
- **Why:** Transport Fourier blocks execute on the current grid; the training reference sets shearlet and sigma conventions.

### LSNOGridPreflightTests.test_nonfinite_effective_sigma_has_a_configuration_error

This test aims to verify that LSNO rejects sigma scaling that overflows.

- **Test ID:** LGP15
- **Given:** A finite sigma of 1e308 on a two-by-two current and training grid.
- **When:** Construct LSNO, whose sigma multiplication overflows before division.
- **Expect:** ValueError identifies the nonfinite effective warp_sigma.
- **Why:** Scalar scaling must fail clearly before Gaussian radius calculation or layer allocation.

### LSNOGridPreflightTests.test_zero_effective_sigma_has_a_configuration_error

This test aims to verify that LSNO rejects sigma scaling that underflows to zero.

- **Test ID:** LGP16
- **Given:** The smallest positive float sigma on a two-by-two current and eight-by-eight training grid.
- **When:** Construct LSNO, scaling sigma by one quarter.
- **Expect:** ValueError identifies the nonpositive effective warp_sigma.
- **Why:** A positive declared sigma can become zero numerically and invalidate Gaussian division.

### LSNOGridPreflightTests.test_overflowing_gaussian_radius_has_a_configuration_error

This test aims to verify that LSNO rejects an unrepresentable Gaussian radius clearly.

- **Test ID:** LGP17
- **Given:** A finite effective sigma of 8e307 on a two-by-two grid.
- **When:** Construct LSNO, multiplying the effective sigma by three for Gaussian support.
- **Expect:** ValueError identifies warp_sigma and its Gaussian radius instead of an OverflowError from ceil.
- **Why:** An oversized finite smoothing scale is an invalid configuration, including when its radius overflows.


## test_lsno_comparison_preflight.py

### LSNOComparisonPreflightTests.test_last_lsno_invalid_modes_fail_before_earlier_models_run

This test aims to verify that comparison preflight rejects invalid LSNO grid modes early.

- **Test ID:** LCP01
- **Given:** An 8-by-8 generated case with model order FNO, SNO, LSNO and five LSNO warp modes.
- **When:** Start the comparison using real constructors for all three models.
- **Expect:** A modes ValueError before any model run, training call or campaign directory is created.
- **Why:** Invalid LSNO transport dimensions must not waste earlier FNO/SNO training.

### LSNOComparisonPreflightTests.test_last_lsno_scaled_sigma_fails_before_earlier_models_run

This test aims to verify that comparison preflight rejects an oversized effective LSNO sigma.

- **Test ID:** LCP02
- **Given:** Model order FNO, SNO, LSNO on grid eight, training grid two and warp_sigma one.
- **When:** Start the comparison, scaling LSNO's sigma to four and its Gaussian radius to twelve.
- **Expect:** A sigma ValueError before any model run, training call or campaign directory is created.
- **Why:** The runtime grid must fit the scaled smoothing radius before a comparison begins training.


## test_well_worker_contexts.py

### WellWorkerContextTests.test_serialized_workers_preserve_native_joint_training_windows

This test aims to verify that native joint windows survive actual spawn and forkserver workers.

- **Test ID:** WWC01
- **Given:** Both native datasets, two five-frame training trajectories, history two and rollout two.
- **When:** Iterate seeded training windows in each available serialized context and with workers zero.
- **Expect:** All four windows and optional static masks exactly match direct native slices and serial batches.
- **Why:** Pickle success alone does not establish worker HDF5 reads or preservation of window/channel order.

### WellWorkerContextTests.test_serialized_workers_preserve_complete_official_heldout_trajectories

This test aims to verify that serialized Well workers retain exact official held-out forecasts.

- **Test ID:** WWC02
- **Given:** Native valid/test roles with distinct amplitudes and Helmholtz's binary static mask.
- **When:** Read each complete held-out role through spawn/forkserver and zero-worker data modules.
- **Expect:** Exactly two histories, three-frame targets and optional masks equal the declared native records.
- **Why:** Training windows and process serialization must not resplit, reorder or shorten held-out data.

### WellWorkerContextTests.test_serialized_workers_preserve_all_native_one_step_pretraining_windows

This test aims to verify that PretrainingData reads native one-step windows in serialized workers.

- **Test ID:** WWC03
- **Given:** Both native datasets with three valid one-step starts per training trajectory.
- **When:** Iterate the real transport data module with each available serialized context and workers zero.
- **Expect:** All six histories, one-frame targets and optional masks equal training-only native slices.
- **Why:** Enabling safe worker startup must apply to transport pretraining as well as joint training.

### WellWorkerContextTests.test_immutable_record_mapping_still_fails_serialized_worker_preflight

This test aims to verify that serialized worker preflight still rejects immutable Record mappings.

- **Test ID:** WWC04
- **Given:** An in-memory mapping whose real Datum Records contain non-picklable immutable metadata.
- **When:** Construct lazy loaders with a bound mapping reader and spawn or forkserver.
- **Expect:** A serialization TypeError before creating or iterating any worker.
- **Why:** Well-specific serialization must not silently force fork or bypass checks for other readers.


## test_well_pretraining.py

### NativePretrainingWindowTests.test_lazy_setup_does_not_read_any_native_trajectory

This test aims to verify that PretrainingData setup uses only source metadata.

- **Test ID:** WPT01
- **Given:** Both native Well datasets with declared layouts and official roles.
- **When:** Set up transport loaders while native trajectory reads deliberately fail.
- **Expect:** Six one-step windows are declared without reading any source values.
- **Why:** Setting up pretraining must not eagerly load an entire external collection.

### NativePretrainingWindowTests.test_every_native_training_start_has_one_teacher_forced_target

This test aims to verify that native pretraining covers every valid one-step start.

- **Test ID:** WPT02
- **Given:** Two five-frame train trajectories with two observed frames.
- **When:** Read all six indexed transport windows for each dataset.
- **Expect:** Starts zero, one and two each preserve exact history, next frame and optional mask.
- **Why:** Pretraining must retain all teacher-forced starts independently of joint rollout settings.

### NativePretrainingWindowTests.test_epoch_reads_only_training_records_with_one_cached_read_per_trajectory

This test aims to verify that lazy transport epochs reuse only training reads.

- **Test ID:** WPT03
- **Given:** Distinct native train, valid and test identities and three starts per trajectory.
- **When:** Iterate a whole two-sample transport epoch while recording native reads.
- **Expect:** Each train identity is read once and no held-out identity is accessed.
- **Why:** Training-only membership and trajectory-block caching prevent leakage and repeated HDF5 scans.

### NativePretrainingWindowTests.test_scaling_preserves_mask_and_matches_dynamic_only_one_step_objective

This test aims to verify that pretraining scales dynamic values and leaves geometry physical.

- **Test ID:** WPT04
- **Given:** Native pressure and mask, with a scale fitted only on training dynamic channels.
- **When:** Evaluate a real LSNO transport step and observe its actual model input.
- **Expect:** History and target use their saved scales, while the appended mask remains binary.
- **Why:** Normalizing or scoring static geometry changes the proposed transport objective.

### NativePretrainingWindowTests.test_uneven_lazy_windows_pad_distributed_ranks

This test aims to verify that distributed native pretraining pads its one-step population.

- **Test ID:** WPT05
- **Given:** Six one-step training windows distributed across four ranks.
- **When:** Combine every rank's seeded transport sampler.
- **Expect:** Eight assignments cover all six real windows, with two explicit training repeats.
- **Why:** The transport stage must accept the same nondivisible populations as joint training.

### NativePretrainingRunnerTests.test_actual_native_runner_completes_transport_joint_and_test_stages

This test aims to verify that the actual runner connects Well transport to joint evaluation.

- **Test ID:** WPT06
- **Given:** Both native rectangular datasets and one real CPU epoch per training stage.
- **When:** Run transport pretraining, restore its checkpoint, train jointly and test separately.
- **Expect:** Both stage checkpoints, completed statuses and finite full-test relative errors.
- **Why:** Loader-only checks cannot establish that the source guard and stage orchestration are fixed.

### NativePretrainingRunnerTests.test_native_transport_checkpoint_freezes_core_while_learning_warp

This test aims to verify that native transport training preserves the frozen shearlet core.

- **Test ID:** WPT07
- **Given:** The runner's seed-17 LSNO initialization for each native dataset.
- **When:** Compare its parameters with the actual completed transport checkpoint.
- **Expect:** Every core parameter is unchanged, and at least one warp parameter has learned.
- **Why:** Integrating external data must preserve the scientific separation of transport pretraining.

### NativePretrainingRunnerTests.test_joint_training_changes_core_after_native_transport_handoff

This test aims to verify that the native transport checkpoint restores core optimization.

- **Test ID:** WPT08
- **Given:** Actual transport and joint checkpoints from both native datasets.
- **When:** Compare trainable core parameters across the stage handoff.
- **Expect:** At least one core parameter changes during joint training for each dataset.
- **Why:** Frozen transport-only state must not accidentally persist into the joint optimizer.

### NativePretrainingRunnerTests.test_stages_reuse_training_only_scales_and_exact_official_membership

This test aims to verify that both native training stages share saved train-only scales.

- **Test ID:** WPT09
- **Given:** Native held-out amplitudes at least 100 larger than training amplitudes.
- **When:** Inspect stage checkpoint buffers, saved normalization and source membership.
- **Expect:** Training-only scales agree in both checkpoints and saved roles exactly match the source.
- **Why:** Enabling transport pretraining must not refit on held-out fields or invent new folds.

### NativePretrainingRunnerTests.test_resume_reuses_completed_transport_without_refitting_or_rewriting_inputs

This test aims to verify that native resume continues from the saved transport stage.

- **Test ID:** WPT10
- **Given:** A Helmholtz run interrupted after its transport checkpoint was completed.
- **When:** Resume with normalization refitting deliberately forbidden.
- **Expect:** Only fit and test workers launch; membership, normalization and transport bytes stay identical.
- **Why:** Resuming must retain the exact source declaration and learned transport initialization.

### NativePretrainingRunnerTests.test_complete_native_transport_pipeline_preserves_raw_file_bytes

This test aims to verify that Well pretraining never modifies the external collection.

- **Test ID:** WPT11
- **Given:** Exact native HDF5 file names and bytes before either training stage.
- **When:** Complete transport pretraining, joint training and checkpoint test evaluation.
- **Expect:** Every original raw file remains byte-identical for both datasets.
- **Why:** Source normalization and checkpoint state belong to experiment outputs, not native data files.

### NativePretrainingRunnerTests.test_pretraining_plot_exists_before_joint_training_can_fail

This test aims to verify that completed pretraining diagnostics survive a later joint-stage failure.

- **Test ID:** WPT13
- **Given:** Actual Helmholtz transport training and an intentional failure at joint-worker launch.
- **When:** Inspect the diagnostic image captured before that joint worker starts.
- **Expect:** A complete, nonblank PNG already exists from the real pretraining epoch logs.
- **Why:** A later training failure must not hide the diagnostics of a completed transport stage.

### NativePretrainingRunnerTests.test_completed_native_runs_save_both_stage_figures

This test aims to verify that actual native runs save distinct joint and transport loss figures.

- **Test ID:** WPT14
- **Given:** Completed one-epoch pretraining and joint fits for both native datasets, including resumed Helmholtz.
- **When:** Open each stage figure saved automatically in the model output directory.
- **Expect:** Both loss.png and pretraining.png decode as nonblank PNGs for every run.
- **Why:** Mocked metric histories cannot establish that real logger paths and automatic stage plotting agree.

### NativeDistributedPretrainingTests.test_two_rank_padded_lazy_transport_can_continue_to_joint_training

This test aims to verify that padded native transport hands off through real two-rank training.

- **Test ID:** WPT12
- **Given:** One masked Helmholtz train trajectory yielding three one-step windows for two ranks.
- **When:** Fit real CPU DDP transport, restore core trainability and fit jointly with padded held-out roles.
- **Expect:** Transport changes the warp only, then joint training changes the core and logs finite validation.
- **Why:** Simulated sampler coverage cannot establish distributed synchronization or static-channel handoff.

## test_distributed_padding.py

### MaskedEvaluationTests.test_masked_mse_uses_only_real_normalized_trajectories

This test aims to verify that masked evaluation excludes padding from normalized MSE.

- **Test ID:** DPAD01
- **Given:** Two real trajectories, one padded zero target and scales two and four.
- **When:** Evaluate the mixed batch using MSE.
- **Expect:** The two-channel, two-step mean is exactly 1.7265625.
- **Why:** Duplicate or synthetic evaluation examples must not alter the task loss.

### MaskedEvaluationTests.test_masked_relative_l2_uses_physical_units

This test aims to verify that masked evaluation computes physical-unit relative L2.

- **Test ID:** DPAD02
- **Given:** Two real trajectories with unequal channel scales and one zero-target pad.
- **When:** Evaluate the normalized forecast and restore its physical units.
- **Expect:** The error is the mean of sqrt(90/228) and sqrt(56/160).
- **Why:** Masking must preserve physical-unit metrics and exclude undefined padded ratios.

### MaskedEvaluationTests.test_masked_batch_forwards_all_entries_before_metric_selection

This test aims to verify that masked evaluation forwards padding with real entries.

- **Test ID:** DPAD03
- **Given:** A mixed three-entry batch requiring two forecast steps.
- **When:** Evaluate the batch.
- **Expect:** Both model calls contain all three entries.
- **Why:** Every distributed rank must execute the same number of model forwards.

### MaskedEvaluationTests.test_masked_batch_accumulates_real_population_weight

This test aims to verify that masked evaluation accumulates its real trajectory count.

- **Test ID:** DPAD04
- **Given:** A three-entry batch with two real trajectories.
- **When:** Accumulate validation metrics and finish the epoch.
- **Expect:** The count is two; already reduced means log once without another rank mean.
- **Why:** Real observation counts must use a sum reduction, avoiding integer rank averages.

### MaskedEvaluationTests.test_all_padding_accumulates_finite_zero_with_zero_population

This test aims to verify that an all-padding rank participates without metric weight.

- **Test ID:** DPAD05
- **Given:** Three padding entries including zero-norm targets.
- **When:** Evaluate the padding-only test batch before global epoch reduction.
- **Expect:** Both local metric sums and the local population remain finite zeros.
- **Why:** More ranks than trajectories must neither divide by zero nor count repeats.

### MaskedEvaluationTests.test_masked_batch_preserves_static_conditioning_at_each_step

This test aims to verify that masked evaluation preserves static model conditioning.

- **Test ID:** DPAD06
- **Given:** Three distinct static values accompanying a normalized two-channel batch.
- **When:** Forecast two steps with a validity mask.
- **Expect:** Every model input retains static values seven, eight and nine unchanged.
- **Why:** Padding metadata must not normalize, remove or reorder the spatial mask.

### MaskedEvaluationTests.test_validity_mask_rejects_nonboolean_values

This test aims to verify that evaluation requires boolean validity values.

- **Test ID:** DPAD07
- **Given:** Integer or floating values instead of a boolean validity tensor.
- **When:** Evaluate each malformed batch.
- **Expect:** An error identifies evaluation validity as requiring a boolean tensor.
- **Why:** Numeric indexing must not silently select a different scientific population.

### MaskedEvaluationTests.test_validity_mask_rejects_nonvector_shapes

This test aims to verify that evaluation requires one validity value per trajectory.

- **Test ID:** DPAD08
- **Given:** Scalar, column-vector or wrong-length boolean validity tensors.
- **When:** Evaluate each malformed batch.
- **Expect:** An error requires one validity entry per trajectory.
- **Why:** Broadcasting or truncating validity would silently change held-out membership.

### MaskedEvaluationTests.test_zero_global_population_is_rejected

This test aims to verify that evaluation rejects an entirely empty real population.

- **Test ID:** DPAD15
- **Given:** A single-process epoch whose entries are all marked as padding.
- **When:** Finish evaluation after forwarding the local placeholders.
- **Expect:** A ValueError requires at least one valid trajectory.
- **Why:** A globally empty population has no scientific mean and must not produce NaN.

### DistributedPaddingTests.test_two_rank_validation_excludes_repeated_trajectory

This test aims to verify that real distributed validation ignores repeated padding.

- **Test ID:** DPAD09
- **Given:** Three distinct held-out trajectories and two CPU ranks.
- **When:** Validate with a per-rank batch size of two.
- **Expect:** MSE and physical relative L2 match the three-trajectory analytic means.
- **Why:** Padding the split to four entries must not weight the first trajectory twice.

### DistributedPaddingTests.test_two_rank_validation_handles_rank_with_only_padding

This test aims to verify that real distributed validation handles an empty real rank.

- **Test ID:** DPAD10
- **Given:** One validation trajectory distributed over two CPU ranks.
- **When:** Validate both equally sized padded rank workloads.
- **Expect:** Finite synchronized errors equal that single real trajectory's errors.
- **Why:** A zero-population rank must join reduction without bias or deadlock.

### DistributedPaddingTests.test_two_rank_test_excludes_repeated_trajectory

This test aims to verify that real distributed testing ignores repeated padding.

- **Test ID:** DPAD11
- **Given:** Three distinct test trajectories and two CPU ranks.
- **When:** Test with a per-rank batch size of two.
- **Expect:** Both test metrics match independently calculated three-trajectory means.
- **Why:** Final scientific scores must have exactly the official test population.

### DistributedPaddingTests.test_two_rank_test_handles_rank_with_only_padding

This test aims to verify that real distributed testing handles an empty real rank.

- **Test ID:** DPAD12
- **Given:** One test trajectory and two CPU ranks.
- **When:** Compute test metrics while one rank forwards padding only.
- **Expect:** Finite metrics equal the single trajectory's analytic errors.
- **Why:** Test splits smaller than device count must remain usable and unbiased.

### DistributedPaddingTests.test_two_rank_validation_weights_partial_final_batches

This test aims to verify that distributed validation weights partial batches correctly.

- **Test ID:** DPAD13
- **Given:** Five validation trajectories, two ranks and batch size two per rank.
- **When:** Reduce the full batches and final single-entry batches.
- **Expect:** Both metrics match five-trajectory means rather than batch means.
- **Why:** Final padding and partial batches must both contribute their real counts.

### DistributedPaddingTests.test_best_checkpoint_uses_unpadded_validation_score

This test aims to verify that checkpoint selection receives unpadded validation metrics.

- **Test ID:** DPAD14
- **Given:** Two CPU ranks, three validation trajectories and negligible model updates.
- **When:** Fit one epoch and save the best checkpoint by physical relative L2.
- **Expect:** Its recorded best score equals the three-trajectory analytic mean.
- **Why:** Padding must not silently change the criterion selecting model weights.

### DistributedPaddingTests.test_two_rank_training_pads_multiple_start_windows_each_epoch

This test aims to verify that distributed sliding-window training pads uneven windows.

- **Test ID:** DPAD16
- **Given:** Three four-frame trajectories, history one, rollout one and two CPU ranks.
- **When:** Fit two epochs with batch size two while validating a singleton split.
- **Expect:** Each epoch has all nine windows plus one repeat, five per rank and six total updates.
- **Why:** Multi-start padding must preserve coverage, epoch shuffling and synchronized updates.

## test_well_full_pipeline.py

### WellFullPipelineTests.test_cli_trains_six_independently_owned_models

This test aims to verify that one CLI call trains all three models for both datasets.

- **Test ID:** WFULL01
- **Given:** Native scalar/vector flow and masked acoustic roles with one CPU epoch and one seed.
- **When:** Run the actual CLI, replacing only model sizes with small real architectures.
- **Expect:** Six distinct validation-best checkpoints and completed FNO/SNO/LSNO runs.
- **Why:** Separate mocked physics and real training tests do not establish their complete connection.

### WellFullPipelineTests.test_real_forecasts_score_every_test_trajectory_with_default_physics

This test aims to verify that actual trained forecasts receive complete physical scoring.

- **Test ID:** WFULL02
- **Given:** Two native test records per problem, with all four acoustic defaults including harmonic.
- **When:** Inspect reports and numeric arrays produced by the unmocked CLI pipeline.
- **Expect:** Every model has all records and remaining steps, float64 finite physics and matching identities.
- **Why:** A script must not stop at training or silently omit diagnostics when it evaluates real operators.

### WellFullPipelineTests.test_cli_publishes_seed_comparisons_and_physical_result_tables

This test aims to verify that the CLI aggregates its actual trained physical reports.

- **Test ID:** WFULL03
- **Given:** Completed one-seed flow and acoustic evaluations for all three models.
- **When:** Inspect each dataset's final aggregate report.
- **Expect:** The correct seed/model population, physical table metrics and zero single-seed uncertainty.
- **Why:** Producing per-model metrics alone is insufficient for the requested experiment comparisons.

### WellFullPipelineTests.test_cli_renders_individual_examples_and_dedicated_comparison_plots

This test aims to verify that the complete CLI produces real forecast and metric images.

- **Test ID:** WFULL04
- **Given:** One requested field example per model with GIF stride one.
- **When:** Complete actual training, test scoring and aggregation for both datasets.
- **Expect:** Individual PNG/GIF forecasts, dedicated physical plots and aggregate rollout/loss figures.
- **Why:** Existing report numbers do not prove that the script invokes its plotting and animation stages.

### WellFullPipelineTests.test_full_training_and_reporting_preserve_every_native_file_byte

This test aims to verify that complete CLI execution preserves its native inputs.

- **Test ID:** WFULL05
- **Given:** Exact bytes of all six official HDF5 role files before invoking the CLI.
- **When:** Train six real operators and produce all reports, plots and animations.
- **Expect:** Identical native filenames and bytes afterward.
- **Why:** Reading fields, masks and frequency metadata must not mutate the authoritative source collection.

## test_physics_selection.py

### PhysicsSelectionTests.test_defaults_select_source_specific_diagnostics

This test aims to verify that default profiles select source-specific physical quantities.

- **Test ID:** PSEL01
- **Given:** Both supported native Well problems.
- **When:** Obtain default physical evaluation profiles.
- **Expect:** Flow includes mass/enstrophy/positivity and acoustics has exactly amplitude/phase/harmonic/power.
- **Why:** Fluid conservation metrics must not be assigned to a complex acoustic pressure field.

### PhysicsSelectionTests.test_none_disables_physical_scoring

This test aims to verify that None explicitly disables physical scoring.

- **Test ID:** PSEL02
- **Given:** A supported radiative source with no diagnostic selection.
- **When:** Normalize its profile.
- **Expect:** An empty metric list and empty options.
- **Why:** Existing direct driver calls must retain ordinary error-only evaluation.

### PhysicsSelectionTests.test_omitted_dataset_is_disabled

This test aims to verify that an omitted source receives no unsolicited diagnostics.

- **Test ID:** PSEL03
- **Given:** An explicit file selecting only flow mass.
- **When:** Normalize both dataset profiles.
- **Expect:** The acoustic metric list is empty.
- **Why:** A selective configuration must not silently enable defaults for an omitted experiment.

### PhysicsSelectionTests.test_duplicate_metric_names_are_rejected

This test aims to verify that physical metric selections reject duplicate names.

- **Test ID:** PSEL04
- **Given:** Two entries naming mass.
- **When:** Normalize the flow profile.
- **Expect:** A ValueError naming duplicates.
- **Why:** Duplicate names cannot define two independently owned report columns.

### PhysicsSelectionTests.test_metric_must_belong_to_the_selected_problem

This test aims to verify that selections reject a quantity unavailable for the problem.

- **Test ID:** PSEL05
- **Given:** Acoustic phase requested for density/velocity flow.
- **When:** Normalize the profile.
- **Expect:** A ValueError identifying unsupported phase.
- **Why:** A plausible metric name must not trigger an unrelated physical interpretation.

### PhysicsSelectionTests.test_unknown_options_are_rejected

This test aims to verify that option spelling errors are rejected.

- **Test ID:** PSEL06
- **Given:** A mass profile containing the misspelled option gama.
- **When:** Normalize the profile.
- **Expect:** A ValueError naming gama.
- **Why:** Ignoring misspelled physical parameters would produce an unintended experiment.

### PhysicsSelectionTests.test_internal_energy_requires_explicit_gamma

This test aims to verify that thermal energy requires an explicit equation of state.

- **Test ID:** PSEL07
- **Given:** Internal or total energy without gamma.
- **When:** Normalize each requested profile.
- **Expect:** A ValueError naming gamma.
- **Why:** Pressure cannot be converted to internal energy through an invented material parameter.

### PhysicsSelectionTests.test_gamma_must_be_finite_and_greater_than_one

This test aims to verify that gamma respects the ideal-gas thermal-energy domain.

- **Test ID:** PSEL08
- **Given:** Gamma values below or at one, infinite, or NaN.
- **When:** Normalize a thermal-energy selection.
- **Expect:** A ValueError before numerical scoring.
- **Why:** The factor one over gamma minus one must have a finite positive meaning.

### PhysicsSelectionTests.test_cold_fraction_requires_an_explicit_threshold

This test aims to verify that phase fractions require a declared temperature threshold.

- **Test ID:** PSEL09
- **Given:** Cold mass fraction without cold_temperature.
- **When:** Normalize the selection.
- **Expect:** A ValueError naming cold_temperature.
- **Why:** Test data must not be used to fit a favorable phase definition.

### PhysicsSelectionTests.test_temperature_histogram_requires_explicit_edges

This test aims to verify that histograms require declared bin edges.

- **Test ID:** PSEL10
- **Given:** Temperature histogram without temperature_bins.
- **When:** Normalize the selection.
- **Expect:** A ValueError naming temperature_bins.
- **Why:** Every model and seed must use the same predeclared temperature intervals.

### PhysicsSelectionTests.test_profile_copies_caller_owned_lists

This test aims to verify that normalized profiles own their nested selection lists.

- **Test ID:** PSEL11
- **Given:** Caller-owned metric and temperature-edge lists.
- **When:** Normalize then mutate both caller lists.
- **Expect:** The normalized profile preserves its original metric and edges.
- **Why:** Later caller mutation must not change the recorded scientific definition.

### PhysicsSelectionTests.test_saved_profile_cannot_name_another_dataset

This test aims to verify that saved profile identities match their requested source.

- **Test ID:** PSEL12
- **Given:** A flow request carrying the acoustic dataset identity.
- **When:** Normalize its saved profile.
- **Expect:** A ValueError naming the differing dataset.
- **Why:** Report profiles must not be replayed against a different physical problem.

### PhysicsSelectionTests.test_unknown_dataset_keys_are_rejected

This test aims to verify that per-dataset files reject unknown source names.

- **Test ID:** PSEL13
- **Given:** A misspelled dataset key.
- **When:** Normalize the complete profile file.
- **Expect:** A ValueError naming the unknown dataset.
- **Why:** A typo must not disable the intended diagnostics without notice.

### PhysicsSelectionTests.test_histogram_edges_must_increase

This test aims to verify that temperature bins form strictly increasing intervals.

- **Test ID:** PSEL14
- **Given:** Repeated or reversed positive temperature edges.
- **When:** Normalize each histogram profile.
- **Expect:** A ValueError identifying increasing edges.
- **Why:** Overlapping or zero-width bins cannot define consistent phase fractions.

### PhysicsSelectionTests.test_boolean_mask_option_is_not_an_integer_declaration

This test aims to verify that mask convention uses an explicit integer declaration.

- **Test ID:** PSEL15
- **Given:** Boolean True as fluid_mask_value.
- **When:** Normalize the acoustic profile.
- **Expect:** A ValueError naming fluid_mask_value.
- **Why:** Physical mask interpretation must be a declared zero or one, not an implicitly coerced flag.

## test_physical_grid.py

### PhysicalGridTests.test_cell_center_quadrature_keeps_full_endpoint_cell_areas

This test aims to verify that coordinate_weights assigns every center its complete cell area.

- **Test ID:** PGRID01
- **Given:** Three x centers spaced two units and two y centers spaced three units.
- **When:** Compute area weights and integrate a constant field of value four.
- **Expect:** All six cells weigh six and the integral is 144.
- **Why:** Cell centers are not endpoint samples of a trapezoid quadrature.

### PhysicalGridTests.test_descending_coordinates_preserve_batched_complex_integrals

This test aims to verify that integrate uses positive areas for descending physical axes.

- **Test ID:** PGRID02
- **Given:** Reversed centers with six-unit cell areas and two constant complex-valued frames.
- **When:** Integrate the final x,y axes.
- **Expect:** The leading frame axis remains and both complex integrals have their analytical values.
- **Why:** Coordinate orientation must not reverse physical area or discard complex pressure information.

### PhysicalGridTests.test_periodic_stencil_matches_a_physical_fourier_mode_on_both_orientations

This test aims to verify that derivative applies the signed-spacing centered periodic stencil.

- **Test ID:** PGRID03
- **Given:** Eight centers spanning a periodic length four with a single sine mode.
- **When:** Differentiate either ascending or reversed samples along x.
- **Expect:** Cosine amplitudes equal sin(k*dx)/dx, the independent centered-stencil symbol.
- **Why:** Unit-index spacing and a reversed-coordinate sign error both give incorrect physical vorticity.

### PhysicalGridTests.test_two_cell_periodic_stencil_has_zero_nyquist_response

This test aims to verify that a two-cell periodic derivative explicitly returns zero.

- **Test ID:** PGRID04
- **Given:** Two unequal periodic cell values.
- **When:** Apply the centered periodic derivative.
- **Expect:** Exactly zero because left and right neighbors coincide.
- **Why:** The tiny-grid convention must not silently substitute a nonperiodic derivative.

### PhysicalGridTests.test_nonperiodic_edges_differentiate_a_quadratic_without_wrapping

This test aims to verify that nonperiodic derivative uses physical one-sided edge stencils.

- **Test ID:** PGRID05
- **Given:** A quadratic on four ascending or descending y centers.
- **When:** Differentiate y with periodic=False.
- **Expect:** The exact derivative 2*y at both boundaries and every interior center.
- **Why:** Wrapping an open y boundary would create a spurious shear and enstrophy spike.

### PhysicalGridTests.test_two_cell_open_axis_uses_the_linear_edge_stencil

This test aims to verify that a two-cell nonperiodic axis retains its linear slope.

- **Test ID:** PGRID06
- **Given:** Values of 3*y+2 at two y centers separated by four physical units.
- **When:** Differentiate without periodic wrapping.
- **Expect:** Both edge derivatives equal three.
- **Why:** Second-order edge stencils need three cells and cannot be used on the smallest supported grid.

### PhysicalGridTests.test_nonuniform_coordinates_are_rejected

This test aims to verify that uniform-grid operators reject genuinely unequal cell spacing.

- **Test ID:** PGRID07
- **Given:** Finite monotone centers with spacings one and two.
- **When:** Request Cartesian cell weights.
- **Expect:** A uniform-spacing ValueError rather than a fabricated constant area.
- **Why:** Integrals and finite differences require an explicit shared discretization contract.

### PhysicalGridTests.test_repeated_or_reordered_coordinates_are_rejected

This test aims to verify that physical operators require strictly monotone centers.

- **Test ID:** PGRID08
- **Given:** A duplicate center or a center sequence that reverses direction.
- **When:** Request Cartesian cell weights.
- **Expect:** A monotonicity ValueError.
- **Why:** Zero or ambiguous signed spacing does not define a physical derivative axis.

### PhysicalGridTests.test_nonfinite_coordinates_are_rejected

This test aims to verify that physical grid weights refuse nonfinite positions.

- **Test ID:** PGRID09
- **Given:** A coordinate vector containing NaN or infinity.
- **When:** Request cell areas.
- **Expect:** A finite-coordinate ValueError.
- **Why:** Unknown physical locations cannot produce meaningful integral measures.

### PhysicalGridTests.test_integral_rejects_a_mismatched_spatial_shape

This test aims to verify that integrate matches its final axes to physical coordinates.

- **Test ID:** PGRID10
- **Given:** A 2x3 field and coordinate vectors declaring a 3x2 grid.
- **When:** Integrate the field.
- **Expect:** A coordinate-size ValueError instead of broadcasting or transposing silently.
- **Why:** Native x/y identity must remain explicit on rectangular meshes.

### PhysicalGridTests.test_native_float32_roundoff_does_not_reject_uniform_centers

This test aims to verify that stored float32 coordinate roundoff preserves a uniform-grid declaration.

- **Test ID:** PGRID11
- **Given:** 384 nominally equally spaced centers stored as float32.
- **When:** Compute Cartesian weights using their supplied precision.
- **Expect:** Finite positive equal areas consistent with the declared endpoint span.
- **Why:** Native single-precision coordinate rounding is not a scientifically nonuniform mesh.

### PhysicalGridTests.test_grid_operations_leave_caller_arrays_unchanged

This test aims to verify that derivative and integrate never mutate caller-owned fields or coordinates.

- **Test ID:** PGRID12
- **Given:** Read-only field and coordinate arrays with saved byte copies.
- **When:** Evaluate a derivative and integral.
- **Expect:** Operations succeed and every input remains byte-identical.
- **Why:** Evaluation must not alter observations reused by another model or seed.

### PhysicalGridTests.test_coordinate_vectors_require_at_least_two_cell_centers

This test aims to verify that physical cell quadrature refuses an undetermined axis spacing.

- **Test ID:** PGRID13
- **Given:** A single spatial center without a declared cell width.
- **When:** Request Cartesian area weights.
- **Expect:** A minimum-coordinate-count ValueError.
- **Why:** One location alone cannot determine a physical cell area.

### PhysicalGridTests.test_nonfinite_field_values_are_rejected

This test aims to verify that integrate refuses nonfinite spatial field values.

- **Test ID:** PGRID14
- **Given:** A correctly shaped field containing infinity.
- **When:** Integrate the field.
- **Expect:** A finite-array ValueError.
- **Why:** A numerical failure must propagate instead of yielding an apparently valid physical integral.

### PhysicalGridTests.test_derivative_requires_matching_coordinate_count

This test aims to verify that derivative matches its selected axis to its coordinate vector.

- **Test ID:** PGRID15
- **Given:** A three-cell field axis with only two coordinates.
- **When:** Differentiate along that axis.
- **Expect:** A coordinate-count ValueError.
- **Why:** A physical spacing cannot be applied to a different declared mesh silently.

## test_flow_metrics.py

### FlowMetricTests.test_mass_integral_uses_physical_cell_area

This test aims to verify that evaluate_flow integrates density over complete physical cells.

- **Test ID:** FLOW01
- **Given:** Nine six-unit cells with reference density two and predicted density three.
- **When:** Evaluate mass over both forecast frames.
- **Expect:** Reference mass 108, prediction 162 and absolute discrepancy 54 at every step.
- **Why:** A raw pixel sum would misstate physical mass and its forecast error.

### FlowMetricTests.test_momentum_uses_channel_descriptors_instead_of_fixed_positions

This test aims to verify that momentum components follow named channels after storage reordering.

- **Test ID:** FLOW02
- **Given:** Density two and velocity components three and minus four stored in a shuffled channel order.
- **When:** Evaluate both Cartesian momentum integrals on a nine-unit domain.
- **Expect:** Momentum x equals 54 and momentum y equals minus 72.
- **Why:** Physical components must not be inferred from a hardcoded packed-channel offset.

### FlowMetricTests.test_kinetic_energy_is_density_weighted_velocity_squared

This test aims to verify that kinetic_energy is half the integral of density times speed squared.

- **Test ID:** FLOW03
- **Given:** Nine unit cells, density two and a constant velocity of (3,4).
- **When:** Evaluate kinetic energy.
- **Expect:** The physical integral is 225 rather than a channel-averaged mean square.
- **Why:** Density, pressure and velocity have different meanings and cannot be pooled into energy.

### FlowMetricTests.test_enstrophy_uses_open_y_shear_derivatives

This test aims to verify that enstrophy differentiates the nonperiodic shear direction without wrapping.

- **Test ID:** FLOW04
- **Given:** A three-by-three unit grid with reference v_x=2*y and prediction v_x=3*y, both v_y=0.
- **When:** Evaluate half the domain integral of squared vorticity.
- **Expect:** Reference enstrophy 18, prediction 40.5 and discrepancy 22.5.
- **Why:** Periodically joining the y endpoints would corrupt a laminar open-boundary shear profile.

### FlowMetricTests.test_vorticity_error_compares_fields_even_when_rms_values_match

This test aims to verify that vorticity error is field RMSE rather than the difference of RMS magnitudes.

- **Test ID:** FLOW05
- **Given:** Opposite linear shears with equal vorticity RMS magnitude two.
- **When:** Evaluate vorticity diagnostics.
- **Expect:** Both observable RMS curves equal two but their field RMSE equals four.
- **Why:** Opposite rotational structure must not appear accurate merely because its magnitude matches.

### FlowMetricTests.test_turbulent_rms_removes_the_density_weighted_mean_shear_profile

This test aims to verify that turbulent_rms removes each y row's Favre mean along periodic x.

- **Test ID:** FLOW06
- **Given:** A laminar shear plus x fluctuations (-1,1,-1,1) weighted by densities (1,3,1,3).
- **When:** Compare its turbulent RMS with a reference containing only the same laminar shear.
- **Expect:** Reference turbulence is zero and prediction RMS is sqrt(3/4).
- **Why:** A global mean would count mean shear as turbulence and an unweighted mean would give the wrong variance.

### FlowMetricTests.test_positivity_reports_zero_and_negative_states_without_clipping

This test aims to verify that positivity counts nonpositive density and pressure independently.

- **Test ID:** FLOW07
- **Given:** Nine cells with two nonpositive predicted densities and one zero predicted pressure.
- **When:** Evaluate positivity fractions against a strictly positive reference.
- **Expect:** Density fraction 2/9 and pressure fraction 1/9, with identical absolute discrepancies.
- **Why:** Invalid physical states should remain visible instead of being silently clipped before diagnostics.

### FlowMetricTests.test_temperature_proxy_is_mass_weighted_in_native_units

This test aims to verify that temperature reports the mass-weighted native pressure/density proxy.

- **Test ID:** FLOW08
- **Given:** Four equal-area cells with densities (1,2,3,4) and proxy temperatures (.5,1.5,2.5,5).
- **When:** Evaluate temperature without assuming Kelvin conversion.
- **Expect:** The mass-weighted proxy is 31/10 rather than the arithmetic pixel average.
- **Why:** Thermodynamic diagnostics must state their normalization and preserve source units.

### FlowMetricTests.test_cold_fraction_uses_an_explicit_strict_temperature_threshold

This test aims to verify that cold_mass_fraction counts density below the declared threshold.

- **Test ID:** FLOW09
- **Given:** Densities (1,2,3,4), proxy temperatures (.5,2,4,5) and threshold two.
- **When:** Evaluate the cold mass fraction.
- **Expect:** Only the first cell contributes, giving a fraction 1/10.
- **Why:** Threshold equality and density weighting must not be inferred from plotting conventions.

### FlowMetricTests.test_temperature_histogram_accounts_for_underflow_edges_and_overflow

This test aims to verify that temperature_histogram retains all mass including outside explicit bin edges.

- **Test ID:** FLOW10
- **Given:** Densities (1,2,3,4), temperatures (.5,2,4,5) and edges (1,2,4).
- **When:** Compute mass-weighted temperature bins.
- **Expect:** Underflow/interior/interior/overflow fractions are (.1,0,.5,.4) and sum to one.
- **Why:** Excluding out-of-range cells or misplacing edge-equal temperatures silently loses mass.

### FlowMetricTests.test_internal_energy_uses_explicit_gamma

This test aims to verify that internal_energy follows the declared ideal-gas gamma.

- **Test ID:** FLOW11
- **Given:** Nine unit cells with pressure six and gamma 5/3.
- **When:** Evaluate pressure/(gamma-1) integrated over the domain.
- **Expect:** Internal energy 81 at each forecast step.
- **Why:** Guessing gamma changes the physical energy scale even when pressure predictions are identical.

### FlowMetricTests.test_total_energy_adds_internal_and_kinetic_integrals

This test aims to verify that total_energy sums physically distinct internal and kinetic energies.

- **Test ID:** FLOW12
- **Given:** Density two, pressure six, velocity (3,4), area nine and gamma 5/3.
- **When:** Evaluate total energy.
- **Expect:** 81 internal plus 225 kinetic gives 306.
- **Why:** A mean square of all primitive channels is not a total-energy observable.

### FlowMetricTests.test_mass_balance_uses_observed_anchor_actual_times_and_oriented_boundary_flux

This test aims to verify that mass_balance integrates outward boundary flux from the observed history anchor.

- **Test ID:** FLOW13
- **Given:** Descending y, area 36, reference density two, predicted density three, v_y=y and target times two/four after anchor one.
- **When:** Evaluate the stored-frame trapezoid boundary-flux balance.
- **Expect:** Reference residuals (48,144), prediction residuals (96,240) and errors (48,96).
- **Why:** Replacing physical times, reversing boundary signs or anchoring to predicted mass would change the budget.

### FlowMetricTests.test_basic_kinetic_energy_does_not_clip_negative_density

This test aims to verify that basic kinetic-energy reporting preserves signed invalid density states.

- **Test ID:** FLOW14
- **Given:** A positive reference and a prediction with uniform density minus two and velocity (3,4).
- **When:** Request kinetic energy without requesting thermodynamic diagnostics.
- **Expect:** Predicted energy is minus 225 and the physical discrepancy is 450.
- **Why:** Clipping would hide invalid forecast states and alter the observable being measured.

### FlowMetricTests.test_thermodynamic_metrics_reject_nonpositive_density

This test aims to verify that thermodynamic metrics refuse undefined pressure/density proxies.

- **Test ID:** FLOW15
- **Given:** One predicted density equal to zero or below zero.
- **When:** Request a mass-weighted temperature proxy.
- **Expect:** A density ValueError explains that nonpositive states are not clipped.
- **Why:** Dividing by or silently repairing invalid density would make thermodynamic results misleading.

### FlowMetricTests.test_thermodynamic_metrics_reject_nonpositive_pressure

This test aims to verify that thermodynamic diagnostics reject nonpositive pressure explicitly.

- **Test ID:** FLOW16
- **Given:** A positive density and one predicted pressure equal to zero.
- **When:** Request internal energy with valid gamma.
- **Expect:** A pressure ValueError before an invalid physical thermodynamic result is reported.
- **Why:** Positive internal-energy assumptions must not silently be applied to an invalid forecast.

### FlowMetricTests.test_energy_rejects_missing_or_invalid_gamma

This test aims to verify that internal-energy conversion requires a finite explicit gamma above one.

- **Test ID:** FLOW17
- **Given:** Valid positive states and missing, boolean, nonfinite or nonphysical gamma declarations.
- **When:** Request internal energy.
- **Expect:** A gamma ValueError for each declaration.
- **Why:** Thermodynamic constants must remain explicit scientific inputs rather than guessed defaults.

### FlowMetricTests.test_cold_fraction_rejects_missing_or_nonpositive_threshold

This test aims to verify that cold_mass_fraction requires an explicit positive finite threshold.

- **Test ID:** FLOW18
- **Given:** Valid positive states and no threshold, zero, a negative number or NaN.
- **When:** Request cold mass fraction.
- **Expect:** A cold_temperature ValueError.
- **Why:** The definition of cold gas must not depend on an implicit dataset-specific guess.

### FlowMetricTests.test_histogram_rejects_nonincreasing_or_missing_edges

This test aims to verify that temperature_histogram uses only explicit positive increasing bin edges.

- **Test ID:** FLOW19
- **Given:** Missing, repeated, reversed, zero-valued or nonfinite edges.
- **When:** Request mass-weighted temperature histograms.
- **Expect:** A temperature_bins ValueError.
- **Why:** Ambiguous histogram bins would make cross-model distributions incomparable.

### FlowMetricTests.test_every_descriptor_has_finite_float64_step_curves_and_explicit_error_units

This test aims to verify that every flow diagnostic follows the common numerical report contract.

- **Test ID:** FLOW20
- **Given:** Valid positive states and explicit gamma, cold threshold and histogram bins.
- **When:** Evaluate every supported flow diagnostic together.
- **Expect:** Every observable and error is a finite float64 forecast-step vector with labels and units.
- **Why:** Reports must aggregate signed observables and nonnegative discrepancies without retaining spatial fields.

### FlowMetricTests.test_unrequested_channels_are_not_required

This test aims to verify that mass-only scoring requires only a named density channel.

- **Test ID:** FLOW21
- **Given:** A single-channel density trajectory with no pressure or velocity.
- **When:** Request only mass.
- **Expect:** Density is integrated successfully without requiring unrelated fields.
- **Why:** Generated problems and reduced field selections should retain reusable independent diagnostics.

### FlowMetricTests.test_flow_scoring_preserves_caller_arrays

This test aims to verify that flow diagnostics do not mutate source observations or predictions.

- **Test ID:** FLOW22
- **Given:** Read-only prediction and reference arrays with recorded bytes.
- **When:** Evaluate vorticity, kinetic energy and mass balance.
- **Expect:** Every input field remains byte-identical.
- **Why:** The same physical states are reused by independent metrics and model comparisons.

### FlowMetricTests.test_unknown_metric_selection_is_rejected

This test aims to verify that evaluate_flow refuses undeclared diagnostic names.

- **Test ID:** FLOW23
- **Given:** A valid trajectory and the misspelled metric kenetic_energy.
- **When:** Evaluate the selected diagnostics.
- **Expect:** An unknown-metric ValueError names the unsupported request.
- **Why:** A typo must not silently omit a scientific result from a comparison.

### FlowMetricTests.test_empty_selection_does_not_require_flow_metadata

This test aims to verify that an empty flow selection performs no unrelated data validation.

- **Test ID:** FLOW24
- **Given:** No requested flow diagnostics and an object without flow channels or coordinates.
- **When:** Evaluate the empty selection.
- **Expect:** An empty result without reading fields.
- **Why:** Optional physical evaluation must leave unrelated generated experiments usable.

### FlowMetricTests.test_prediction_shape_must_match_the_complete_target

This test aims to verify that flow scoring refuses a truncated forecast trajectory.

- **Test ID:** FLOW25
- **Given:** Two target frames and only the first predicted frame.
- **When:** Evaluate mass.
- **Expect:** A target-shape ValueError.
- **Why:** Comparing different horizons would silently omit part of the declared test forecast.

### FlowMetricTests.test_required_missing_velocity_component_is_not_inferred

This test aims to verify that momentum scoring requires explicit Cartesian velocity descriptors.

- **Test ID:** FLOW26
- **Given:** A density-only trajectory and a request for vector momentum.
- **When:** Evaluate physical diagnostics.
- **Expect:** A missing velocity-x channel ValueError.
- **Why:** Density, array shape and source aliases do not identify an unstored physical vector.

### FlowMetricTests.test_nonfinite_prediction_is_rejected_without_replacement

This test aims to verify that flow scoring refuses nonfinite forecast values.

- **Test ID:** FLOW27
- **Given:** One predicted density equal to NaN.
- **When:** Evaluate physical mass.
- **Expect:** A finite-prediction ValueError.
- **Why:** Evaluation cannot hide failed model predictions by replacing them with a valid physical state.

### FlowMetricTests.test_favre_turbulent_rms_rejects_nonpositive_density_weights

This test aims to verify that Favre turbulent RMS requires positive physical mass weights.

- **Test ID:** FLOW28
- **Given:** A predicted zero-density cell and otherwise finite velocity fields.
- **When:** Evaluate turbulent RMS.
- **Expect:** A Favre-density ValueError rather than clipping or signed variance weights.
- **Why:** A mass-weighted RMS requires valid physical weights even without a pressure diagnostic.

### FlowMetricTests.test_mass_balance_rejects_nonincreasing_observation_times

This test aims to verify that mass_balance requires an increasing physical integration coordinate.

- **Test ID:** FLOW29
- **Given:** Valid fields with a repeated target observation time.
- **When:** Evaluate the approximate stored-frame mass budget.
- **Expect:** An observation-time ValueError.
- **Why:** Flux accumulation cannot invent elapsed time from frame indices or repeated timestamps.

## test_acoustic_metrics.py

### AcousticMetricTests.test_amplitude_error_retains_spatial_discrepancies

This test aims to verify that amplitude error compares spatial amplitudes before averaging.

- **Test ID:** ACOU01
- **Given:** Three fluid amplitudes [1,2,3] and predictions [3,2,1] with equal spatial RMS.
- **When:** Evaluate amplitude measurements.
- **Expect:** Both RMS values are sqrt(14/3), while amplitude RMS error is sqrt(8/3) Pa.
- **Why:** Comparing only aggregate RMS amplitudes would hide incorrect spatial structure.

### AcousticMetricTests.test_phase_uses_reference_amplitude_weighted_wrapped_angles

This test aims to verify that phase errors wrap at pi and weight by reference amplitude squared.

- **Test ID:** ACOU02
- **Given:** Fluid amplitudes [1,2,3] and phase differences [0.2,0.3,-0.5], crossing the phase branch cut.
- **When:** Evaluate wrapped phase RMS error.
- **Expect:** sqrt((0.04+4*0.09+9*0.25)/14) radians and a zero reference diagnostic.
- **Why:** Unwrapped angles and unweighted phase averages give different scientific measurements.

### AcousticMetricTests.test_phase_floor_selects_reference_support_in_native_units

This test aims to verify that a fixed phase amplitude floor selects reference support.

- **Test ID:** ACOU03
- **Given:** Reference amplitudes [1,2,3], phase errors [0.2,0.3,-0.5], and a floor of 2.5 Pa.
- **When:** Evaluate the phase diagnostic.
- **Expect:** Only amplitude three contributes, yielding 0.5 radians.
- **Why:** Undefined or low-amplitude reference phases require an explicit fixed support threshold.

### AcousticMetricTests.test_harmonic_residual_anchors_to_observed_pressure_and_fixed_scale

This test aims to verify that harmonic residuals use the observed anchor and fixed reference RMS.

- **Test ID:** ACOU04
- **Given:** Analytic exp(-it) fields at irregular times and forecasts twice the reference amplitude.
- **When:** Evaluate harmonic residuals starting from the final observed frame.
- **Expect:** The first normalized residual and error are one; subsequent residuals vanish.
- **Why:** Rescaling by predicted amplitude or omitting the observed anchor would conceal the first-step violation.

### AcousticMetricTests.test_harmonic_reference_baseline_is_measured

This test aims to verify that harmonic diagnostics retain reference discretization residuals.

- **Test ID:** ACOU05
- **Given:** The last reference frame is scaled by 1.1 and predictions equal those supplied references.
- **When:** Evaluate normalized harmonic residuals.
- **Expect:** Prediction and reference residuals both reach 0.1, with zero residual error.
- **Why:** A nonzero numerical reference baseline must not be mislabeled as a model-only physical violation.

### AcousticMetricTests.test_pressure_power_integrates_only_fluid_cell_areas

This test aims to verify that pressure power uses the physical masked cell-center quadrature.

- **Test ID:** ACOU06
- **Given:** Three fluid amplitudes [1,2,3], cell area six square meters, and doubled forecasts.
- **When:** Integrate squared pressure amplitudes.
- **Expect:** Reference 84, prediction 336, and absolute error 252 Pa squared times square meters.
- **Why:** Including the solid sentinel or treating coordinates as endpoint nodes changes the integral.

### AcousticMetricTests.test_solid_nonfinite_values_do_not_enter_measurements

This test aims to verify that nonfinite solid values are excluded by the exact fluid mask.

- **Test ID:** ACOU07
- **Given:** NaN reference and infinite predicted pressure inside the solid cell only.
- **When:** Evaluate every supported acoustic diagnostic.
- **Expect:** Every fluid measurement is finite and all prediction errors vanish.
- **Why:** A viewport contains nonphysical solid samples that must not contaminate fluid diagnostics.

### AcousticMetricTests.test_pressure_channels_are_selected_by_exact_field_name

This test aims to verify that acoustic components follow field descriptors instead of channel order.

- **Test ID:** ACOU08
- **Given:** Pressure imaginary and real channels are swapped in values and matching descriptors.
- **When:** Evaluate amplitudes against a reordered exact forecast.
- **Expect:** The same sqrt(14/3) reference RMS and zero error.
- **Why:** An experiment's field ordering must not redefine the real and imaginary pressure components.

### AcousticMetricTests.test_fluid_mask_polarity_is_explicit

This test aims to verify that fluid_mask_value controls which exact binary value is fluid.

- **Test ID:** ACOU09
- **Given:** A zero-valued cell has pressure amplitude 1000 and all one-valued cells have smaller amplitudes.
- **When:** Request amplitude with fluid_mask_value zero.
- **Expect:** A reference RMS of 1000 and zero forecast error.
- **Why:** Mask polarity must be declared rather than inferred from pressure magnitudes.

### AcousticMetricTests.test_zero_fields_have_defined_amplitude_and_power_measurements

This test aims to verify that absolute amplitude and pressure-power errors remain defined at zero.

- **Test ID:** ACOU10
- **Given:** Zero reference pressure and forecasts of unit real pressure over three fluid cells.
- **When:** Evaluate amplitude and power measurements.
- **Expect:** Amplitude error one Pa and pressure-power error 18, without a reference division.
- **Why:** Relative normalizations must not fabricate finite ratios for zero physical references.

### AcousticMetricTests.test_phase_rejects_zero_predicted_pressure_on_reference_support

This test aims to verify that zero forecasts cannot obtain a phase score through missing support.

- **Test ID:** ACOU11
- **Given:** Nonzero reference amplitudes and a forecast zero at one valid fluid cell.
- **When:** Evaluate wrapped phase error.
- **Expect:** A useful ValueError identifying zero predicted pressure.
- **Why:** Dropping predicted zeros or interpreting angle zero as a phase would reward an undefined prediction.

### AcousticMetricTests.test_phase_rejects_empty_reference_support

This test aims to verify that phase diagnostics require a defined reference phase support.

- **Test ID:** ACOU12
- **Given:** The fixed amplitude floor exceeds every reference fluid amplitude.
- **When:** Evaluate phase error.
- **Expect:** A ValueError identifies the absence of reference amplitude above the floor.
- **Why:** An empty phase comparison cannot be reported as perfect prediction.

### AcousticMetricTests.test_harmonic_rejects_zero_observed_normalization

This test aims to verify that normalized harmonic residuals require nonzero observed pressure.

- **Test ID:** ACOU13
- **Given:** A zero observed anchor with nonzero later reference pressure.
- **When:** Evaluate harmonic diagnostics.
- **Expect:** A ValueError identifies the undefined observed RMS normalization.
- **Why:** Normalization must not use a model-dependent amplitude or an arbitrary hidden epsilon.

### AcousticMetricTests.test_harmonic_omega_override_is_explicit

This test aims to verify that an explicit frequency supports records without omega metadata.

- **Test ID:** ACOU14
- **Given:** Analytic unit-frequency pressure with an empty scalar provenance mapping.
- **When:** Evaluate harmonic residuals with omega one supplied explicitly.
- **Expect:** Exact forecasts have zero residual within floating-point precision.
- **Why:** Frequency must come from declared metadata or options rather than being fitted to predictions.

### AcousticMetricTests.test_harmonic_requires_declared_frequency

This test aims to verify that harmonic diagnostics do not infer missing emission frequency.

- **Test ID:** ACOU15
- **Given:** Pressure data with neither omega provenance nor an explicit frequency override.
- **When:** Request harmonic residuals.
- **Expect:** A ValueError names the missing omega declaration.
- **Why:** Inferring frequency from a model forecast would hide temporal prediction errors.

### AcousticMetricTests.test_harmonic_requires_finite_positive_frequency

This test aims to verify that emission frequency is finite and positive.

- **Test ID:** ACOU16
- **Given:** Zero, negative, infinite or NaN omega overrides.
- **When:** Request harmonic residuals.
- **Expect:** A ValueError rejects each frequency before producing a diagnostic.
- **Why:** The declared rotating complex-pressure convention requires a valid positive frequency.

### AcousticMetricTests.test_harmonic_requires_increasing_physical_times

This test aims to verify that harmonic rotation uses strictly increasing physical observations.

- **Test ID:** ACOU17
- **Given:** The final physical time precedes the previous observation.
- **When:** Evaluate a harmonic residual.
- **Expect:** A ValueError identifies nonincreasing time coordinates.
- **Why:** Forecast frame indices cannot replace invalid physical phase increments.

### AcousticMetricTests.test_rejects_nonfinite_fluid_pressure

This test aims to verify that finite-value validation applies to declared fluid pressure.

- **Test ID:** ACOU18
- **Given:** A NaN forecast component at a fluid location.
- **When:** Evaluate amplitude measurements.
- **Expect:** A ValueError identifies predicted pressure on fluid cells.
- **Why:** Masked physical diagnostics cannot accept invalid values within their own integration domain.

### AcousticMetricTests.test_rejects_missing_exact_mask_field

This test aims to verify that acoustic geometry is selected by its declared scalar mask name.

- **Test ID:** ACOU19
- **Given:** An otherwise valid static channel named geometry instead of mask.
- **When:** Request an acoustic metric.
- **Expect:** A ValueError requires exactly one scalar field named mask.
- **Why:** Silently guessing a static channel could integrate an entirely wrong domain.

### AcousticMetricTests.test_rejects_nonbinary_geometry

This test aims to verify that fluid masks use exact binary geometry values.

- **Test ID:** ACOU20
- **Given:** A mask value of 0.5 at one viewport location.
- **When:** Evaluate an acoustic measurement.
- **Expect:** A ValueError identifies the nonbinary mask.
- **Why:** A geometric mask must not be silently thresholded into different boundary membership.

### AcousticMetricTests.test_rejects_mismatched_pressure_units

This test aims to verify that complex pressure components share the same physical unit.

- **Test ID:** ACOU21
- **Given:** Real pressure in Pa and imaginary pressure in bar.
- **When:** Combine the components for an acoustic diagnostic.
- **Expect:** A ValueError requires matching units.
- **Why:** Adding unlike component units would produce a physically meaningless complex pressure.

### AcousticMetricTests.test_rejects_unsupported_acoustic_metric

This test aims to verify that unimplemented acoustic diagnostics are never silently skipped.

- **Test ID:** ACOU22
- **Given:** A requested acoustic_flux diagnostic without verified geometry and source handling.
- **When:** Evaluate the selected metrics.
- **Expect:** A ValueError lists supported acoustic selections.
- **Why:** A missing conservation diagnostic must not be mistaken for a completed physical evaluation.

### AcousticMetricTests.test_rejects_unimplemented_acoustic_options

This test aims to verify that unsupported geometry options do not imply a flux implementation.

- **Test ID:** ACOU23
- **Given:** A source_position option outside the supported basic acoustic option set.
- **When:** Evaluate pressure amplitude.
- **Expect:** A ValueError names the unsupported option.
- **Why:** Ignoring an option silently would misrepresent the scope of the computed physical diagnostics.

### AcousticMetricTests.test_empty_metric_selection_performs_no_physical_evaluation

This test aims to verify that an explicit empty metric selection returns no measurements.

- **Test ID:** ACOU24
- **Given:** No selected acoustic diagnostic and no trajectory to inspect.
- **When:** Evaluate the empty selection.
- **Expect:** An empty result without reading trajectory attributes.
- **Why:** Disabling optional physical metrics must not introduce new source requirements or computation.

## test_physical_reports.py

### PhysicalReductionTests.test_single_run_retains_signed_observables

This test aims to verify that physical summaries retain signed momentum values.

- **Test ID:** PHYR01
- **Given:** Two trajectories with negative and positive prediction/reference momentum.
- **When:** Summarize their two forecast steps.
- **Expect:** Prediction means [1,2], trajectory SD [2,5] and final error 2 ± 1.
- **Why:** Observable signs must survive reporting while errors remain nonnegative.

### PhysicalReductionTests.test_caller_data_is_copied

This test aims to verify that physical reports own copied selection and arrays.

- **Test ID:** PHYR02
- **Given:** Mutable selection and per-trajectory curve lists.
- **When:** Summarize, then change both original containers.
- **Expect:** The saved selection and numerical arrays retain their supplied values.
- **Why:** Later caller mutation must not change a report's scientific declaration.

### PhysicalReductionTests.test_disabled_selection_has_no_report

This test aims to verify that an empty physical selection creates no summary.

- **Test ID:** PHYR03
- **Given:** A normalized selection with no metrics and no records.
- **When:** Request a physical summary.
- **Expect:** None and an empty array mapping.
- **Why:** Existing field-only experiments should retain their report format.

### PhysicalReductionTests.test_seed_reductions_separate_scalar_and_trajectory_variation

This test aims to verify that physical seed summaries use two distinct populations.

- **Test ID:** PHYR04
- **Given:** Two seeds with trajectory errors [[1,1],[1,3]] and [[5,3],[7,9]].
- **When:** Aggregate their physical reports.
- **Expect:** Curve mean [3.5,4], trajectory SD [.5,2], seed SD [2.5,2].
- **Why:** Pooling seed/trajectory samples would misstate both uncertainty measures.

### PhysicalReductionTests.test_rejects_changed_selection

This test aims to verify that physical seed aggregation requires an exact selection.

- **Test ID:** PHYR05
- **Given:** Matching observations with different declared physical options.
- **When:** Aggregate those seed reports.
- **Expect:** A ValueError identifies physical metric selection differences.
- **Why:** Different physical conventions cannot become training repetitions.

### PhysicalReductionTests.test_rejects_changed_descriptors

This test aims to verify that units remain identical between physical seed reports.

- **Test ID:** PHYR06
- **Given:** A second seed labels momentum error in different units.
- **When:** Aggregate otherwise equal physical reports.
- **Expect:** A ValueError names the differing metric descriptors.
- **Why:** Equally shaped curves do not establish compatible physical units.

### PhysicalReductionTests.test_rejects_changed_references

This test aims to verify that repeated physical reports preserve each reference curve.

- **Test ID:** PHYR07
- **Given:** Two valid summaries whose first trajectory reference differs.
- **When:** Aggregate those physical reports.
- **Expect:** A ValueError names differing references.
- **Why:** Training seeds may change predictions but never official test fields.

### PhysicalReductionTests.test_rejects_invalid_error_values

This test aims to verify that physical errors must be finite and nonnegative.

- **Test ID:** PHYR08
- **Given:** One trajectory error contains a negative value, NaN or infinity.
- **When:** Summarize its physical metric.
- **Expect:** A ValueError before a summary is returned.
- **Why:** Invalid norm values must never enter aggregate scientific results.

### PhysicalReductionTests.test_rejects_summary_array_disagreement

This test aims to verify that physical summary curves agree with saved arrays.

- **Test ID:** PHYR09
- **Given:** A valid summary whose reported error mean is changed afterward.
- **When:** Validate the report against its original per-trajectory arrays.
- **Expect:** A ValueError names error_mean disagreement.
- **Why:** Stale scalar JSON cannot silently override numerical trajectory errors.

### PhysicalReductionTests.test_saved_npz_contains_only_numeric_arrays

This test aims to verify that physical array files load without pickle permission.

- **Test ID:** PHYR10
- **Given:** Signed observable and nonnegative error arrays.
- **When:** Save and reopen physical_metrics.npz with allow_pickle=False.
- **Expect:** Exactly the metric's float64 (3,2,2) array with unchanged bytes.
- **Why:** Portable numeric reports must not require object deserialization.

### PhysicalReductionTests.test_rejects_nonfinite_signed_observables

This test aims to verify that signed physical observables remain finite.

- **Test ID:** PHYR17
- **Given:** Prediction or reference momentum contains NaN or infinity.
- **When:** Summarize that trajectory's physical curves.
- **Expect:** A ValueError identifying nonfinite curves.
- **Why:** Allowing negative observables must not permit invalid numerical values.

### PhysicalReductionTests.test_rejects_non_float64_saved_arrays

This test aims to verify that persisted physical arrays retain float64 precision.

- **Test ID:** PHYR18
- **Given:** A valid summary paired with downcast float32 trajectory arrays.
- **When:** Validate the saved physical report.
- **Expect:** A ValueError requiring float64 arrays.
- **Why:** Report validation must enforce the declared numerical storage contract.

### PhysicalReductionTests.test_rejects_incomplete_record_metric_set

This test aims to verify that every trajectory supplies every selected observable.

- **Test ID:** PHYR19
- **Given:** The second trajectory omits the momentum metric from the first.
- **When:** Summarize physical trajectory records.
- **Expect:** A ValueError identifies trajectory one's differing metric names.
- **Why:** Missing physical diagnostics must not silently reduce the test population.

### PhysicalReductionTests.test_rejects_truncated_forecast_axis

This test aims to verify that physical arrays retain the full declared horizon.

- **Test ID:** PHYR20
- **Given:** A valid two-step physical report and a declared three-step forecast.
- **When:** Validate the saved report against that forecast length.
- **Expect:** A ValueError requiring three forecast steps.
- **Why:** Physical curves cannot silently exclude a difficult final rollout step.

### PhysicalReductionTests.test_observable_and_error_plots_have_separate_units

This test aims to verify that physical plots separate signed observables and errors.

- **Test ID:** PHYR11
- **Given:** Signed momentum predictions with physical-unit absolute errors.
- **When:** Render a comparison using a capturing figure saver.
- **Expect:** Reference and model curves share the first axis and errors use the second.
- **Why:** Observable disagreement and field prediction error need distinct readable axes.

### PhysicalReductionTests.test_long_physical_labels_fit_inside_figure

This test aims to verify that physical plot labels remain visible for long diagnostic names.

- **Test ID:** PHYR31
- **Given:** A stored-frame mass-balance diagnostic with long observable and error units.
- **When:** Lay out its physical comparison figure.
- **Expect:** Both vertical labels and subplot titles remain inside the rendered canvas.
- **Why:** Scientific labels and units must remain readable in exported comparisons.

### PhysicalReductionTests.test_aggregate_table_keeps_many_long_physical_rows_visible

This test aims to verify that aggregate physical tables preserve every row and title.

- **Test ID:** PHYR32
- **Given:** Three models with ordinary field errors and the default flow diagnostic rows.
- **When:** Lay out the table with long mass-balance labels and native physical units.
- **Expect:** Every cell and text lies inside the figure, with no table/title overlap.
- **Why:** Seed comparisons must retain readable metrics when physical diagnostics add many rows.

### PhysicalSeedPublicationTests.test_aggregate_includes_physical_seed_metrics_and_arrays

This test aims to verify that seed reports publish physical metrics with field errors.

- **Test ID:** PHYR12
- **Given:** Two seeds and three models with known amplitude errors and fixed references.
- **When:** Publish aggregate seed reports.
- **Expect:** Final-error mean eight, seed SD two, physical NPZ files and comparison PNG.
- **Why:** Physical diagnostics must receive the same repeated-run treatment as field norms.

### PhysicalSeedPublicationTests.test_rejects_missing_physical_report_for_one_model

This test aims to verify that model comparisons cannot mix selected and absent physics.

- **Test ID:** PHYR13
- **Given:** LSNO omits the physical summary retained by FNO and SNO.
- **When:** Aggregate the otherwise completed repeated experiments.
- **Expect:** A ValueError before creating aggregate output.
- **Why:** Physical comparisons must include the same observables for every model and seed.

### PhysicalSeedPublicationTests.test_rejects_wrong_physical_trajectory_count

This test aims to verify that physical arrays cover the exact saved test population.

- **Test ID:** PHYR14
- **Given:** A model's physical NPZ omits one of its two test trajectories.
- **When:** Aggregate seed reports.
- **Expect:** A ValueError requiring two ordered test trajectories.
- **Why:** Valid curve dimensions alone cannot permit dropping an official test member.

### PhysicalSeedPublicationTests.test_rejects_physical_output_symlink_into_input_report

This test aims to verify that physical array output paths protect source reports.

- **Test ID:** PHYR15
- **Given:** The aggregate FNO NPZ path aliases an input model's physical array file.
- **When:** Aggregate all seed reports.
- **Expect:** A ValueError before replacing the aliased input bytes.
- **Why:** Newly added physical artifacts need the same input protection as scalar JSON.

### PhysicalSeedPublicationTests.test_rejects_physical_plot_symlink_into_raw_data

This test aims to verify that physical PNG output paths protect native collections.

- **Test ID:** PHYR16
- **Given:** The aggregate physics folder aliases the native raw collection.
- **When:** Aggregate all seed reports.
- **Expect:** A ValueError before writing any physical PNG into that collection.
- **Why:** Report path safety must also cover newly introduced observable plots.

### PhysicalSeedPublicationTests.test_rejects_profile_for_different_source_dataset

This test aims to verify that physical profiles describe the saved Well dataset.

- **Test ID:** PHYR21
- **Given:** A Helmholtz model and matching campaign/model summaries declaring a flow profile.
- **When:** Aggregate its completed seed reports.
- **Expect:** A ValueError identifies the profile/source dataset mismatch before publication.
- **Why:** Consistent numerical arrays cannot establish the correct scientific problem alone.

### PhysicalSeedPublicationTests.test_rejects_manifest_output_aliasing_input_report

This test aims to verify that seed aggregation guards the physical ownership manifest path.

- **Test ID:** PHYR27
- **Given:** The aggregate physics manifest path aliases an input model's metrics JSON.
- **When:** Aggregate physical seed reports.
- **Expect:** A ValueError before either source bytes or aggregate metrics are written.
- **Why:** New manifest publication must protect authoritative reports just like NPZ outputs.

### PhysicalSeedPublicationTests.test_disabled_aggregate_clears_owned_physical_artifacts

This test aims to verify that disabling aggregated physics clears its owned arrays and figures.

- **Test ID:** PHYR29
- **Given:** A completed physical aggregate followed by field-only source summaries.
- **When:** Regenerate the aggregate from the same explicit seed reports.
- **Expect:** All three aggregate physical NPZs and owned amplitude PNG are removed.
- **Why:** A disabled scientific selection must not leave artifacts suggesting it was evaluated.

### PhysicalSeedPublicationTests.test_disabled_npz_cleanup_still_guards_input_aliases

This test aims to verify that disabled aggregate NPZ cleanup retains path protection.

- **Test ID:** PHYR30
- **Given:** Field-only summaries and an aggregate NPZ path aliasing an old input physical file.
- **When:** Aggregate without physical diagnostics.
- **Expect:** A ValueError before deleting the symlink or changing linked source bytes.
- **Why:** Disabled-output cleanup must not bypass authoritative input protection.

### PhysicalPlotOwnershipTests.test_reselection_removes_only_obsolete_owned_pngs

This test aims to verify that physical plot reruns retire obsolete owned observables.

- **Test ID:** PHYR22
- **Given:** A momentum plot owned by the renderer and an unrelated user PNG.
- **When:** Render a replacement metric selection.
- **Expect:** The momentum PNG disappears, the replacement exists, and the user PNG remains.
- **Why:** Changing a scientific profile must not leave misleading plots or erase unrelated work.

### PhysicalPlotOwnershipTests.test_disabled_physics_removes_owned_plots

This test aims to verify that disabling physical diagnostics clears their owned figures.

- **Test ID:** PHYR23
- **Given:** A previous physical report containing one owned momentum PNG.
- **When:** Render an empty model selection.
- **Expect:** That PNG is removed and the manifest records no owned plots.
- **Why:** Disabled diagnostics must not retain visible outputs from an older selection.

### PhysicalPlotOwnershipTests.test_rejects_manifest_names_outside_owned_png_contract

This test aims to verify that physical plot manifests cannot name arbitrary deletion paths.

- **Test ID:** PHYR24
- **Given:** A manifest naming traversal paths, nested paths or nonconforming extensions.
- **When:** Disable physical figures and request owned-file cleanup.
- **Expect:** Every malformed name raises before the outside sentinel changes.
- **Why:** Cleanup ownership must be confined to simple renderer-generated PNG filenames.

### PhysicalPlotOwnershipTests.test_obsolete_owned_symlink_is_unlinked_without_changing_target

This test aims to verify that obsolete owned PNG symlinks are removed without following them.

- **Test ID:** PHYR25
- **Given:** An owned momentum PNG path symlinks to an unrelated target file.
- **When:** Disable physical diagnostics.
- **Expect:** The symlink disappears and its target bytes remain unchanged.
- **Why:** Cleaning generated artifact paths must never delete the linked external content.

### PhysicalPlotOwnershipTests.test_rejects_symlinked_ownership_manifest

This test aims to verify that physical cleanup refuses a symlinked ownership manifest.

- **Test ID:** PHYR26
- **Given:** physics/manifest.json aliases another report's JSON file.
- **When:** Request disabled-plot cleanup.
- **Expect:** A ValueError before the linked manifest changes.
- **Why:** Ownership instructions and publication must remain inside the intended report.

### PhysicalPlotOwnershipTests.test_rejects_malformed_ownership_manifest_schema

This test aims to verify that physical plot ownership has one explicit JSON schema.

- **Test ID:** PHYR28
- **Given:** Missing fields, a boolean schema version or a string instead of plot names.
- **When:** Request disabled-plot cleanup.
- **Expect:** A ValueError before modifying the malformed manifest.
- **Why:** Ambiguous ownership declarations must not authorize artifact deletion.

## test_well_physics_driver.py

### WellPhysicalReportingTests.test_only_selected_physical_diagnostics_are_saved

This test aims to verify that the native report path computes only its selected diagnostics.

- **Test ID:** WPHY01
- **Given:** Real Helmholtz HDF5 roles and an amplitude/pressure-power selection without omega metadata.
- **When:** Inspect every mocked-model report after genuine physical scoring.
- **Expect:** Exactly those two observables cover both official test records and all three forecast steps.
- **Why:** Optional diagnostics must not silently invoke unselected metadata-dependent computations.

### WellPhysicalReportingTests.test_saved_physical_arrays_match_independent_native_unit_calculations

This test aims to verify that native pressure measurements are saved in physical units.

- **Test ID:** WPHY02
- **Given:** Real native pressure, its exact binary mask, and an FNO predictor multiplying targets by 1.25.
- **When:** Compare saved prediction/reference/error arrays with direct NumPy area-weighted calculations.
- **Expect:** Amplitude and pressure-power curves match native units despite a deliberately unrelated restored scale.
- **Why:** Reporting must not normalize fields again or include sanitized solid cells in fluid integrals.

### WellPhysicalReportingTests.test_selected_physics_have_dedicated_plots_and_main_csv_rows

This test aims to verify that selected physical diagnostics appear in ordinary report artifacts.

- **Test ID:** WPHY03
- **Given:** Completed native amplitude and pressure-power reports.
- **When:** Inspect dedicated PNGs and the main per-model metric CSV.
- **Expect:** Both selected plots and final/rollout error rows exist without unselected physics rows.
- **Why:** Physical computations must be visible in the same reviewable outputs as forecast errors.

### WellPhysicalReportingTests.test_main_metric_figure_contains_the_selected_physical_table_rows

This test aims to verify that the actual main metric renderer includes physical measurements.

- **Test ID:** WPHY04
- **Given:** An FNO report whose metric figure is captured immediately before genuine PNG publication.
- **When:** Inspect the plotted table text.
- **Expect:** Amplitude and pressure-power final-error labels appear in the ordinary metric figure.
- **Why:** CSV integration alone does not establish that the requested comparison tables show physical errors.

### WellPhysicalReportingTests.test_native_files_remain_unchanged_after_physical_reports_and_comparisons

This test aims to verify that native HDF5 data remain unchanged during physical evaluation.

- **Test ID:** WPHY05
- **Given:** Original bytes recorded before evaluating all three model labels and their comparison.
- **When:** Read the same native collection after report publication.
- **Expect:** Every original native filename and byte is identical.
- **Why:** Sanitization, masking and diagnostic integration are runtime operations, never source edits.

### WellPhysicalReportingTests.test_comparison_reports_include_every_models_selected_physics

This test aims to verify that model comparisons retain matching physical metrics for all models.

- **Test ID:** WPHY06
- **Given:** Real native reports for FNO, SNO and LSNO with three distinct deterministic forecast factors.
- **When:** Inspect combined summaries, metric CSVs and physical comparison plots.
- **Expect:** All three models retain both observables and corresponding final/rollout errors.
- **Why:** Physical diagnostics must support complete model comparisons on the same official population.

### WellPhysicalReportingTests.test_mismatched_physics_selection_fails_before_comparison_publication

This test aims to verify that model comparisons reject mismatched physical selections before writes.

- **Test ID:** WPHY07
- **Given:** FNO/LSNO reports select amplitude and power while a separate SNO report selects amplitude alone.
- **When:** Request their combined comparison.
- **Expect:** A selection error before the output directory or partial CSV/JSON files are created.
- **Why:** Publishing partial comparisons would make incompatible scientific evaluations appear complete.

### WellPhysicalReportingTests.test_selected_harmonic_metric_requires_frequency_from_the_native_record

This test aims to verify that metadata-dependent physics failures remain explicit in the driver.

- **Test ID:** WPHY08
- **Given:** Legacy Helmholtz HDF5 fixtures without omega and an explicitly selected harmonic diagnostic.
- **When:** Run the physical evaluation path using the deterministic forecast.
- **Expect:** A useful error requires provenance omega or an explicit override.
- **Why:** The driver must not silently skip an unavailable physical diagnostic or infer its frequency.

### WellPhysicalReportingTests.test_disabling_physics_removes_owned_artifacts_and_preserves_unrelated_plots

This test aims to verify that disabling physics removes its stale owned report artifacts.

- **Test ID:** WPHY14
- **Given:** An enabled amplitude/power report and an unrelated genuine PNG copied into its physics directory.
- **When:** Evaluate the same model artifact path again with physical diagnostics disabled.
- **Expect:** Owned physical PNGs and NPZ disappear, the unrelated PNG survives, and ordinary metrics remain.
- **Why:** Stale physical outputs must not misrepresent a disabled evaluation or erase user-owned files.

### WellPhysicsConfigurationTests.test_cli_persists_explicit_per_dataset_physics_profile

This test aims to verify that configuration-only mode saves the declared physical profile.

- **Test ID:** WPHY09
- **Given:** A profile selecting only Helmholtz amplitude and omitting the radiative problem.
- **When:** Generate server configurations without training.
- **Expect:** The saved sidecar retains amplitude and explicitly disables the omitted dataset.
- **Why:** Selected physical quantities and options must be reproducible independently of model configurations.

### WellPhysicsConfigurationTests.test_cli_can_disable_all_physical_diagnostics

This test aims to verify that --no-physics explicitly disables both problem profiles.

- **Test ID:** WPHY10
- **Given:** Both native collections and the physical-diagnostic disabling flag.
- **When:** Generate server configurations.
- **Expect:** The saved profile contains no selected metric for either dataset.
- **Why:** Ordinary forecast experiments must remain runnable without additional physical computations.

### WellPhysicsConfigurationTests.test_cli_rejects_invalid_physics_before_creating_output

This test aims to verify that invalid physical selections fail before configuration publication.

- **Test ID:** WPHY11
- **Given:** A profile requests the unavailable Helmholtz acoustic_flux metric.
- **When:** Generate configuration files.
- **Expect:** A supported-selection error without creating the chosen output root.
- **Why:** Rejected diagnostics must not leave a partially configured experiment behind.

### WellPhysicsConfigurationTests.test_cli_reuses_saved_profile_when_no_new_selection_is_given

This test aims to verify that restarting configuration mode preserves the saved physical selection.

- **Test ID:** WPHY12
- **Given:** Existing model configurations and a saved amplitude-only physical profile.
- **When:** Invoke the same configuration command without new physics flags.
- **Expect:** The original sidecar bytes and amplitude-only selection remain unchanged.
- **Why:** Replays must not silently replace the original scientific metrics with newly chosen defaults.

### RadiativePhysicalReportingTests.test_native_radiative_mass_and_kinetic_energy_reach_physical_reports

This test aims to verify that scalar/vector radiative fields reach physical-unit diagnostics.

- **Test ID:** WPHY13
- **Given:** Real native HDF5 density/pressure/velocity on descending uniform y coordinates and a 1.25 forecast factor.
- **When:** Evaluate mass and kinetic energy through the same driver used for Helmholtz.
- **Expect:** Saved arrays equal direct area-weighted NumPy integrals of each complete test trajectory.
- **Why:** Acoustic integration alone cannot establish that the independent fluid problem selects its physical fields correctly.

## test_seed_reports.py

### SeedReportTests.test_scalar_metrics_average_seed_means

This test aims to verify that scalar metrics report mean and SD of seed means.

- **Test ID:** SMET01
- **Given:** Seed trajectory means two and six with equally sized official test roles.
- **When:** Aggregate both explicit seed reports.
- **Expect:** Full-rollout relative L2 has mean four and seed SD two for every model.
- **Why:** Trajectory variation must not be mistaken for variation between training repetitions.

### SeedReportTests.test_rollout_uncertainty_uses_seed_averaged_trajectory_errors

This test aims to verify that rollout SD describes test trajectories after seed averaging.

- **Test ID:** SMET02
- **Given:** Two-seed errors whose trajectory SD differs from seed SD and pooled SD.
- **When:** Aggregate rollout error matrices.
- **Expect:** Means are [4,5,7.5], trajectory SD [1,2,3] and seed SD [2,1,1.5].
- **Why:** Pooling repetitions and trajectories would describe a different uncertainty population.

### SeedReportTests.test_single_seed_has_zero_seed_sd_and_retains_trajectory_sd

This test aims to verify that a configured single seed remains a defined population.

- **Test ID:** SMET03
- **Given:** Only seed 17 is explicitly selected while a second report exists nearby.
- **When:** Aggregate that one report.
- **Expect:** Seed SD is zero and trajectory SD is [1,2,3].
- **Why:** Explicit selection must not discover other runs or replace trajectory variability.

### SeedReportTests.test_loss_curves_average_matching_epochs_over_seeds

This test aims to verify that loss CSVs and comparison figures include seed uncertainty.

- **Test ID:** SMET04
- **Given:** Two matching epoch axes with training losses [1,2] and [5,6].
- **When:** Aggregate saved losses and render report artifacts.
- **Expect:** Training means [3,4], SD [2,2] and individual plus combined PNGs.
- **Why:** Model comparisons need the same repeated-run reduction as scalar summaries.

### SeedReportTests.test_rejects_noninteger_seed_keys

This test aims to verify that report seeds require Python integer identities.

- **Test ID:** SMET05
- **Given:** Boolean, string or floating-point seed keys.
- **When:** Request aggregation.
- **Expect:** A ValueError before any aggregate files are created.
- **Why:** Coercible values must not silently alias explicitly configured integer repetitions.

### SeedReportTests.test_rejects_missing_model

This test aims to verify that every selected seed contains all three compared models.

- **Test ID:** SMET06
- **Given:** Seed 29 has no LSNO report.
- **When:** Aggregate both repetitions.
- **Expect:** A ValueError identifying incomplete model coverage before publication.
- **Why:** Different seed populations across models make their averages incomparable.

### SeedReportTests.test_rejects_different_experiment_settings

This test aims to verify that aggregation refuses changed training settings across seeds.

- **Test ID:** SMET07
- **Given:** Seed 29 changes the FNO learning rate while retaining the same official data.
- **When:** Aggregate repetitions.
- **Expect:** A ValueError identifies differing experiment settings.
- **Why:** Architectural or optimization changes are separate experiments, not seed repetitions.

### SeedReportTests.test_rejects_different_saved_membership

This test aims to verify that seed comparisons use identical saved official identities.

- **Test ID:** SMET08
- **Given:** Seed 29 swaps the order of its two saved FNO test records.
- **When:** Aggregate repetitions.
- **Expect:** A ValueError identifies a saved membership mismatch.
- **Why:** Elementwise averaging must align scientific trajectories exactly.

### SeedReportTests.test_rejects_misordered_metric_identities

This test aims to verify that metric rows retain the saved trajectory order.

- **Test ID:** SMET09
- **Given:** The CSV rows are reversed while the saved source membership stays unchanged.
- **When:** Aggregate FNO reports.
- **Expect:** A ValueError identifies differing ordered test identities.
- **Why:** A correctly shaped error matrix cannot establish record alignment by itself.

### SeedReportTests.test_rejects_wrong_error_matrix_shape

This test aims to verify that all rollout matrices cover every declared forecast step.

- **Test ID:** SMET10
- **Given:** A float64 error matrix omits the final forecast step.
- **When:** Aggregate saved reports.
- **Expect:** A ValueError gives the required (two trajectories, three steps) shape.
- **Why:** Truncated rollout errors must not be averaged into a full-horizon result.

### SeedReportTests.test_rejects_nonfinite_or_negative_errors

This test aims to verify that rollout error arrays contain finite nonnegative norms.

- **Test ID:** SMET11
- **Given:** A correctly shaped matrix containing NaN, infinity or a negative norm.
- **When:** Aggregate saved reports.
- **Expect:** Each invalid matrix raises before report publication.
- **Why:** Invalid norms must not silently corrupt seed and trajectory summaries.

### SeedReportTests.test_rejects_different_epoch_axes

This test aims to verify that seed loss curves share exact recorded epoch axes.

- **Test ID:** SMET12
- **Given:** Seed 29 records only epoch zero while the other run records zero and one.
- **When:** Aggregate repeated training curves.
- **Expect:** A ValueError identifies differing loss epoch axes.
- **Why:** Missing epochs must not be interpolated or excluded to fabricate comparable curves.

### SeedReportTests.test_rejects_output_overlapping_raw_data

This test aims to verify that aggregate publication cannot write into native data.

- **Test ID:** SMET13
- **Given:** A valid repeated experiment and a destination inside its raw collection.
- **When:** Publish aggregated metrics and figures.
- **Expect:** A ValueError before creating the requested destination.
- **Why:** Analysis artifacts must not contaminate an external authoritative source.

### SeedReportTests.test_rejects_incomplete_saved_run

This test aims to verify that stale reports cannot make a failed run count as completed.

- **Test ID:** SMET14
- **Given:** A failed FNO run still has scalar and rollout reports from an earlier attempt.
- **When:** Aggregate repetitions.
- **Expect:** A ValueError requires a completed model run.
- **Why:** Every requested model and seed must finish before publishing its comparison.

### SeedReportTests.test_rejects_different_reference_statistics

This test aims to verify that fixed official test fields retain identical reference metrics.

- **Test ID:** SMET15
- **Given:** Seed 29 claims a different reference mean square in matching campaign and model reports.
- **When:** Aggregate repetitions with otherwise identical source declarations.
- **Expect:** A ValueError identifies the differing reference statistic.
- **Why:** Repetitions change trained predictions, not the physical test reference values.

### SeedReportTests.test_rejects_output_inside_input_seed_report

This test aims to verify that aggregate files cannot be nested in an input seed report.

- **Test ID:** SMET16
- **Given:** The aggregate destination is inside seed 17's authoritative report directory.
- **When:** Request report publication.
- **Expect:** A ValueError before the nested destination is created.
- **Why:** Aggregated products must not be mistaken for an individual repetition's outputs.

### SeedReportTests.test_rollout_renderer_draws_trajectory_standard_deviation

This test aims to verify that rollout error bars draw trajectory SD rather than seed SD.

- **Test ID:** SMET17
- **Given:** Mean errors [4,5], trajectory SD [1,2] and deliberately different seed SD [20,30].
- **When:** Render the aggregate FNO rollout curve in percentage coordinates.
- **Expect:** Centers [400,500], lower bounds [300,300] and upper bounds [500,700].
- **Why:** Correct stored statistics are insufficient if comparison figures draw the wrong uncertainty.

### SeedReportTests.test_rejects_output_at_input_model_report

This test aims to verify that aggregate publication cannot replace a model report.

- **Test ID:** SMET18
- **Given:** The output directory is seed 17's existing FNO evaluation directory.
- **When:** Request repeated-run aggregation.
- **Expect:** A ValueError before writing, with every input report byte unchanged.
- **Why:** Protecting only campaign reports would allow overwriting their referenced model inputs.

### SeedReportTests.test_rejects_output_file_symlink_into_input_model_report

This test aims to verify that each aggregate filename resolves outside input reports.

- **Test ID:** SMET19
- **Given:** A separate output directory has metrics.json linked to seed 29's LSNO metric input.
- **When:** Request aggregation with otherwise valid independent output paths.
- **Expect:** A ValueError before writing, with every input report byte unchanged.
- **Why:** Validating only the output directory misses individual symlinks that overwrite source reports.

### SeedReportTests.test_rejects_empty_seed_selection

This test aims to verify that aggregation requires at least one explicitly selected seed.

- **Test ID:** SMET20
- **Given:** An empty seed-to-report mapping despite nearby saved repetitions.
- **When:** Request aggregation.
- **Expect:** A ValueError before any aggregate files are created.
- **Why:** Missing selection must not trigger implicit discovery or publish an empty comparison.

### SeedReportTests.test_rejects_seed_keys_outside_supported_range

This test aims to verify that seed identities fit the configured unsigned 32-bit range.

- **Test ID:** SMET21
- **Given:** Integer seed keys below zero or above 4294967295.
- **When:** Request aggregation.
- **Expect:** A ValueError before any aggregate files are created.
- **Why:** An aggregate seed must be a valid reproducible training seed in the experiment pipeline.

### SeedReportTests.test_rollout_error_bars_clip_only_the_lower_bound_at_zero

This test aims to verify that rollout SD error bars stop at zero for nonnegative norms.

- **Test ID:** SMET22
- **Given:** Mean errors [0.1,0.2], trajectory SD [0.3,0.05] and smaller seed SD.
- **When:** Render the aggregate comparison in percentage coordinates.
- **Expect:** Error-bar bounds are [0,40] at step one and [15,25] at step two.
- **Why:** A negative lower statistical bound should not distort the nonnegative relative-error axis.

## test_well_seeds.py

### WellSeedConfigurationTests.test_explicit_seeds_create_independent_configurations_for_both_datasets

This test aims to verify that requested Well seeds own separate campaign configurations.

- **Test ID:** WSEED01
- **Given:** Complete five-frame headers for both problems and explicit seeds 5 and 11.
- **When:** Generate configurations while training and aggregation deliberately fail if called.
- **Expect:** Four configurations record the selected seed and a distinct dataset/seed artifact root.
- **Why:** Repeated training must not overwrite another seed's weights, statistics or saved membership.

### WellSeedConfigurationTests.test_default_seeds_prepare_three_repeated_runs

This test aims to verify that the default Well command declares three independent seeds.

- **Test ID:** WSEED02
- **Given:** Native Helmholtz headers and no explicit seed argument.
- **When:** Generate that dataset's configurations without running models.
- **Expect:** Seeds 17, 29 and 43 are present in their own configuration files.
- **Why:** The documented default must perform repeated trials rather than a single unlabelled fit.

### WellSeedConfigurationTests.test_duplicate_seeds_fail_before_output_is_created

This test aims to verify that repeated seed identities are rejected before configuration writes.

- **Test ID:** WSEED03
- **Given:** Valid Helmholtz headers, a new output root and requested seeds 17, 17.
- **When:** Request configuration-only preparation.
- **Expect:** Duplicate-seed validation fails and the output root remains absent.
- **Why:** Counting the same fitted model twice would distort seed averages and their variability.

### WellSeedConfigurationTests.test_seed_range_failures_precede_all_configuration_writes

This test aims to verify that out-of-range Well seeds cannot leave partial configurations.

- **Test ID:** WSEED04
- **Given:** Valid headers, a valid first seed and a second seed below zero or above uint32 range.
- **When:** Prepare configurations for the requested seed sequence.
- **Expect:** The invalid seed raises before any output directory is created.
- **Why:** Multi-seed preflight must reject a bad later trial before persisting earlier trials.

### WellSeedConfigurationTests.test_partial_seed_resume_aggregates_only_after_all_requested_runs

This test aims to verify that interrupted repeated trials resume before their aggregate is published.

- **Test ID:** WSEED05
- **Given:** Helmholtz headers, an existing seed-17 campaign and an untouched seed-29 destination.
- **When:** Resume seeds 17 and 29 with execution and aggregation replaced by ordered observers.
- **Expect:** Seed 17 resumes, seed 29 starts, then aggregation receives exactly their two reports.
- **Why:** A partially completed command must finish its requested trials before reporting seed averages.

### WellSeedConfigurationTests.test_unselected_seed_cannot_satisfy_resume_requirement

This test aims to verify that an unrelated existing seed is not silently included in a resume.

- **Test ID:** WSEED06
- **Given:** An existing seed-17 directory but a command selecting only seed 29.
- **When:** Request resume while training deliberately fails if invoked.
- **Expect:** Missing selected campaigns raise without changing the existing directory tree.
- **Why:** Seed discovery must follow the explicit request instead of sweeping unrelated saved trials into results.

### WellSeedWorkflowTests.test_repeated_trials_train_six_independently_owned_checkpoints

This test aims to verify that both seeds independently train all three native masked models.

- **Test ID:** WSEED07
- **Given:** Two actual one-epoch CPU campaigns on the same official two-record Helmholtz test population.
- **When:** Inspect each model's saved seed, checkpoint ownership and learned lifting weights.
- **Expect:** Six distinct checkpoints exist and each architecture has different lifting weights across seeds.
- **Why:** A seed comparison requires independent fits while preserving one shared scientific data task.

### WellSeedWorkflowTests.test_aggregate_scalar_metrics_equal_actual_seed_mean_and_variability

This test aims to verify that actual three-model reports average the complete-test metric over seeds.

- **Test ID:** WSEED08
- **Given:** Completed seed-17 and seed-29 model reports with two complete three-step test trajectories each.
- **When:** Compare aggregate scalar metrics with NumPy reductions of the individual seed reports.
- **Expect:** Every architecture's full relative L2, L1 and L2 have the exact seed mean and population std.
- **Why:** The public comparison must summarize independent trials rather than report only the last trial.

### WellSeedWorkflowTests.test_repeated_training_and_aggregation_preserve_all_native_bytes

This test aims to verify that repeated Well training and aggregate reports leave native data immutable.

- **Test ID:** WSEED09
- **Given:** A byte snapshot taken before either seeded three-model campaign.
- **When:** Compare native filenames and contents after both fits and their aggregate evaluation.
- **Expect:** Every raw filename and byte is unchanged.
- **Why:** Repeated runs must store their derived artifacts independently from authoritative external data.

### WellSeedWorkflowTests.test_rollout_comparison_retains_trajectory_and_seed_variation_separately

This test aims to verify that full rollout curves average seeds before measuring test-trajectory spread.

- **Test ID:** WSEED10
- **Given:** Each fitted seed retains an independent two-trajectory by three-step relative-error matrix.
- **When:** Compare saved curves with direct NumPy reductions of all six model/seed matrices.
- **Expect:** The mean averages both axes, trajectory std uses seed-averaged records, and seed std uses record-averaged trials.
- **Why:** Variation across scientific test trajectories and variation across training seeds describe different outcomes.

### WellSeedWorkflowTests.test_aggregate_publishes_all_model_and_combined_curve_artifacts

This test aims to verify that repeated Well campaigns publish individual and combined comparison plots.

- **Test ID:** WSEED11
- **Given:** Completed two-seed FNO, SNO and LSNO reports with saved training and test curves.
- **When:** Inspect the aggregate directory's curve figures and machine-readable tables.
- **Expect:** Every model has a rollout PNG alongside combined metrics/loss PNGs and seed-aware metric/curve CSVs.
- **Why:** Averaged scientific comparisons must remain available both visually and as reusable numerical results.

### WellSeedWorkflowTests.test_campaign_rejects_a_model_saved_under_another_seed

This test aims to verify that campaign discovery checks the seed recorded in every model run.

- **Test ID:** WSEED12
- **Given:** A seed-17 campaign whose saved FNO configuration is temporarily relabelled seed 29.
- **When:** Resolve that campaign's explicit model run list.
- **Expect:** Seed selection mismatch raises instead of accepting the relabelled weights.
- **Why:** Directory names alone cannot establish which independent trial produced a checkpoint.

## test_train_well_script.py

### WellDriverConfigurationTests.test_dataset_inputs_preserve_native_channel_meaning

This test aims to verify that each Well configuration has its native fields.

- **Test ID:** WRUN01
- **Given:** Five-frame native headers for each supported physical problem and history two.
- **When:** Build the two independent three-model campaigns with one-step training.
- **Expect:** TRL selects density/pressure/velocity and Helmholtz selects pressure plus its static mask.
- **Why:** Every compared model must forecast the same declared native physical fields.

### WellDriverConfigurationTests.test_cli_persists_requested_transport_pretraining_epochs

This test aims to verify that the Well CLI enables the requested LSNO transport stage.

- **Test ID:** WRUN28
- **Given:** Native headers for both problems and a request for three pretraining epochs.
- **When:** Write both campaign configurations without starting models.
- **Expect:** Both resolved campaigns enable three transport epochs and no training is launched.
- **Why:** The server script must expose pretraining without manual configuration edits.

### WellDriverConfigurationTests.test_cli_rejects_nonpositive_pretraining_epochs_before_writing

This test aims to verify that invalid requested pretraining durations leave no artifacts.

- **Test ID:** WRUN29
- **Given:** Native Helmholtz headers and zero or negative requested transport epochs.
- **When:** Request configuration-only generation at a new output path.
- **Expect:** Epoch validation raises before the output directory is created.
- **Why:** A rejected transport stage must not reserve an unusable campaign configuration.

### WellDriverConfigurationTests.test_later_test_shard_cannot_silently_shorten_the_forecast

This test aims to verify that configuration checks every native test shard length.

- **Test ID:** WRUN02
- **Given:** Five-frame role headers and an additional six-frame shard in the test role.
- **When:** Build the Helmholtz configuration for complete native trajectories.
- **Expect:** A ValueError identifies incompatible native frame lengths.
- **Why:** Choosing the first shard's length would silently truncate part of the evaluation population.

### WellDriverConfigurationTests.test_cli_rejects_raw_output_overlap_before_creating_artifacts

This test aims to verify that CLI path validation precedes every artifact write.

- **Test ID:** WRUN11
- **Given:** Complete native headers and an output root nested inside the selected raw collection.
- **When:** Request configuration generation without training.
- **Expect:** Path overlap raises and every native filename and byte remains unchanged.
- **Why:** Invalid artifact destinations must not contaminate authoritative external data before failing.

### WellDriverConfigurationTests.test_cli_rejects_invalid_settings_before_persisting_configuration

This test aims to verify that invalid CLI settings do not persist unusable configs.

- **Test ID:** WRUN12
- **Given:** Complete native headers, a new output destination and an impossible zero-epoch request.
- **When:** Request configuration generation without training.
- **Expect:** Epoch validation raises before creating the output destination.
- **Why:** A rejected configuration must not prevent a corrected command from reusing its chosen path.

### WellDriverConfigurationTests.test_cli_writes_two_independent_configs_without_starting_training

This test aims to verify that configuration-only CLI mode prepares both problems.

- **Test ID:** WRUN13
- **Given:** Five-frame native headers for both supported datasets and a new output root.
- **When:** Invoke the default both-dataset CLI with configuration-only mode.
- **Expect:** Two valid three-model single-case campaigns are saved without starting training.
- **Why:** A server command must be reviewable before either problem consumes compute.

### WellDriverConfigurationTests.test_cli_rejects_config_directory_symlink_into_raw_before_writing

This test aims to verify that CLI raw-data separation resolves config symlinks.

- **Test ID:** WRUN14
- **Given:** An external output root whose existing configs symlink points into the raw collection.
- **When:** Request configuration-only generation for Helmholtz.
- **Expect:** Resolved-path overlap raises and every native filename and byte remains unchanged.
- **Why:** Checking only the output root would allow configuration writes to follow a link into raw data.

### WellDriverConfigurationTests.test_cli_resumes_existing_campaign_then_starts_unreached_dataset

This test aims to verify that CLI resume starts a dataset whose campaign was never reached.

- **Test ID:** WRUN26
- **Given:** Native headers for both problems and only the first problem's campaign directory exists.
- **When:** Invoke the default two-dataset resume command with model execution replaced by an observer.
- **Expect:** The first campaign receives resume=True and the second receives resume=False.
- **Why:** An interrupted two-problem command must continue into a previously unstarted problem.

### WellDriverConfigurationTests.test_cli_resume_requires_existing_campaign_before_creating_output

This test aims to verify that CLI resume fails before writing when no campaign exists.

- **Test ID:** WRUN27
- **Given:** Native headers for both problems and a nonexistent output root.
- **When:** Request two-dataset resume while execution deliberately fails if invoked.
- **Expect:** FileNotFoundError identifies missing campaigns without creating output or starting training.
- **Why:** A mistaken resume destination must not become a silently new experiment.

### WellDriverWorkflowTests.test_evaluation_preserves_every_test_identity

This test aims to verify that bounded plots do not bound any model's official test evaluation.

- **Test ID:** WRUN03
- **Given:** Two official test trajectories and only one plotted example per model.
- **When:** Read each actual CPU run's per-trajectory evaluation table and native-read trace.
- **Expect:** FNO, SNO and LSNO each evaluate both test identities exactly once.
- **Why:** A figure limit must not turn the complete benchmark into a sampled evaluation.

### WellDriverWorkflowTests.test_metrics_use_complete_physical_forecasts

This test aims to verify that every model's complete test metrics use physical values.

- **Test ID:** WRUN04
- **Given:** Three validation-best models trained on one-step windows with three test target frames.
- **When:** Independently restore each model, forecast both records and compute NumPy norms.
- **Expect:** Complete and per-step errors plus final-frame population diagnostics match all reports.
- **Why:** Short training windows must not shorten testing or change the units used for comparison.

### WellDriverWorkflowTests.test_field_figures_and_gifs_are_limited_to_selected_examples

This test aims to verify that every model saves bounded field figures and GIFs.

- **Test ID:** WRUN05
- **Given:** Two pressure channels, two test records and plot_count one for all three models.
- **When:** Inspect the actual evaluation images and saved per-run loss plots.
- **Expect:** Each model has two PNGs and two GIFs for only trajectory zero plus its metric/loss plots.
- **Why:** Complete metric evaluation must remain independent of expensive example rendering.

### WellDriverWorkflowTests.test_native_inputs_remain_unchanged_through_training_and_evaluation

This test aims to verify that three-model training never rewrites native input data.

- **Test ID:** WRUN06
- **Given:** Exact native HDF5 bytes captured before the actual three-model campaign.
- **When:** Compare the collection after training, testing and all comparisons.
- **Expect:** Every original native filename and byte remains identical.
- **Why:** Runtime sanitization and normalization must not mutate authoritative external data.

### WellDriverWorkflowTests.test_configuration_uses_official_membership_without_cross_validation

This test aims to verify that all compared models retain the official role policy.

- **Test ID:** WRUN07
- **Given:** Three resolved model runs from a script-generated native Well campaign.
- **When:** Read their saved role declarations and source snapshots.
- **Expect:** Every run selects only official fold zero and has the identical native membership.
- **Why:** Independently trained models must compare the same original training and held-out records.

### WellDriverWorkflowTests.test_test_forecasts_select_the_validation_best_checkpoint

This test aims to verify that every model evaluates its validation-selected checkpoint.

- **Test ID:** WRUN08
- **Given:** Three completed CPU model runs declared by the server campaign.
- **When:** Read each selection policy and evaluation checkpoint path.
- **Expect:** All three reports identify their own best checkpoint.
- **Why:** Test data must not select weights or silently replace validation selection with last state.

### WellDriverWorkflowTests.test_driver_saves_only_training_extrema_for_normalization

This test aims to verify that every model fits only dynamic training extrema.

- **Test ID:** WRUN09
- **Given:** Training pressure extrema [38,76], a stationary mask and much larger held-out values.
- **When:** Read each actual run's normalization and checkpoint scale artifacts.
- **Expect:** All three save max-absolute scale [38,76] and only training record identities.
- **Why:** Held-out values and static geometry must not enter dynamic normalization fitting.

### WellDriverWorkflowTests.test_z_requested_prediction_export_keeps_every_full_forecast

This test aims to verify that optional export saves every model's complete physical predictions.

- **Test ID:** WRUN10
- **Given:** A completed three-model campaign with two official test records and three target frames.
- **When:** Explicitly resume the driver with zero plots and prediction export enabled.
- **Expect:** Each model writes both physical forecast arrays matching independently restored predictions.
- **Why:** Exporting results must remain optional without sampling records or saving scaled outputs.

### WellDriverWorkflowTests.test_three_native_models_finish_with_distinct_run_owned_checkpoints

This test aims to verify that native masked training creates three independently owned models.

- **Test ID:** WRUN15
- **Given:** FNO, SNO and LSNO trained for one CPU epoch on the same 2x3 pressure-and-mask task.
- **When:** Inspect their completed run status, architecture declarations and best checkpoint paths.
- **Expect:** Three separate completed runs predict two dynamic channels with one static input channel.
- **Why:** A comparison must train the requested architectures rather than reuse or substitute one model.

### WellDriverWorkflowTests.test_comparison_tables_cover_each_model_and_identical_test_population

This test aims to verify that combined reports compare every model on the same complete population.

- **Test ID:** WRUN16
- **Given:** Three complete two-record model reports and their combined evaluation directory.
- **When:** Read the combined summary, trajectory CSV and per-step CSV.
- **Expect:** All three models contribute two ordered official records and all three forecast steps.
- **Why:** Aggregate comparison figures must be backed by the same auditable test populations.

### WellDriverWorkflowTests.test_matched_comparison_figures_and_gifs_use_all_three_predictions

This test aims to verify that comparison PNGs and GIFs receive matched predictions from all models.

- **Test ID:** WRUN17
- **Given:** One selected two-channel official test record and three completed per-model forecasts.
- **When:** Inspect recorded rendering inputs and the actual combined image files.
- **Expect:** The same record and predictions feed a three-model comparison with two PNGs and GIFs.
- **Why:** Side-by-side comparisons must not mix trajectory identities or regenerate different forecasts.

### WellDriverWorkflowTests.test_comparison_loss_curves_include_each_model_and_metric

This test aims to verify that loss comparison artifacts include every trained model.

- **Test ID:** WRUN18
- **Given:** Three actual one-epoch runs with saved training and validation histories.
- **When:** Read the combined loss curve table and PNG.
- **Expect:** All nine model/metric combinations have finite epoch-zero values and a valid loss image.
- **Why:** Training behavior must be compared alongside final held-out prediction metrics.

### WellDriverWorkflowTests.test_default_run_removes_example_cache_without_exporting_forecasts

This test aims to verify that the default driver removes temporary full prediction caches.

- **Test ID:** WRUN19
- **Given:** A completed run that rendered matched examples without requesting prediction exports.
- **When:** Inspect its initial saved array list and remaining temporary cache directories.
- **Expect:** No prediction arrays or .plot-predictions directories remain.
- **Why:** Comparing native full fields must not silently accumulate large forecast exports.

### WellDriverWorkflowTests.test_completed_driver_resume_reuses_checkpoints_and_training_scales

This test aims to verify that completed driver resume never launches training or refits scales.

- **Test ID:** WRUN20
- **Given:** A completed real three-model campaign with saved checkpoints and train-only scales.
- **When:** Resume with worker launches and normalization fitting deliberately failing if invoked.
- **Expect:** Resume succeeds while saved source, architecture, scale and checkpoint bytes are identical.
- **Why:** Generating fresh comparisons from completed runs must retain the original fitted models.

### WellDriverWorkflowTests.test_resume_rejects_changed_training_plan_before_evaluating

This test aims to verify that driver resume rejects a different saved training plan.

- **Test ID:** WRUN21
- **Given:** A completed one-epoch campaign and a declaration changing its training epochs to two.
- **When:** Resume that declaration while test-report evaluation deliberately fails if reached.
- **Expect:** The saved comparison plan mismatch raises before any report evaluation.
- **Why:** Reusing checkpoints under changed hyperparameters would misrepresent the trained experiment.

### WellDriverWorkflowTests.test_comparison_rejects_report_with_different_test_identity

This test aims to verify that combined comparison rejects a report for different test records.

- **Test ID:** WRUN22
- **Given:** Valid model reports and a copied FNO table whose first record ID is changed.
- **When:** Combine the reports against the original authoritative membership.
- **Expect:** ValueError identifies different ordered test records before any metrics are combined.
- **Why:** Compatible counts alone do not establish comparable scientific test populations.

### WellDriverWorkflowTests.test_prediction_cache_is_removed_after_report_failure

This test aims to verify that temporary comparison caches are removed after evaluation failure.

- **Test ID:** WRUN23
- **Given:** An existing campaign and a report writer that creates a cache then deliberately fails.
- **When:** Invoke the driver while reusing the completed campaign path.
- **Expect:** The report error propagates and no .plot-predictions directory remains.
- **Why:** Failed comparisons must not leave large hidden full-trajectory caches behind.

### WellDriverWorkflowTests.test_individual_metric_figures_keep_the_architecture_label

This test aims to verify that each model's metric figure uses its architecture label.

- **Test ID:** WRUN24
- **Given:** A real FNO, SNO and LSNO evaluation that also computes L1 and L2 summary columns.
- **When:** Observe the result keys supplied to each individual metric figure renderer.
- **Expect:** The three singleton figure labels are FNO, SNO and LSNO in model order.
- **Why:** Scalar metric names must not replace the trained model's name in saved figures.

### RadiativeWellDriverWorkflowTests.test_radiative_scalar_vector_task_trains_all_three_native_models

This test aims to verify that the radiative scalar/vector selection trains every model.

- **Test ID:** WRUN25
- **Given:** Official two-record 2x3 TRL roles storing density, pressure and two velocity components.
- **When:** Run the real three-model CPU driver on reversed native spatial axes without a static field.
- **Expect:** All architectures predict four channels, report every two-step test forecast and preserve raw bytes.
- **Why:** Successful masked Helmholtz training alone cannot establish the radiative problem's independent workflow.

## test_rectangular_shearlets.py

### GridShapeTests.test_square_integer_becomes_two_axes

This test aims to verify that grid_shape expands a square integer.

- **Test ID:** RSH01
- **Given:** A square size of eight.
- **When:** Resolve its two-axis grid shape.
- **Expect:** The immutable tuple (8, 8).
- **Why:** Existing square configurations must retain their spatial meaning.

### GridShapeTests.test_pair_is_copied_to_immutable_axes

This test aims to verify that grid_shape copies a mutable grid pair.

- **Test ID:** RSH02
- **Given:** A caller-owned list [8, 14].
- **When:** Resolve the shape and then change the caller's first axis.
- **Expect:** The returned tuple remains (8, 14).
- **Why:** Model grids cannot change through later configuration mutation.

### GridShapeTests.test_pair_requires_exactly_two_axes

This test aims to verify that grid_shape rejects a pair with wrong length.

- **Test ID:** RSH03
- **Given:** Empty, one-axis and three-axis sequences.
- **When:** Resolve each as a two-dimensional grid.
- **Expect:** ValueError names grid_size and the two-dimension requirement.
- **Why:** Extra or missing dimensions cannot be silently interpreted.

### GridShapeTests.test_axes_require_nonboolean_python_integers

This test aims to verify that grid_shape rejects noninteger grid axes.

- **Test ID:** RSH04
- **Given:** A float, string or boolean as either axis or the square size.
- **When:** Resolve each proposed grid.
- **Expect:** TypeError names grid_size.
- **Why:** Grid dimensions must not rely on implicit numerical conversion.

### GridShapeTests.test_each_axis_has_at_least_two_points

This test aims to verify that grid_shape rejects a spatial axis below two.

- **Test ID:** RSH05
- **Given:** A square or rectangular grid with an axis of minus one, zero or one.
- **When:** Resolve each proposed grid.
- **Expect:** ValueError names grid_size and the minimum of two points.
- **Why:** Every represented spatial direction needs a nontrivial grid.

### RectangularShearletTests.test_default_schedule_uses_largest_axis

This test aims to verify that default_shears uses the largest grid axis.

- **Test ID:** RSH06
- **Given:** Rectangles spanning sizes 128 and 129 in either orientation.
- **When:** Choose the default shear schedules.
- **Expect:** Each includes the seventh scale used for size 129.
- **Why:** The longer grid axis must retain the large-grid directional schedule.

### RectangularShearletTests.test_windows_cover_all_rectangular_frequencies

This test aims to verify that rectangular shearlet_windows has unit power coverage.

- **Test ID:** RSH07
- **Given:** Even 8x14 and odd 9x7 native grids with shear counts (1, 2).
- **When:** Sum the squared windows over all bands.
- **Expect:** A value of one at every stored rFFT frequency.
- **Why:** Rectangular Fourier corners and edge modes must not lose amplitude.

### RectangularShearletTests.test_rectangular_dc_remains_in_lowpass

This test aims to verify that rectangular shearlet_windows assigns DC to lowpass.

- **Test ID:** RSH08
- **Given:** An 8x14 rectangle with shear counts (1, 2).
- **When:** Inspect the zero frequency in every ordered band.
- **Expect:** Only the first band equals one; the other twelve equal zero.
- **Why:** Constant fields require an unchanged explicit low-frequency component.

### RectangularShearletTests.test_square_pair_preserves_exact_bank_and_basis

This test aims to verify that square-pair shearlets preserve integer-grid values.

- **Test ID:** RSH09
- **Given:** Equivalent square declarations eight and (8, 8).
- **When:** Construct their windows and four-term bases on the native grid.
- **Expect:** Every CPU float32 and complex64 entry is exactly equal.
- **Why:** Rectangular support must not alter generated square experiments.

### RectangularShearletTests.test_transfer_cutoff_uses_both_reference_axes

This test aims to verify that rectangular shearlet_basis limits each reference axis.

- **Test ID:** RSH10
- **Given:** A 16x28 evaluation grid referencing an 8x14 training grid.
- **When:** Sum its first basis terms across bands.
- **Expect:** Unit coverage only at |ky| < 4 and kx < 7, with zero elsewhere.
- **Why:** Resolution transfer cannot use the height cutoff for both directions.

### RectangularShearletTests.test_same_reference_shape_keeps_native_edges

This test aims to verify that equivalent rectangular references keep native edge modes.

- **Test ID:** RSH11
- **Given:** A tuple current shape (8, 14) and a list reference shape [8, 14].
- **When:** Sum the first basis terms over bands.
- **Expect:** Unit coverage at every stored native frequency including Nyquist edges.
- **Why:** Representation differences must not accidentally activate transfer cutoffs.

### RectangularConvolutionTests.test_band_identity_reconstructs_rectangular_fields

This test aims to verify that ShearletConv2d reconstructs a rectangular identity multiplier.

- **Test ID:** RSH12
- **Given:** A two-channel rectangular field and unit first-term diagonal band weights.
- **When:** Convolve both even-width and odd-width fields.
- **Expect:** The output equals the supplied native field within FFT roundoff.
- **Why:** Both native axis sizes must reach irfft2 without padding or resampling.

### RectangularConvolutionTests.test_rectangular_input_gradient_matches_pointwise_mixer

This test aims to verify that rectangular ShearletConv2d differentiates a known channel mixer.

- **Test ID:** RSH13
- **Given:** All first-term bands use the matrix [[2, -1], [0.5, 3]] on an 8x14 field.
- **When:** Backpropagate the squared output sum.
- **Expect:** Its input gradient matches the analytical pointwise matrix derivative.
- **Why:** Rectangular FFT shapes must preserve training gradients as well as predictions.

### RectangularConvolutionTests.test_rectangular_checkpoint_round_trip

This test aims to verify that rectangular ShearletConv2d checkpoints restore predictions.

- **Test ID:** RSH14
- **Given:** Equivalent tuple/list 8x14 layers with the same shear schedule.
- **When:** Load one layer's state into the other and predict the same field.
- **Expect:** Both predictions are exactly equal on CPU.
- **Why:** JSON list shapes and Python tuple shapes describe the same saved basis.

### RectangularConvolutionTests.test_reference_width_mismatch_rejects_checkpoint

This test aims to verify that ShearletConv2d rejects a checkpoint with a different reference width.

- **Test ID:** RSH15
- **Given:** Two 16x28 layers referencing 8x14 and 8x12 training grids.
- **When:** Load weights learned for the first reference into the second.
- **Expect:** RuntimeError identifies incompatible reference_size and shears.
- **Why:** Matching heights and parameter shapes do not imply matching reference statistics.


## test_native_models.py

### NativeSNOTests.test_rectangular_conditioned_output_shape

This test aims to verify that SNO predicts dynamic channels on a rectangle.

- **Test ID:** NMOD01
- **Given:** Two two-channel frames and one static channel on an 8x12 grid.
- **When:** Apply a conditioned SNO to all five input channels.
- **Expect:** A float32 next frame with two channels on the same 8x12 grid.
- **Why:** A geometry input must not become a predicted field or force resampling.

### NativeSNOTests.test_static_channel_receives_gradient

This test aims to verify that SNO uses static conditioning differentiably.

- **Test ID:** NMOD02
- **Given:** A seeded SNO and a five-channel rectangular input requiring gradients.
- **When:** Backpropagate the squared prediction sum.
- **Expect:** Finite, nonzero gradients in the final static input channel.
- **Why:** Accepting the extra width alone must not leave the mask disconnected.

### NativeLSNOTests.test_transport_predictor_receives_static_conditioning

This test aims to verify that LSNO conditions its flow predictor on the mask.

- **Test ID:** NMOD03
- **Given:** Four dynamic channels followed by a distinct stationary mask.
- **When:** Observe the tensor entering the real transport predictor.
- **Expect:** Exactly the full five-channel supplied input.
- **Why:** Geometry must inform the learned transport as well as the correction.

### NativeLSNOTests.test_core_receives_transported_dynamics_and_stationary_mask

This test aims to verify that LSNO preserves the mask in its native frame.

- **Test ID:** NMOD04
- **Given:** Distinct dynamics and mask, with transport fixed to one horizontal pixel.
- **When:** Observe the tensor entering the correction core.
- **Expect:** Shifted dynamic channels followed by the original unshifted mask.
- **Why:** Stationary geometry must not move with the transported physical state.

### NativeLSNOTests.test_prediction_and_alignment_use_latest_dynamic_frame

This test aims to verify that LSNO excludes masks from its residual frame.

- **Test ID:** NMOD05
- **Given:** Two dynamic fields, one mask and a known one-pixel transport map.
- **When:** Apply LSNO with its initially zero correction projection.
- **Expect:** Prediction and z_last equal the shifted latest two dynamic fields.
- **Why:** Taking the final input channels would silently predict a mask as state.

### NativeLSNOTests.test_conditioned_transport_only_output_excludes_mask

This test aims to verify that LSNO transport-only mode predicts dynamic fields.

- **Test ID:** NMOD06
- **Given:** A masked LSNO with identity transport and warp_only enabled.
- **When:** Replace the core with a failing dependency and predict a frame.
- **Expect:** The latest two dynamic fields without evaluating the core.
- **Why:** A conditioning channel must not change the transport-only output contract.

### NativeLSNOTests.test_static_correction_receives_gradient

This test aims to verify that LSNO learns corrections from static conditioning.

- **Test ID:** NMOD07
- **Given:** A seeded LSNO with a nonzero correction projection and a masked input.
- **When:** Backpropagate the squared prediction sum.
- **Expect:** Finite, nonzero gradients in the static input channel.
- **Why:** The fixed mask must remain connected to the correction model.

### NativeLSNOTests.test_scalar_smoothing_transfers_independently_per_axis

This test aims to verify that LSNO scales Gaussian widths per spatial axis.

- **Test ID:** NMOD08
- **Given:** Scalar training sigma 1 on an 8x24 grid and inference on 16x24.
- **When:** Construct the transferred model.
- **Expect:** Height sigma 2 and width sigma 1 in inference pixels.
- **Why:** A change of height must not change the physical smoothing along width.

### NativeLSNOTests.test_default_smoothing_uses_each_native_axis

This test aims to verify that LSNO defaults Gaussian widths per native axis.

- **Test ID:** NMOD09
- **Given:** A 16x24 inference grid without a requested Gaussian width.
- **When:** Construct LSNO.
- **Expect:** Pixel sigmas 16/64 and 24/64 along height and width.
- **Why:** Defaults must preserve the same domain-relative scale on a rectangle.

### NativeLSNOTests.test_pair_smoothing_transfers_each_training_scale

This test aims to verify that LSNO transfers separately supplied Gaussian widths.

- **Test ID:** NMOD10
- **Given:** Training sigmas (0.5, 4) on 8x48 and inference on 16x24.
- **When:** Construct LSNO with the explicit pair.
- **Expect:** Inference sigmas (1, 2).
- **Why:** Anisotropic smoothing settings must retain their per-axis meaning.

### AnisotropicWarpTests.test_gaussian_matches_independent_periodic_impulse

This test aims to verify that Gaussian smoothing uses both requested pixel widths.

- **Test ID:** NMOD11
- **Given:** An impulse on an 8x12 grid and Gaussian sigmas (0.5, 1).
- **When:** Apply the separable circular Gaussian.
- **Expect:** The independently normalized two-dimensional discrete Gaussian wraps at seams.
- **Why:** A shape test cannot detect exchanged or accidentally isotropic kernels.

### AnisotropicWarpTests.test_kernel_fit_checks_the_corresponding_axis

This test aims to verify that StreamWarp accepts kernels fitting each separate axis.

- **Test ID:** NMOD12
- **Given:** A 4x16 grid and sigmas (0.5, 4), with radii (2, 12).
- **When:** Predict velocities using one Fourier mode.
- **Expect:** A finite velocity field retaining the 4x16 native shape.
- **Why:** Comparing both radii with the shorter axis would reject a valid rectangle.

### AnisotropicWarpTests.test_kernel_exceeding_one_axis_is_rejected

This test aims to verify that StreamWarp rejects a Gaussian radius exceeding its axis.

- **Test ID:** NMOD13
- **Given:** A 4x16 grid and height sigma 2 requiring radius 6.
- **When:** Predict velocities.
- **Expect:** ValueError identifies the Gaussian sigma.
- **Why:** Circular padding cannot wrap more than one complete height.

### AnisotropicWarpTests.test_sigma_pair_requires_two_values

This test aims to verify that StreamWarp requires exactly two anisotropic widths.

- **Test ID:** NMOD14
- **Given:** Empty, one-value and three-value sigma sequences.
- **When:** Construct the warp.
- **Expect:** ValueError names sigma for every malformed pair.
- **Why:** Per-axis interpretation must be explicit and unambiguous.

### AnisotropicWarpTests.test_sigma_pair_requires_real_nonboolean_values

This test aims to verify that StreamWarp requires real numeric Gaussian widths.

- **Test ID:** NMOD15
- **Given:** A sigma pair containing True, a string or None.
- **When:** Construct the warp.
- **Expect:** TypeError identifies sigma.
- **Why:** Kernel widths must not depend on implicit numeric conversion.

### AnisotropicWarpTests.test_sigma_pair_requires_finite_values

This test aims to verify that StreamWarp rejects nonfinite anisotropic widths.

- **Test ID:** NMOD16
- **Given:** A sigma pair containing infinity or NaN.
- **When:** Construct the warp.
- **Expect:** ValueError requires finite sigma.
- **Why:** Nonfinite Gaussian widths cannot produce a valid smoothing kernel.

### AnisotropicWarpTests.test_sigma_pair_requires_positive_values

This test aims to verify that StreamWarp rejects nonpositive anisotropic widths.

- **Test ID:** NMOD17
- **Given:** A sigma pair containing zero or a negative width.
- **When:** Construct the warp.
- **Expect:** ValueError requires positive sigma.
- **Why:** Gaussian normalization divides by both pixel widths.

### ConditioningCountTests.test_static_channel_count_requires_integer

This test aims to verify that SNO and LSNO require integer conditioning widths.

- **Test ID:** NMOD18
- **Given:** Static channel counts True, 1.0 or None.
- **When:** Construct either model.
- **Expect:** TypeError names static_channels.
- **Why:** The declared lifting width must not use implicit channel-count conversion.

### ConditioningCountTests.test_static_channel_count_requires_nonnegative_value

This test aims to verify that SNO and LSNO reject negative conditioning widths.

- **Test ID:** NMOD19
- **Given:** Static channel count -1.
- **When:** Construct either model.
- **Expect:** ValueError names static_channels.
- **Why:** Zero means absent conditioning; negative channel counts have no meaning.


## test_native_comparison.py

### NativeComparisonSettingsTests.test_in_memory_campaign_resolution_matches_file_loading

This test aims to verify that campaign validation needs no saved JSON file.

- **Test ID:** NC01
- **Given:** One native campaign declaring FNO, SNO and LSNO in that order.
- **When:** Resolve its in-memory declaration and then load its equivalent JSON.
- **Expect:** Both canonical plans match and validation leaves its input unchanged.
- **Why:** Configuration writers need complete validation before publishing files.

### NativeComparisonSettingsTests.test_shearlet_config_resolves_rectangular_training_grid

This test aims to verify that shearlet configuration preserves both grid axes.

- **Test ID:** NC02
- **Given:** A native 2-by-3 grid with one selected mask and no training-grid override.
- **When:** Resolve separate SNO and LSNO declarations.
- **Expect:** Both the inference and training grids remain [2,3], with one static channel.
- **Why:** Deriving a square from the first axis would change the native field shape.

### NativeComparisonSettingsTests.test_shearlet_config_rejects_malformed_grid_shapes

This test aims to verify that grid declarations contain two valid dimensions.

- **Test ID:** NC03
- **Given:** Scalar or axis-pair grids with missing, extra, boolean or sub-two dimensions.
- **When:** Resolve SNO and LSNO settings for each malformed grid.
- **Expect:** A TypeError or ValueError names model.parameters.grid_size.
- **Why:** Invalid rectangular settings must fail before allocating model parameters.

### NativeComparisonSettingsTests.test_shearlet_config_rejects_malformed_training_grid

This test aims to verify that the reference grid obeys the same axis contract.

- **Test ID:** NC04
- **Given:** A valid rectangular inference grid with train_grid_size=[2,0].
- **When:** Resolve SNO and LSNO settings.
- **Expect:** A ValueError names model.parameters.train_grid_size.
- **Why:** Shear schedules and transport scaling must not derive from invalid reference axes.

### NativeComparisonSettingsTests.test_shearlet_config_requires_declared_static_input_capacity

This test aims to verify that selected static fields have declared input channels.

- **Test ID:** NC05
- **Given:** One selected native mask and static_channels=0.
- **When:** Resolve SNO and LSNO settings without reading the native channel layout.
- **Expect:** A ValueError identifies the omitted selected static fields.
- **Why:** A geometry mask must not be silently discarded from a conditioned experiment.

### NativeComparisonSettingsTests.test_shearlet_config_rejects_static_channels_without_static_selection

This test aims to verify that static input channels require selected source fields.

- **Test ID:** NC06
- **Given:** No static field selection and static_channels=1.
- **When:** Resolve SNO and LSNO settings.
- **Expect:** A ValueError explains that static_channels requires selected static fields.
- **Why:** Extra channels must describe actual source data rather than a hidden model input.

### NativeComparisonSettingsTests.test_loaded_layout_requires_exact_shearlet_static_channel_count

This test aims to verify that runtime static inputs match inspected channel metadata.

- **Test ID:** NC07
- **Given:** One selected scalar mask but a declaration reserving two static channels.
- **When:** Build SNO and LSNO against the loaded native layout.
- **Expect:** A ValueError identifies the mismatch with the actual static channels.
- **Why:** A selected field may have several components, so exact equality needs native metadata.

### NativeComparisonSettingsTests.test_loaded_layout_requires_both_shearlet_spatial_axes

This test aims to verify that runtime grids match the entire native spatial shape.

- **Test ID:** NC08
- **Given:** Native 2-by-3 fields and a model declaring a 2-by-4 grid.
- **When:** Build SNO and LSNO against the loaded native layout.
- **Expect:** A ValueError identifies the grid mismatch.
- **Why:** Matching only the height would allow a rectangular width to be silently lost.

### NativeComparisonSettingsTests.test_campaign_derives_native_dimensions_and_static_channels_for_every_model

This test aims to verify that campaigns construct all models on one native layout.

- **Test ID:** NC09
- **Given:** Two pressure channels, history two, a 2-by-3 grid and one scalar mask.
- **When:** Derive and build FNO, SNO and LSNO settings for the same official case.
- **Expect:** FNO has five inputs/two outputs; shearlet models have [2,3] and one static input.
- **Why:** Model comparisons must keep every native dynamic and conditioning component aligned.



## test_prediction.py

### PredictionTests.test_future_frames_do_not_enter_the_forecast

This test aims to verify that predict_trajectory uses only observed frames.

- **Test ID:** PR01
- **Given:** Histories [2, 4] followed by three deliberately unrelated target values.
- **When:** Forecast with a model that adds one to the latest observed state.
- **Expect:** Both target choices produce exactly [5, 6, 7].
- **Why:** Plotting and evaluation must use autoregression without target leakage.

### PredictionTests.test_static_fields_keep_their_units_at_every_step

This test aims to verify that predict_trajectory scales only dynamic fields.

- **Test ID:** PR02
- **Given:** Latest physical value four, scale two and a binary two-by-two mask.
- **When:** Forecast three steps that add the static value plus one in training units.
- **Expect:** Every step adds four at mask one and two at mask zero in physical units.
- **Why:** Static conditioning must persist without normalization or boundary clamping.

### PredictionTests.test_prediction_disables_gradient_recording

This test aims to verify that predict_trajectory evaluates without autograd.

- **Test ID:** PR03
- **Given:** A model that records gradient mode during a two-step forecast.
- **When:** Predict from a tensor that requires gradients.
- **Expect:** Both model calls observe gradient recording disabled.
- **Why:** Reporting predictions must not retain training graphs or their memory.

### PredictionCheckpointTests.test_restoration_loads_exact_operator_weights

This test aims to verify that restore_prediction_model restores learned weights.

- **Test ID:** PR04
- **Given:** A checkpoint with one convolution weight equal to three.
- **When:** Restore a fresh one-channel convolution for CPU prediction.
- **Expect:** Input two produces exactly six and the returned model is in evaluation mode.
- **Why:** Shared evaluation must use trained weights without constructing a trainer.

### PredictionCheckpointTests.test_restoration_preserves_channel_scale_values

This test aims to verify that restore_prediction_model keeps training scales.

- **Test ID:** PR05
- **Given:** A checkpoint declaring maximum-absolute channel scale four.
- **When:** Restore it for normalized prediction.
- **Expect:** The returned CPU scale equals exactly four.
- **Why:** Physical-unit evaluation must reuse fitted scales without refitting them.

### PredictionCheckpointTests.test_normalized_restoration_requires_a_scale

This test aims to verify that restore_prediction_model rejects missing scales.

- **Test ID:** PR06
- **Given:** A normalized run whose checkpoint contains model weights but no scale.
- **When:** Restore that checkpoint for prediction.
- **Expect:** A ValueError identifies the absent scale and checkpoint path.
- **Why:** Saved-model comparison must not silently forecast in incorrect physical units.

### PredictionCheckpointTests.test_restoration_rejects_unusable_scale_values

This test aims to verify that restore_prediction_model validates channel divisors.

- **Test ID:** PR07
- **Given:** Checkpoints with zero, negative, NaN or infinite channel scales.
- **When:** Restore each checkpoint for normalized prediction.
- **Expect:** A ValueError requires finite positive scales.
- **Why:** Invalid checkpoint metadata must fail before any prediction is plotted or scored.

### PredictionCheckpointTests.test_restoration_rejects_missing_operator_weights

This test aims to verify that restore_prediction_model retains strict weight loading.

- **Test ID:** PR08
- **Given:** A checkpoint with no model weight for a one-channel convolution.
- **When:** Restore the checkpoint into that convolution.
- **Expect:** PyTorch reports the missing weight instead of retaining random parameters.
- **Why:** A complete learned operator is required for a meaningful comparison.

## test_static_data.py

### StaticConfigTests.test_default_has_no_static_fields

This test aims to verify that ForecastConfig defaults to no conditioning.

- **Test ID:** STD01
- **Given:** Only state, history and frames are declared.
- **When:** Construct ForecastConfig.
- **Expect:** static_fields is empty.
- **Why:** Existing generated configurations retain their model inputs.

### StaticConfigTests.test_static_field_order_is_owned

This test aims to verify that ForecastConfig copies ordered static selections.

- **Test ID:** STD02
- **Given:** A caller list selects mask then coefficient.
- **When:** Construct a task and mutate the list.
- **Expect:** The original ordered tuple remains.
- **Why:** Caller mutation cannot change conditioning channel identities.

### StaticConfigTests.test_static_selection_requires_an_ordered_sequence

This test aims to verify that ForecastConfig requires ordered static selections.

- **Test ID:** STD03
- **Given:** Scalar, unordered or absent static selections.
- **When:** Construct each task.
- **Expect:** TypeError rejects the declaration.
- **Why:** Channel meaning requires an explicit unambiguous selection.

### StaticConfigTests.test_static_and_forecast_fields_are_disjoint

This test aims to verify that ForecastConfig rejects overlapping static targets.

- **Test ID:** STD04
- **Given:** State is both forecast and static.
- **When:** Construct a task.
- **Expect:** ValueError reports overlap.
- **Why:** A field cannot both evolve and remain fixed during rollout.

### StaticConfigTests.test_parser_keeps_static_fields_for_generated_sources

This test aims to verify that parse_case_config accepts explicit static fields.

- **Test ID:** STD05
- **Given:** A generated source selects a mask as static conditioning.
- **When:** Parse its case declaration.
- **Expect:** The task retains mask separately from state.
- **Why:** Conditioning is a shared record contract independent of source provider.

### StaticAdapterTests.test_scalar_static_axes_are_packed_by_name

This test aims to verify that adapt_record packs static axes by physical names.

- **Test ID:** STD06
- **Given:** A mask is stored in y,x order on a rectangular grid.
- **When:** Adapt it as conditioning.
- **Expect:** The x,y,channel array equals [[0,1,2],[3,4,5]].
- **Why:** Native storage order must not rotate conditioning geometry.

### StaticAdapterTests.test_static_field_and_component_order_are_explicit

This test aims to verify that adapt_record preserves static component ordering.

- **Test ID:** STD07
- **Given:** Vector coefficients declare z,x before a scalar mask.
- **When:** Select coefficient then mask.
- **Expect:** Values and units follow z,x,mask without alphabetization.
- **Why:** The model input must match declared scientific channel meaning.

### StaticAdapterTests.test_static_storage_is_owned_without_temporal_repetition

This test aims to verify that adapt_record owns one copy of static spatial fields.

- **Test ID:** STD08
- **Given:** A source mask and two independently adapted trajectories.
- **When:** Modify one returned static array.
- **Expect:** The source and other adaptation remain unchanged with float32 C storage.
- **Why:** Geometry should occupy one spatial array and preserve record ownership.

### StaticAdapterTests.test_static_conditioning_does_not_change_forecast_values

This test aims to verify that adapt_record keeps static channels outside targets.

- **Test ID:** STD09
- **Given:** The same dynamic state adapted with and without a mask.
- **When:** Compare dynamic arrays and selected targets.
- **Expect:** Values, context, targets and forecast channels agree exactly.
- **Why:** Geometry must never become a predicted output.

### StaticAdapterTests.test_static_metadata_is_retained

This test aims to verify that adapt_record preserves selected static metadata.

- **Test ID:** STD10
- **Given:** Mask metadata declares fixed geometry.
- **When:** Select the mask as conditioning.
- **Expect:** Its immutable metadata remains available.
- **Why:** Packing must retain source declarations without interpreting boundaries.

### StaticAdapterTests.test_missing_static_field_reports_record_and_name

This test aims to verify that adapt_record reports absent conditioning fields.

- **Test ID:** STD11
- **Given:** A task requests missing coefficient.
- **When:** Adapt record-0.
- **Expect:** ValueError names record-0 and coefficient.
- **Why:** Missing geometry must not be silently omitted.

### StaticAdapterTests.test_static_field_cannot_evolve

This test aims to verify that adapt_record rejects evolving conditioning fields.

- **Test ID:** STD12
- **Given:** A field declared static uses the state trajectory.
- **When:** Adapt it as coefficient.
- **Expect:** ValueError identifies its evolution axis.
- **Why:** Future observations cannot leak into fixed model inputs.

### StaticAdapterTests.test_static_fields_require_complete_spatial_axes

This test aims to verify that adapt_record rejects incomplete static geometry.

- **Test ID:** STD13
- **Given:** A static field varies only in x.
- **When:** Request it as the mask.
- **Expect:** ValueError requires exactly x and y.
- **Why:** Undeclared broadcasting would invent a spatial interpretation.

### StaticAdapterTests.test_static_coordinates_must_match_dynamic_grid

This test aims to verify that adapt_record compares static spatial coordinates.

- **Test ID:** STD14
- **Given:** The mask x coordinates differ from the forecast grid.
- **When:** Adapt it as conditioning.
- **Expect:** ValueError names the mismatched x coordinates.
- **Why:** Matching shapes alone cannot align physical geometry.

### StaticAdapterTests.test_static_coordinate_units_must_match_dynamic_grid

This test aims to verify that adapt_record compares static coordinate units.

- **Test ID:** STD15
- **Given:** The mask declares centimeters while state declares meters.
- **When:** Adapt it as conditioning.
- **Expect:** ValueError names coordinate units.
- **Why:** Equal coordinate numbers with different units are not the same grid.

### StaticAdapterTests.test_static_float32_overflow_is_rejected

This test aims to verify that adapt_record rejects static float32 overflow.

- **Test ID:** STD16
- **Given:** A finite float64 mask contains 1e100.
- **When:** Pack it into model float32 inputs.
- **Expect:** ValueError identifies mask and float32 finiteness.
- **Why:** Source precision conversion must not introduce infinite model inputs.

### StaticBatchTests.test_layout_owns_static_channel_descriptions

This test aims to verify that TrajectoryLayout copies static channel metadata.

- **Test ID:** STD17
- **Given:** A caller-owned list describes a scalar mask.
- **When:** Construct the layout and clear that list.
- **Expect:** The layout still describes mask and dynamic shape is unchanged.
- **Why:** Replay metadata must not depend on later caller mutation.

### StaticBatchTests.test_layout_rejects_static_forecast_field_overlap

This test aims to verify that TrajectoryLayout rejects overlapping field roles.

- **Test ID:** STD18
- **Given:** State appears in dynamic and static channel declarations.
- **When:** Construct the layout.
- **Expect:** ValueError reports overlap.
- **Why:** Shape metadata must preserve distinct fixed and predicted fields.

### StaticBatchTests.test_lazy_batch_carries_one_static_array_per_sample

This test aims to verify that lazy batches append static inputs separately.

- **Test ID:** STD19
- **Given:** Three role-separated records with one static mask.
- **When:** Read a validation batch.
- **Expect:** Dynamic shapes are unchanged and static has shape 1,2,3,1.
- **Why:** The model needs geometry once per sample without target duplication.

### StaticBatchTests.test_unconditioned_lazy_batches_keep_pairs

This test aims to verify that lazy batches preserve pairs without static fields.

- **Test ID:** STD20
- **Given:** A task selects only dynamic state.
- **When:** Read its validation loader.
- **Expect:** The batch contains context and targets only.
- **Why:** Existing generated and external training contracts remain usable.

### StaticBatchTests.test_static_layout_order_is_checked_before_io

This test aims to verify that lazy loaders validate declared static selections.

- **Test ID:** STD21
- **Given:** The task requests mask but the layout describes coefficient.
- **When:** Construct loaders.
- **Expect:** ValueError occurs before the reader is called.
- **Why:** Invalid channel declarations should fail before expensive source reads.

### StaticBatchTests.test_later_static_channel_units_must_match_layout

This test aims to verify that lazy batches validate each static channel identity.

- **Test ID:** STD22
- **Given:** Validation declares mask unit 1 while training leaves it unknown.
- **When:** Read validation.
- **Expect:** ValueError names static channels.
- **Why:** A later record cannot change input units silently.

### StaticBatchTests.test_layout_extraction_does_not_scan_values

This test aims to verify that TrajectoryLayout reads only static metadata.

- **Test ID:** STD23
- **Given:** An already validated adapted trajectory and disabled NumPy isfinite.
- **When:** Extract its layout.
- **Expect:** Static channels are retained without any numeric scan.
- **Why:** Batch schema checks must not repeat expensive per-value validation.

### StaticBatchTests.test_eager_batches_carry_static_inputs

This test aims to verify that eager batching supplies fixed spatial inputs.

- **Test ID:** STD24
- **Given:** An eager case contains one mask per record.
- **When:** Read a validation batch.
- **Expect:** Its third tensor exactly equals the saved mask.
- **Why:** Generated and external records share the conditioning contract.

### StaticBatchTests.test_eager_static_grid_matches_trajectories

This test aims to verify that eager loaders reject mismatched static grids.

- **Test ID:** STD25
- **Given:** Validation static fields have swapped spatial dimensions.
- **When:** Construct loaders.
- **Expect:** ValueError reports the static grid mismatch.
- **Why:** Conditioning tensors must match their trajectory pixels.

### StaticBatchTests.test_eager_static_channel_counts_match_between_roles

This test aims to verify that eager loaders require conditioning in every role.

- **Test ID:** STD26
- **Given:** Training has a mask but validation has no conditioning.
- **When:** Construct loaders.
- **Expect:** ValueError reports differing static channel counts.
- **Why:** One model input schema must apply during training and evaluation.

### StaticBatchTests.test_generated_source_case_preserves_static_role_arrays

This test aims to verify that load_source_case retains generated static fields.

- **Test ID:** STD27
- **Given:** A prepared diffusion collection is enriched with record-specific masks.
- **When:** Load its saved fold with mask conditioning through the shared adapter.
- **Expect:** Every role preserves the exact mask and trajectory access shares tensor storage.
- **Why:** Generated experiments need the same fixed-input contract as external data.

### AdditionalStaticDeclarationTests.test_static_selection_requires_distinct_names

This test aims to verify that ForecastConfig rejects duplicate static names.

- **Test ID:** STD28
- **Given:** Mask is selected twice.
- **When:** Construct ForecastConfig.
- **Expect:** ValueError reports unique names.
- **Why:** Duplicate inputs must not silently alter the model channel count.

### AdditionalStaticDeclarationTests.test_static_selection_requires_nonblank_names

This test aims to verify that ForecastConfig rejects blank static names.

- **Test ID:** STD29
- **Given:** A static selection contains whitespace.
- **When:** Construct ForecastConfig.
- **Expect:** ValueError reports a blank name.
- **Why:** Input channels need meaningful scientific identifiers.

### AdditionalStaticDeclarationTests.test_well_parser_preserves_explicit_nonfinite_policy

This test aims to verify that parse_case_config preserves Well numeric policy.

- **Test ID:** STD30
- **Given:** A Helmholtz source explicitly declares nan_to_num and mask conditioning.
- **When:** Parse the source case.
- **Expect:** Both declarations are retained.
- **Why:** Source cleaning must be explicit and replayable alongside model inputs.

## test_static_rollout.py

### StaticRolloutTests.test_static_channels_follow_flattened_dynamic_history

This test aims to verify that rollout appends static channels once per step.

- **Test ID:** SR01
- **Given:** Two two-channel histories [1, 10], [2, 20] and static value 3.
- **When:** Predict two frames by adding the static value to both latest channels.
- **Expect:** Inputs are [1,10,2,20,3], then [2,20,5,23,3]; outputs have two channels.
- **Why:** Geometry conditions every step without becoming history or a prediction.

### StaticRolloutTests.test_rollout_preserves_caller_static_values

This test aims to verify that rollout does not modify caller conditioning.

- **Test ID:** SR02
- **Given:** Spatial static values [-2, 5] and two dynamic history frames.
- **When:** Forecast three steps with a conditioned model.
- **Expect:** The caller's static tensor retains exactly [-2, 5].
- **Why:** Reusing geometry across rollouts must not mutate source data.

### StaticRolloutTests.test_static_rollout_gradients_match_recurrence_with_checkpointing

This test aims to verify that rollout differentiates fixed conditioning across steps.

- **Test ID:** SR03
- **Given:** y_next = 2*y + 5, latest y=3, and two forecast steps.
- **When:** Differentiate the prediction sum with and without checkpointed steps.
- **Expect:** Outputs [11,27], weight gradient 20, latest gradient 6, static gradient 4.
- **Why:** Appending geometry must preserve feedback and recomputation gradients.

### StaticRolloutTests.test_static_fields_must_be_tensors

This test aims to verify that rollout rejects non-tensor static fields.

- **Test ID:** SR04
- **Given:** A nested Python list supplied as spatial conditioning.
- **When:** Forecast a frame.
- **Expect:** TypeError names static_fields and the torch.Tensor requirement.
- **Why:** Implicit conversion could silently choose a different device or precision.

### StaticRolloutTests.test_static_fields_require_four_nonempty_axes

This test aims to verify that rollout rejects malformed static tensor ranks.

- **Test ID:** SR05
- **Given:** A three-axis static tensor or a four-axis tensor with no channels.
- **When:** Forecast a frame.
- **Expect:** ValueError requires four nonempty axes.
- **Why:** Static fields have one batch axis, two spatial axes and a channel axis.

### StaticRolloutTests.test_static_fields_match_batch_and_space

This test aims to verify that rollout rejects static batch or spatial mismatch.

- **Test ID:** SR06
- **Given:** Static fields with a different batch, height or width from context.
- **When:** Forecast a frame.
- **Expect:** ValueError names the context batch, height and width requirement.
- **Why:** Broadcasting must not reuse another sample's geometry.

### StaticRolloutTests.test_static_fields_require_floating_values

This test aims to verify that rollout rejects nonfloating static tensors.

- **Test ID:** SR07
- **Given:** Integer spatial conditioning and floating-point context.
- **When:** Forecast a frame.
- **Expect:** TypeError requires float32 or float64 for static_fields.
- **Why:** The data adapter owns explicit conversion of native masks to model inputs.

### StaticRolloutTests.test_static_fields_match_context_dtype

This test aims to verify that rollout rejects a static precision mismatch.

- **Test ID:** SR08
- **Given:** Float64 conditioning and float32 context.
- **When:** Forecast a frame.
- **Expect:** ValueError requires the context dtype and device.
- **Why:** Implicit promotion can conflict with model parameters and alter runtime cost.

### StaticRolloutTests.test_static_fields_match_context_device

This test aims to verify that rollout rejects a static device mismatch.

- **Test ID:** SR09
- **Given:** CPU context and shape-only static fields on the meta device.
- **When:** Forecast a frame.
- **Expect:** ValueError requires the context dtype and device before accessing values.
- **Why:** A device contract error should not reach concatenation or model execution.

### StaticRolloutTests.test_static_fields_require_finite_values

This test aims to verify that rollout rejects nonfinite static conditioning.

- **Test ID:** SR10
- **Given:** Static conditioning containing NaN, positive infinity or negative infinity.
- **When:** Forecast a frame.
- **Expect:** ValueError identifies nonfinite static_fields before the model runs.
- **Why:** Data policy must resolve source values before autoregressive evaluation.

### StaticRolloutTests.test_static_mask_does_not_change_full_grid_loss

This test aims to verify that rollout losses include every spatial position.

- **Test ID:** SR11
- **Given:** Predictions [2,3], targets [1,1] and static mask [0,1].
- **When:** Forecast using the mask as conditioning and evaluate MSE.
- **Expect:** The full-grid loss is (1+4)/2 = 2.5.
- **Why:** Baseline conditioning does not mask residuals or clamp predicted outputs.

### StaticTrainingTests.test_training_normalizes_only_dynamic_fields

This test aims to verify that RolloutTraining scales dynamic fields only.

- **Test ID:** SR12
- **Given:** Histories [4,6], targets [16,26], saved dynamic scale 2 and static 5.
- **When:** Train a model adding the static value to the latest normalized prediction.
- **Expect:** Inputs begin [2,3,5], predictions are [8,13] and MSE is zero.
- **Why:** Geometry has separate meaning from physical channels and must retain its scale.

### StaticTrainingTests.test_evaluation_preserves_static_fields_and_physical_unit_metric

This test aims to verify that validation and test use unscaled conditioning.

- **Test ID:** SR13
- **Given:** Histories [4,6], targets [8,13], saved scale 2 and static 5.
- **When:** Validate or test a model adding static 5 at each normalized forecast step.
- **Expect:** Predictions in physical units are [16,26], giving relative L2 exactly 1.
- **Why:** Held-out evaluation must reuse train scales without scaling geometry or refitting.

### StaticTrainingTests.test_training_accepts_static_fields_without_normalization

This test aims to verify that RolloutTraining conditions unnormalized batches.

- **Test ID:** SR14
- **Given:** Histories [4,6], static 5 and targets [11,16], with scaling disabled.
- **When:** Train a model adding static 5 at each step.
- **Expect:** The unchanged inputs produce zero loss.
- **Why:** Static conditioning must not depend on a particular normalization setting.

### StaticTrainingTests.test_training_rejects_invalid_batch_length

This test aims to verify that RolloutTraining rejects ambiguous batch arity.

- **Test ID:** SR15
- **Given:** A batch containing one or four tensors.
- **When:** Train one step.
- **Expect:** ValueError requires context, targets and optional static_fields.
- **Why:** An extra field must not be ignored or mistaken for model conditioning.

## test_well_baseline.py

### WellBaselineSourceTests.test_dynamic_and_static_trajectory_share_one_native_read

This test aims to verify that SourceCase reads pressure and mask together.

- **Test ID:** WB01
- **Given:** Two pressure channels, a boolean mask and NaNs at its false cell.
- **When:** Read test trajectory one while observing native collection reads.
- **Expect:** One read yields five finite pressure frames, one float mask and values [1038,-2076].
- **Why:** Conditioning should not double HDF5 reads or leak nonfinite values to training.

### WellBaselineSourceTests.test_training_scales_exclude_static_and_heldout_values

This test aims to verify that normalization fits only dynamic training channels.

- **Test ID:** WB02
- **Given:** Train pressure extrema 38 and 76, a binary mask and held-out extrema above 1000.
- **When:** Fit the explicit training dataset while observing collection reads.
- **Expect:** Exactly two train identities are read and the scale is [38,76].
- **Why:** Geometry adds an input channel without adding a target scale or held-out leakage.

### WellBaselineSourceTests.test_replay_rejects_changed_nonfinite_policy_before_read

This test aims to verify that Well replay preserves its nonfinite value policy.

- **Test ID:** WB03
- **Given:** A saved nan_to_num case and an otherwise identical source using error policy.
- **When:** Replay while the native reader deliberately fails if invoked.
- **Expect:** The saved source declaration mismatch raises before any trajectory read.
- **Why:** Reinterpreting native NaNs would silently change the scientific training data.

### WellBaselineSourceTests.test_replay_rejects_changed_static_selection_before_read

This test aims to verify that Well replay preserves selected conditioning fields.

- **Test ID:** WB04
- **Given:** A saved pressure-and-mask task and a task dropping the mask.
- **When:** Replay while the native reader deliberately fails if invoked.
- **Expect:** The saved task declaration mismatch raises before any trajectory read.
- **Why:** Removing geometry changes model input meaning even with unchanged role identities.

### WellBaselineSourceTests.test_runner_prediction_conditions_every_step_in_physical_units

This test aims to verify that runner prediction passes unchanged static masks.

- **Test ID:** WB05
- **Given:** Two pressure channels, history two, mask and dynamic scales [2,4].
- **When:** Predict three frames with a model adding the mask each normalized step.
- **Expect:** Physical channels increase by mask times [2,4] at every step.
- **Why:** Inspection plots must use the same conditioning and denormalization as training.

### WellBaselineSourceTests.test_evaluation_prediction_conditions_every_step_in_physical_units

This test aims to verify that evaluation prediction passes unchanged static masks.

- **Test ID:** WB06
- **Given:** A real adapted HDF5 trajectory and dynamic scales [2,4].
- **When:** Evaluate a model adding its mask to both latest normalized pressure channels.
- **Expect:** Predictions follow the analytic physical recurrence and references stay unchanged.
- **Why:** Saved-run evaluation must preserve conditioning outside the Lightning worker.

### WellBaselineSourceTests.test_model_comparison_conditions_and_denormalizes_before_metrics

This test aims to verify that comparison metrics use conditioned physical predictions.

- **Test ID:** WB07
- **Given:** One real test trajectory and a deterministic pressure-plus-mask predictor.
- **When:** Evaluate comparison statistics using dynamic scales [2,4].
- **Expect:** Per-step L2 errors and final mean square equal independent NumPy calculations.
- **Why:** Comparison aggregation must not omit static inputs or evaluate normalized units.

### WellBaselineSourceTests.test_loaded_layout_rejects_surplus_fno_input_channels

This test aims to verify that model construction enforces exact static channel count.

- **Test ID:** WB14
- **Given:** A configuration declaring six FNO inputs for history2*pressure2 plus one mask.
- **When:** Parse the declaration, then construct its model against the loaded native layout.
- **Expect:** Parsing succeeds but construction requires exactly five actual input channels.
- **Why:** A static field can have multiple components, so exact counts require inspected layout.

### WellBaselineSourceTests.test_non_fno_config_records_static_inputs

This test aims to verify that experiment configuration records shearlet conditioning.

- **Test ID:** WB15
- **Given:** SNO or LSNO configured for a 2-by-3 pressure grid and one static mask channel.
- **When:** Parse the experiment without reading data or constructing a model.
- **Expect:** The resolved declaration preserves one static channel and the rectangular grid.
- **Why:** Conditioning must remain distinct from the two predicted dynamic pressure channels.

### WellBaselineCampaignTests.test_real_fno_fit_and_test_complete_with_masked_native_nans

This test aims to verify that a real conditioned Well FNO campaign completes.

- **Test ID:** WB08
- **Given:** Official HDF5 roles with bool masks, masked NaNs and three forecast targets.
- **When:** Run one actual CPU FNO epoch and the separate test worker.
- **Expect:** A checkpoint, completed status and finite full-grid test error are saved.
- **Why:** Static/nonfinite integration must work beyond isolated adapters and mock models.

### WellBaselineCampaignTests.test_saved_architecture_identifies_conditioning_and_boundary_policy

This test aims to verify that the campaign records its baseline model input contract.

- **Test ID:** WB09
- **Given:** History two, two pressure targets and one static mask channel.
- **When:** Read architecture.json from the completed FNO campaign.
- **Expect:** Five input channels, two outputs and model-default/full-grid boundary policy.
- **Why:** Geometry conditioning must be reproducible without suggesting physical enforcement.

### WellBaselineCampaignTests.test_saved_source_snapshot_and_scales_preserve_conditioning_policy

This test aims to verify that the campaign saves exact source handling and training scales.

- **Test ID:** WB10
- **Given:** Explicit mask selection, nan_to_num policy and training pressure extrema [38,76].
- **When:** Read data.json and normalization.json from the actual run.
- **Expect:** Both policies and mask layout are recorded while scale contains only [38,76].
- **Why:** Workers and resume must replay the same source interpretation and train-only statistics.

### WellBaselineCampaignTests.test_campaign_plots_dynamic_fields_for_official_role_records

This test aims to verify that conditioned campaign plotting preserves official records.

- **Test ID:** WB11
- **Given:** A completed pressure-and-mask campaign with one inspected trajectory per role.
- **When:** Inspect train/validation images and the test comparison artifacts.
- **Expect:** Each role uses its first official identity and both pressure channel images exist.
- **Why:** Static geometry conditions forecasts without becoming an additional prediction image.

### WellBaselineCampaignTests.test_completed_campaign_resume_never_refits

This test aims to verify that conditioned campaign resume reuses saved scales and model.

- **Test ID:** WB12
- **Given:** A completed real FNO campaign with saved mask and nonfinite policies.
- **When:** Resume while worker launches and scale fitting deliberately fail if invoked.
- **Expect:** Resume succeeds and saved data, normalization and architecture bytes stay identical.
- **Why:** Replotting or continuing a completed experiment must not refit train statistics.

### WellBaselineCampaignTests.test_campaign_keeps_native_nan_and_mask_bytes_unchanged

This test aims to verify that baseline source conversion never rewrites raw HDF5.

- **Test ID:** WB13
- **Given:** Exact source file bytes captured before conditioned training and plotting.
- **When:** Compare the collection after the complete campaign.
- **Expect:** Every native file remains byte-identical, including its NaNs and boolean mask.
- **Why:** Runtime sanitization must be an explicit interpretation, not a destructive data edit.


## test_trajectory_normalization.py

LN01–LN30 cover training-only membership, sequential channel fitting, bounded array lifetime, physical layout validation, native Well integration and eager reduction compatibility.

### TrajectoryNormalizationTests.test_channel_extrema_include_history_and_targets_across_records

This test aims to verify that fit_trajectory_max_abs reduces all selected observations.

- **Test ID:** LN01
- **Given:** Channel u reaches minus nine in the second history and v reaches minus eight in the first target.
- **When:** Fit the two training records.
- **Expect:** The ordered float32 CPU scales are nine and eight.
- **Why:** Both initial histories and forecast targets contribute to per-channel training statistics.

### TrajectoryNormalizationTests.test_training_is_read_once_in_declared_order

This test aims to verify that fit_trajectory_max_abs performs exactly one training pass.

- **Test ID:** LN02
- **Given:** Two training records and held-out readers configured to fail if accessed.
- **When:** Fit the training dataset.
- **Expect:** Only train-a and then train-b are read, once each.
- **Why:** Repeated disk reads waste preparation time and held-out reads risk information leakage.

### TrajectoryNormalizationTests.test_adapted_arrays_are_released_before_the_next_read

This test aims to verify that fit_trajectory_max_abs retains no completed trajectory arrays.

- **Test ID:** LN03
- **Given:** Weak references to every actual adapted values array and a callback before each source read.
- **When:** Fit both training records and inspect the weak references between reads and afterward.
- **Expect:** Every previously reduced array is already released before the next read.
- **Why:** Streaming statistics must not accumulate trajectories or overlap consecutive adapted arrays.

### TrajectoryNormalizationTests.test_channel_may_be_zero_in_individual_records

This test aims to verify that fit_trajectory_max_abs allows locally zero channels.

- **Test ID:** LN04
- **Given:** The first record has only u equal to two and the second only v equal to minus five.
- **When:** Fit both records.
- **Expect:** The scales are two and five without an early zero-channel failure.
- **Why:** A channel needs nonzero support somewhere in training, not in every trajectory.

### TrajectoryNormalizationTests.test_globally_zero_channel_is_rejected_after_full_pass

This test aims to verify that fit_trajectory_max_abs rejects an unusable global divisor.

- **Test ID:** LN05
- **Given:** Channel v remains zero in both training records while u is nonzero.
- **When:** Fit the complete training dataset.
- **Expect:** Both records are read before a nonzero-scale ValueError is raised.
- **Why:** Zero-channel validation must use the complete role rather than a partial prefix.

### TrajectoryNormalizationTests.test_only_requested_fields_and_frame_prefix_contribute

This test aims to verify that fit_trajectory_max_abs follows the forecast selection.

- **Test ID:** LN06
- **Given:** Selected state frames peak at three and eight, a fourth frame at thousands, and an unselected field at a million.
- **When:** Fit a task requesting state and the first three frames only.
- **Expect:** The scales remain three and eight in requested component order.
- **Why:** Values outside the experiment's field and frame selection must not change its normalization.

### TrajectoryNormalizationTests.test_streaming_scale_equals_eager_scale

This test aims to verify that lazy and eager normalization share the same numerical rule.

- **Test ID:** LN07
- **Given:** The same two-channel training records adapted eagerly and through an on-demand dataset.
- **When:** Fit both representations.
- **Expect:** Their scale tensors are exactly equal.
- **Why:** Generated-data and external-data experiments must use comparable maximum-absolute scaling.

### TrajectoryNormalizationTests.test_heldout_values_use_the_fixed_training_scale

This test aims to verify that normalize reuses lazy training scales for held-out data.

- **Test ID:** LN08
- **Given:** Training scales nine and eight, validation values ten times larger, and test values twenty times larger.
- **When:** Normalize and denormalize each held-out tensor with the fitted scales.
- **Expect:** Held-out magnitudes can exceed one, physical values are restored, and fitting performs no further reads.
- **Why:** Evaluation must preserve training-only statistics without clipping or refitting on held-out values.

### TrajectoryNormalizationTests.test_heldout_membership_is_rejected_before_io

This test aims to verify that fit_trajectory_max_abs refuses held-out references before reading data.

- **Test ID:** LN09
- **Given:** Datasets containing validation, test, or training plus a held-out record.
- **When:** Fit them against the authoritative training membership.
- **Expect:** Every attempt raises ValueError and the reader receives no calls.
- **Why:** A caller must not fit held-out observations merely by passing them under a training argument.

### TrajectoryNormalizationTests.test_training_reference_order_is_authoritative

This test aims to verify that fit_trajectory_max_abs requires saved training reference order.

- **Test ID:** LN10
- **Given:** Both training records in reversed order.
- **When:** Fit against the original ordered membership.
- **Expect:** A membership ValueError occurs before any reader call.
- **Why:** Fitting must replay the declared source sequence instead of silently accepting a different assignment.

### TrajectoryNormalizationTests.test_training_group_identity_must_match_membership

This test aims to verify that fit_trajectory_max_abs compares complete training identities.

- **Test ID:** LN11
- **Given:** The expected record IDs with a changed group identity for train-a.
- **When:** Fit against the authoritative membership.
- **Expect:** A membership ValueError occurs without reading a source record.
- **Why:** Record names alone cannot establish that the supplied scientific grouping is unchanged.

### TrajectoryNormalizationTests.test_omitted_training_records_are_rejected_before_io

This test aims to verify that fit_trajectory_max_abs requires complete training membership.

- **Test ID:** LN12
- **Given:** Only the first of two assigned training records.
- **When:** Fit against the full authoritative membership.
- **Expect:** A membership ValueError occurs before data is read.
- **Why:** Fitting a silent subset can underestimate scales and misrepresent preparation provenance.

### TrajectoryNormalizationTests.test_training_requires_a_trajectory_dataset

This test aims to verify that fit_trajectory_max_abs rejects undeclared array collections.

- **Test ID:** LN13
- **Given:** A plain list instead of a dataset carrying training references.
- **When:** Request membership-bound fitting.
- **Expect:** TypeError identifies the required TrajectoryDataset.
- **Why:** Array collections cannot establish the identity contract needed by the lazy fitting API.

### TrajectoryNormalizationTests.test_membership_requires_a_validated_fold

This test aims to verify that fit_trajectory_max_abs requires validated role membership.

- **Test ID:** LN14
- **Given:** A real training dataset and a dictionary in place of FoldMembership.
- **When:** Fit channel scales.
- **Expect:** TypeError identifies FoldMembership before any read occurs.
- **Why:** Training isolation relies on the split object's disjoint and nonempty role validation.

### TrajectoryNormalizationTests.test_layout_requires_an_explicit_trajectory_layout

This test aims to verify that fit_trajectory_max_abs requires declared channel semantics.

- **Test ID:** LN15
- **Given:** A training dataset with no explicit TrajectoryLayout.
- **When:** Fit using layout None.
- **Expect:** TypeError identifies TrajectoryLayout before any read occurs.
- **Why:** Channel scales must be tied to an explicit schema rather than an implicitly sampled record.

### TrajectoryNormalizationTests.test_later_record_shape_must_match_layout

This test aims to verify that fit_trajectory_max_abs checks every record's tensor shape.

- **Test ID:** LN16
- **Given:** A correctly shaped first record and a second record with two x coordinates instead of one.
- **When:** Fit both training records.
- **Expect:** ValueError names train-b and the layout mismatch.
- **Why:** A reference record alone cannot establish that all reduced observations share a batch schema.

### TrajectoryNormalizationTests.test_later_component_order_must_match_layout

This test aims to verify that fit_trajectory_max_abs rejects reordered channel meaning.

- **Test ID:** LN17
- **Given:** Equal tensor shapes but the second record declares components v then u.
- **When:** Fit scales declared for u then v.
- **Expect:** ValueError names train-b and the layout mismatch.
- **Why:** Positionally combining different physical components would silently corrupt their scales.

### TrajectoryNormalizationTests.test_later_field_units_must_match_layout

This test aims to verify that fit_trajectory_max_abs rejects incompatible value units.

- **Test ID:** LN18
- **Given:** Matching component names but train-b declares kPa instead of Pa.
- **When:** Fit against the Pa layout.
- **Expect:** ValueError names train-b and the layout mismatch.
- **Why:** Numerical extrema cannot be combined across declared physical units without an explicit conversion.

### TrajectoryNormalizationTests.test_later_coordinate_units_must_match_layout

This test aims to verify that fit_trajectory_max_abs rejects incompatible coordinate units.

- **Test ID:** LN19
- **Given:** The second training record declares milliseconds where the layout declares seconds.
- **When:** Fit channel scales.
- **Expect:** ValueError names train-b and the layout mismatch.
- **Why:** Normalization should preserve the shared physical schema used by downstream batching.

### TrajectoryNormalizationTests.test_physical_coordinates_and_times_can_vary

This test aims to verify that fit_trajectory_max_abs does not require identical sample grids.

- **Test ID:** LN20
- **Given:** Equal shapes and units but different physical timestamps and translated x coordinates.
- **When:** Fit the two training trajectories.
- **Expect:** Channel scales are computed normally as three and five.
- **Why:** Batch layout agreement does not imply equal physical coordinates between trajectories.

### TrajectoryNormalizationTests.test_reader_failure_propagates_unchanged

This test aims to verify that fit_trajectory_max_abs propagates source failures.

- **Test ID:** LN21
- **Given:** A reader that raises a specific RuntimeError on train-b after train-a succeeds.
- **When:** Fit the training role.
- **Expect:** The same exception object reaches the caller and no partial scale is returned.
- **Why:** Corrupt or unavailable data must not silently produce an incomplete training statistic.

### TrajectoryNormalizationTests.test_reader_index_error_is_not_iteration_exhaustion

This test aims to verify that fit_trajectory_max_abs preserves reader IndexError failures.

- **Test ID:** LN22
- **Given:** The second declared training record raises IndexError within its reader.
- **When:** Fit the dataset.
- **Expect:** The original IndexError propagates instead of returning first-record statistics.
- **Why:** Source indexing errors must not be mistaken for the end of a dataset.

### TrajectoryNormalizationTests.test_scale_stays_on_cpu_under_a_non_cpu_default

This test aims to verify that fit_trajectory_max_abs explicitly places statistics on CPU.

- **Test ID:** LN23
- **Given:** CPU source arrays while Torch's default allocation device is meta.
- **When:** Fit the dataset inside that device context.
- **Expect:** The resulting real CPU tensor still contains nine and eight.
- **Why:** Source preparation must not inherit a training device default or require accelerator allocation.

### TrajectoryNormalizationTests.test_native_official_membership_controls_well_scales

This test aims to verify that native Well train membership alone controls fitted scales.

- **Test ID:** LN24
- **Given:** Native train files peak at nine while valid and test files peak at ninety and one hundred eighty.
- **When:** Index official roles, fit only train, and apply its scale to separately loaded held-out trajectories.
- **Expect:** The scale is nine, reads during fitting match official train exactly, and held-out peaks normalize to ten and twenty.
- **Why:** External-source integration must preserve official split isolation through actual HDF5 loading and adaptation.

### EagerReductionCompatibilityTests.test_eager_fit_preserves_float64_precision

This test aims to verify that fit_max_abs preserves double-precision input scales.

- **Test ID:** LN25
- **Given:** Float64 channel values one plus two to the minus forty and minus eight.
- **When:** Fit eager channel scales.
- **Expect:** The float64 result preserves the sub-float32 increment exactly.
- **Why:** Sharing the streaming reduction must not narrow existing generated-data statistics.

### EagerReductionCompatibilityTests.test_eager_fit_accepts_noncontiguous_channel_last_tensors

This test aims to verify that fit_max_abs correctly reduces noncontiguous eager tensors.

- **Test ID:** LN26
- **Given:** Two channels with signed extrema minus nine and eight in a tensor with transposed spatial axes.
- **When:** Fit its channel scales.
- **Expect:** The result remains nine and eight without depending on contiguous spatial storage.
- **Why:** Existing eager callers can pass channel-last views whose flattening requires a copy.

### EagerReductionCompatibilityTests.test_eager_fit_does_not_retain_an_autograd_graph

This test aims to verify that fit_max_abs detaches training statistics from autograd.

- **Test ID:** LN27
- **Given:** A gradient-tracked training tensor with channel values minus three and eight.
- **When:** Fit eager scales.
- **Expect:** Correct scales have no gradient requirement or gradient function and the input remains unchanged.
- **Why:** Dataset statistics must not keep a training graph alive or change source ownership.

### TrajectoryNormalizationTests.test_fitting_shares_the_adapter_values_with_torch

This test aims to verify that fit_trajectory_max_abs avoids an extra NumPy-to-Torch array copy.

- **Test ID:** LN28
- **Given:** Captured actual adapter output arrays and a wrapper around Torch's NumPy conversion.
- **When:** Fit the dataset and observe each conversion's operand and storage pointer.
- **Expect:** Torch receives the original adapter array and shares its data address for each record.
- **Why:** Eliminating a full trajectory copy reduces fitting memory and preparation overhead.

### TrajectoryNormalizationTests.test_fitted_scale_is_independent_of_unchanged_trajectory_storage

This test aims to verify that fit_trajectory_max_abs owns its output storage.

- **Test ID:** LN29
- **Given:** Captured adapter arrays and snapshots taken before fitting reduces them.
- **When:** Fit scales and then overwrite the returned scale tensor.
- **Expect:** Every adapted array remains equal to its original snapshot throughout.
- **Why:** Fitting and subsequent use of the scale must not modify physical trajectories.

### EagerReductionCompatibilityTests.test_eager_extrema_reject_both_signs_of_infinity

This test aims to verify that fit_max_abs rejects infinite signed extrema.

- **Test ID:** LN30
- **Given:** Otherwise finite two-channel tensors with either positive or negative infinity.
- **When:** Fit the eager channel scales.
- **Expect:** A finite-value ValueError is raised for either sign.
- **Why:** Checking reduced extrema must retain the full finite-input contract.

## test_lazy_batches.py

### LayoutTests.test_layout_copies_ordered_declarations

This test aims to verify that TrajectoryLayout snapshots caller declarations.

- **Test ID:** LB01
- **Given:** Mutable shape, channel and coordinate-unit lists describing one scalar.
- **When:** Construct a layout and then change those lists.
- **Expect:** The layout retains the original tuples and cannot be reassigned.
- **Why:** Worker schemas must not change through external container mutation.

### LayoutTests.test_layout_requires_four_positive_python_integer_dimensions

This test aims to verify that TrajectoryLayout validates tensor dimensions.

- **Test ID:** LB02
- **Given:** Wrong-rank, zero, negative, boolean, float and NumPy-integer shapes.
- **When:** Construct layouts from those declarations.
- **Expect:** Each raises TypeError or ValueError before any data loading.
- **Why:** Explicit tensor sizes must leave a history and at least one target frame.

### LayoutTests.test_layout_channel_count_matches_tensor_width

This test aims to verify that TrajectoryLayout accounts for every tensor channel.

- **Test ID:** LB03
- **Given:** Shape declares two channels but metadata describes only one.
- **When:** Construct the layout.
- **Expect:** ValueError rejects the incomplete channel declaration.
- **Why:** Unlabelled output channels can silently mix scientific variables.

### LayoutTests.test_layout_rejects_duplicate_channel_identity

This test aims to verify that TrajectoryLayout requires distinct channel identities.

- **Test ID:** LB04
- **Given:** Two channels share field and component but declare different units.
- **When:** Construct a two-channel layout.
- **Expect:** ValueError rejects duplicate scientific channel identity.
- **Why:** Units cannot make repeated copies of a field component distinct variables.

### LayoutTests.test_layout_validates_channel_names_and_units

This test aims to verify that TrajectoryLayout rejects malformed channel metadata.

- **Test ID:** LB05
- **Given:** Non-Channel objects or channels with blank or non-string names and units.
- **When:** Construct one-channel layouts.
- **Expect:** TypeError or ValueError rejects each malformed declaration.
- **Why:** A fixed schema must carry usable field names and honest units.

### LayoutTests.test_layout_requires_three_valid_coordinate_units

This test aims to verify that TrajectoryLayout validates physical coordinate units.

- **Test ID:** LB06
- **Given:** Two units, blank units or a non-string unit.
- **When:** Construct a layout with each coordinate declaration.
- **Expect:** TypeError or ValueError rejects it, while three unknown units are allowed.
- **Why:** Time and both spatial axes need explicit known or unknown unit metadata.

### LayoutTests.test_from_trajectory_extracts_metadata_without_scanning_values

This test aims to verify that TrajectoryLayout.from_trajectory only extracts metadata.

- **Test ID:** LB07
- **Given:** An adapted trajectory whose array scan dependency deliberately raises.
- **When:** Derive its layout with numpy.isfinite disabled.
- **Expect:** Shape, channels and coordinate units match the explicit declaration.
- **Why:** Reading a reference trajectory once must not trigger another full-array validation.

### LayoutTests.test_from_trajectory_requires_float32_four_dimensional_values

This test aims to verify that TrajectoryLayout.from_trajectory validates array representation.

- **Test ID:** LB08
- **Given:** Trajectories altered to contain float64, rank-three or non-array values.
- **When:** Extract their layouts.
- **Expect:** TypeError or ValueError rejects each representation.
- **Why:** Batching must not hide a dtype conversion or guess missing axes.

### LazyBatchTests.test_construction_reads_no_records

This test aims to verify that make_trajectory_loaders does not infer layouts by reading.

- **Test ID:** LB09
- **Given:** Three explicit role datasets with a reader recording every call.
- **When:** Build loaders and inspect their lengths and sampler indices.
- **Expect:** No reader call occurs and all declared samples remain present.
- **Why:** A large external collection must not be materialized during loader setup.

### LazyBatchTests.test_each_sample_reads_once_and_splits_exact_frames

This test aims to verify that lazy batches read one record for each requested sample.

- **Test ID:** LB10
- **Given:** Validation records four and five encode record, time and spatial indices.
- **When:** Read one batch with two history frames and three total frames.
- **Expect:** Two reads produce exact independent context and target tensors.
- **Why:** Context and targets must share one record read and preserve every selected value.

### LazyBatchTests.test_single_sample_tensor_views_share_adapted_array_storage

This test aims to verify that lazy batch samples avoid a second trajectory copy.

- **Test ID:** LB11
- **Given:** A loader dataset and the actual trajectory returned by adapt_record.
- **When:** Fetch one sample before DataLoader collation while retaining that trajectory.
- **Expect:** Both tensors share its values array's storage with the correct target offset.
- **Why:** Conversion should reuse the adapter's float32 allocation on the hot path.

### LazyBatchTests.test_repeated_access_rereads_without_a_hidden_cache

This test aims to verify that lazy batches do not cache adapted trajectories.

- **Test ID:** LB12
- **Given:** A validation dataset backed by a call-recording reader.
- **When:** Fetch the same sample twice.
- **Expect:** The same record ID is read twice and distinct tensor storage is returned.
- **Why:** An implicit epoch cache would make memory grow with the entire collection.

### LazyBatchTests.test_partial_batches_preserve_all_role_members

This test aims to verify that lazy loaders preserve partial batches and role membership.

- **Test ID:** LB13
- **Given:** Roles have four, three and two records with batch size three.
- **When:** Iterate every loader.
- **Expect:** Train visits zero through three once and evaluation keeps its original order.
- **Why:** Native official split sizes must not be balanced, padded or truncated.

### LazyBatchTests.test_cross_role_record_overlap_fails_before_reads

This test aims to verify that lazy loader setup rejects shared records across roles.

- **Test ID:** LB14
- **Given:** Validation includes a training record reference.
- **When:** Construct loaders.
- **Expect:** ValueError names overlapping records and the reader remains unused.
- **Why:** On-demand access must not postpone split-leakage checks until training.

### LazyBatchTests.test_cross_role_group_overlap_fails_before_reads

This test aims to verify that lazy loader setup rejects related groups across roles.

- **Test ID:** LB15
- **Given:** Distinct training and validation records share group-zero.
- **When:** Construct loaders.
- **Expect:** ValueError identifies group overlap before calling the reader.
- **Why:** Distinct file or record identities do not establish scientific independence.

### LazyBatchTests.test_related_records_within_one_role_remain_allowed

This test aims to verify that lazy loaders permit a group to contain multiple records.

- **Test ID:** LB16
- **Given:** Two training references share one group but no evaluation group overlaps.
- **When:** Build loaders and visit training.
- **Expect:** Every training record appears once without a group-uniqueness restriction.
- **Why:** Related fragments are safe when their scientific group stays within one role.

### LazyBatchTests.test_roles_require_the_same_forecast_task

This test aims to verify that lazy loaders reject inconsistent role tasks.

- **Test ID:** LB17
- **Given:** Validation has history two while other roles have history one.
- **When:** Construct loaders.
- **Expect:** ValueError rejects differing tasks before any record reads.
- **Why:** All roles of an experiment must evaluate the same forecast problem.

### LazyBatchTests.test_layout_frame_count_matches_the_forecast_task

This test aims to verify that lazy loaders require the declared task frame count.

- **Test ID:** LB18
- **Given:** The task selects three frames but layout declares four.
- **When:** Construct loaders.
- **Expect:** ValueError rejects the declaration before any read.
- **Why:** The tensor contract must not silently override configured frame selection.

### LazyBatchTests.test_layout_field_groups_follow_task_order

This test aims to verify that lazy loaders require ordered contiguous field channels.

- **Test ID:** LB19
- **Given:** A task selects fields a,b while layouts declare b,a or a,b,a channels.
- **When:** Construct loaders for each declaration.
- **Expect:** ValueError rejects each layout before reading records.
- **Why:** Component packing must follow complete selected fields in their configured order.

### LazyBatchTests.test_each_role_rejects_mismatched_shape_on_access

This test aims to verify that every lazy role validates each accessed tensor shape.

- **Test ID:** LB20
- **Given:** Each role in turn has a second record with a different spatial width.
- **When:** Read its valid first sample followed by its mismatched second sample.
- **Expect:** ValueError identifies the offending record before returning that sample.
- **Why:** A schema check cannot be limited to the first batch or the training role.

### LazyBatchTests.test_channel_semantics_are_checked_across_separate_batches

This test aims to verify that lazy batches enforce semantic channel identity.

- **Test ID:** LB21
- **Given:** Equal-sized vector records reverse x,y component order after the first sample.
- **When:** Iterate validation with batch size one and a declared x,y layout.
- **Expect:** The first batch succeeds and the second raises an error naming record-five.
- **Why:** Identical tensor shapes do not prevent components being silently interchanged.

### LazyBatchTests.test_channel_units_are_checked_on_every_access

This test aims to verify that lazy batches reject an unexpected physical field unit.

- **Test ID:** LB22
- **Given:** A later validation scalar declares kPa while layout declares Pa.
- **When:** Read validation samples in separate batches.
- **Expect:** The second batch raises ValueError naming record-five.
- **Why:** Equal channel names must not allow values expressed in incompatible units.

### LazyBatchTests.test_coordinate_units_are_checked_on_every_access

This test aims to verify that lazy batches reject unexpected coordinate units.

- **Test ID:** LB23
- **Given:** A later validation record uses milliseconds where the layout declares seconds.
- **When:** Read validation samples in separate batches.
- **Expect:** The second batch raises ValueError naming record-five.
- **Why:** Variable observation times remain meaningful only when their units are preserved.

### LazyBatchTests.test_physical_coordinate_values_may_vary_between_records

This test aims to verify that lazy loaders allow sample-specific physical coordinates.

- **Test ID:** LB24
- **Given:** Equal tensor sizes and units but different uneven times and spatial coordinates.
- **When:** Batch the validation records together.
- **Expect:** Both records retain exact stored values without rejection or interpolation.
- **Why:** Helmholtz and other external trajectories need not share one global time cadence.

### LazyBatchTests.test_reader_failure_propagates_from_the_requested_sample

This test aims to verify that lazy loaders preserve source read failures.

- **Test ID:** LB25
- **Given:** The second validation reader call deliberately raises a distinctive I/O error.
- **When:** Consume two separate validation batches.
- **Expect:** The first succeeds and the original failure propagates on the second.
- **Why:** Corrupt external records must not be skipped or replaced with cached samples.

### LazyBatchTests.test_distributed_ranks_cover_each_role_without_padding

This test aims to verify that lazy distributed samplers partition complete roles.

- **Test ID:** LB26
- **Given:** Eight train and four records per evaluation role distributed over two ranks.
- **When:** Read both ranks with per-rank batch size three.
- **Expect:** Disjoint rank samples cover every role once, including partial batches.
- **Why:** Distributed training must not duplicate official records to pad a sampler.

### LazyBatchTests.test_nondivisible_distributed_setup_preserves_membership_without_reads

This test aims to verify that lazy distributed setup pads execution using metadata.

- **Test ID:** LB27
- **Given:** Each role in turn has three records while the world size is two.
- **When:** Construct loaders.
- **Expect:** Each original role size is retained and no records are read during setup.
- **Why:** Padding changes execution assignments rather than native split membership.

### LazyBatchTests.test_seed_and_epoch_reproduce_lazy_training_order

This test aims to verify that lazy training order follows the shared seed and epoch.

- **Test ID:** LB28
- **Given:** Two independently built loaders with sixteen training records and the same seed.
- **When:** Compare epoch zero, then set epoch one on both loaders.
- **Expect:** Each epoch agrees across loaders, visits every record and changes permutation.
- **Why:** Reproducible shuffling must work independently of read timing and global RNG state.

### LoaderOptionsTests.test_zero_worker_defaults_avoid_worker_only_options

This test aims to verify that lazy zero-worker loaders use valid execution defaults.

- **Test ID:** LB29
- **Given:** Default zero-worker construction.
- **When:** Inspect the public DataLoader configuration and read validation.
- **Expect:** Persistence is false, prefetch is absent and all validation values are returned.
- **Why:** Worker-only options must not break ordinary in-process loading.

### LoaderOptionsTests.test_worker_defaults_enable_bounded_prefetch_and_persistence

This test aims to verify that lazy worker defaults bound prefetched batches.

- **Test ID:** LB30
- **Given:** A picklable reader and two configured workers.
- **When:** Construct loaders without starting iteration.
- **Expect:** Public DataLoader options specify persistence and one prefetched batch per worker.
- **Why:** The training hot path should reuse workers without unbounded trajectory queues.

### LoaderOptionsTests.test_persistent_workers_must_be_boolean_and_require_workers

This test aims to verify that lazy loader persistence has an explicit valid policy.

- **Test ID:** LB31
- **Given:** Nonboolean persistence values or enabled persistence with zero workers.
- **When:** Construct loaders.
- **Expect:** TypeError or ValueError rejects each invalid setting.
- **Why:** Ambiguous truthy settings or impossible persistent workers must fail at setup.

### LoaderOptionsTests.test_prefetch_factor_requires_a_positive_python_integer

This test aims to verify that lazy loaders validate their prefetch bound.

- **Test ID:** LB32
- **Given:** Zero, negative, boolean and fractional prefetch factors.
- **When:** Construct loaders with each value.
- **Expect:** TypeError or ValueError rejects the setting.
- **Why:** Prefetch capacity must have an explicit finite positive batch count.

### LoaderOptionsTests.test_pin_memory_requires_boolean_and_is_forwarded

This test aims to verify that lazy loader pinning is an explicit execution option.

- **Test ID:** LB33
- **Given:** True pinning and several nonboolean alternatives.
- **When:** Construct loaders.
- **Expect:** True reaches all public DataLoader pin_memory options and invalid types fail.
- **Why:** Device-transfer preparation must be configurable without implicit truth coercion.

### LoaderOptionsTests.test_multiprocessing_context_requires_workers_and_available_method

This test aims to verify that lazy loaders validate explicit multiprocessing methods.

- **Test ID:** LB34
- **Given:** A spawn context with zero workers or unavailable and non-string methods.
- **When:** Construct loaders.
- **Expect:** TypeError or ValueError rejects each invalid declaration.
- **Why:** Process startup must not silently substitute another execution method.

### LoaderOptionsTests.test_spawn_rejects_unpicklable_reader_before_reads_or_workers

This test aims to verify that spawn startup diagnoses an unpicklable reader early.

- **Test ID:** LB35
- **Given:** A local closure reader that cannot be pickled by Python multiprocessing.
- **When:** Build lazy loaders with one spawn worker.
- **Expect:** A clear TypeError mentions serialization or pickling without reading records.
- **Why:** Reader ownership limitations should fail before an opaque worker-start exception.

### LoaderOptionsTests.test_batch_size_requires_a_positive_python_integer

This test aims to verify that lazy loaders require a valid per-rank batch size.

- **Test ID:** LB36
- **Given:** Zero, negative, boolean and fractional batch sizes.
- **When:** Construct loaders for each declaration.
- **Expect:** TypeError or ValueError identifies batch_size before reading records.
- **Why:** Samples must be grouped into explicit nonempty batches.

### LoaderOptionsTests.test_worker_count_requires_a_nonnegative_python_integer

This test aims to verify that lazy loaders validate the worker count.

- **Test ID:** LB41
- **Given:** Negative, boolean and fractional worker counts.
- **When:** Construct loaders for each declaration.
- **Expect:** TypeError or ValueError identifies workers before reading records.
- **Why:** Parallel source reads need an explicit valid process count.

### LoaderOptionsTests.test_shuffle_seed_requires_a_nonnegative_python_integer

This test aims to verify that lazy loaders validate their shuffle seed.

- **Test ID:** LB42
- **Given:** Negative, boolean and fractional seeds.
- **When:** Construct loaders for each declaration.
- **Expect:** TypeError or ValueError identifies seed before reading records.
- **Why:** Training order must follow a reproducible explicit integer seed.

### LoaderOptionsTests.test_world_size_requires_a_positive_python_integer

This test aims to verify that lazy loaders validate the distributed world size.

- **Test ID:** LB43
- **Given:** Zero, negative, boolean and fractional world sizes.
- **When:** Construct loaders for each declaration.
- **Expect:** TypeError or ValueError identifies world_size before reading records.
- **Why:** Distributed coverage cannot be defined without a positive replica count.

### LoaderOptionsTests.test_rank_requires_an_integer_inside_the_world

This test aims to verify that lazy loaders validate the distributed rank.

- **Test ID:** LB44
- **Given:** Negative, boolean, fractional and out-of-range ranks for world size one.
- **When:** Construct loaders for each declaration.
- **Expect:** TypeError or ValueError identifies rank before reading records.
- **Why:** Every sampler must correspond to exactly one declared replica.

### LoaderOptionsTests.test_platform_default_spawn_also_checks_reader_serialization

This test aims to verify that lazy loaders respect a spawn platform default.

- **Test ID:** LB45
- **Given:** A local unpicklable reader and a reported default start method of spawn.
- **When:** Construct worker loaders without an explicit multiprocessing context.
- **Expect:** TypeError diagnoses serialization before any reader call.
- **Why:** Omitting the context must not bypass preflight or silently force fork.

### WorkerIntegrationTests.test_spawn_reader_produces_exact_values

This test aims to verify that lazy loading works in a real spawned worker.

- **Test ID:** LB37
- **Given:** A top-level picklable reader and one explicitly spawned worker.
- **When:** Iterate the validation loader with persistence disabled.
- **Expect:** Records four, five and six retain their exact expected order and values.
- **Why:** A successful pickle preflight alone does not establish actual worker interoperability.

### WorkerIntegrationTests.test_fork_reader_supports_unpicklable_generated_mapping

This test aims to verify that fork workers support existing immutable generated records.

- **Test ID:** LB38
- **Given:** A mapping of real Datum records whose immutable metadata is not spawn-picklable.
- **When:** Read validation through an explicitly forked worker.
- **Expect:** All three expected record values are returned in order.
- **Why:** Reader serialization checks must respect the explicitly selected process method.

### WorkerIntegrationTests.test_persistent_workers_reuse_processes_across_epochs

This test aims to verify that lazy persistent workers survive repeated epochs.

- **Test ID:** LB39
- **Given:** Two spawned workers whose readers encode their own process IDs in values.
- **When:** Fully iterate the same validation loader twice using default persistence.
- **Expect:** The same two nonparent process IDs appear in both epochs.
- **Why:** Reusing real readers avoids process startup overhead without timing-based assertions.

### WorkerIntegrationTests.test_official_well_hdf5_roles_reach_lazy_batches

This test aims to verify that native Well membership reaches on-demand batching intact.

- **Test ID:** LB40
- **Given:** Tiny local train, valid and test HDF5 files with distinct role-encoded values.
- **When:** Build role datasets from index_well and iterate their batch loaders.
- **Expect:** Each role contains only its exact native samples and frame values.
- **Why:** Synthetic adapters alone do not exercise the native HDF5 reader and official splits.

### WorkerIntegrationTests.test_fork_workers_read_well_files_on_demand

This test aims to verify that actual fork workers can read native Well trajectories.

- **Test ID:** LB46
- **Given:** Official local HDF5 roles read through their WellCollection callback.
- **When:** Iterate validation using one explicitly forked worker.
- **Expect:** The native validation records ten and eleven arrive in order.
- **Why:** Large HDF5 sources need verified worker I/O, not only synthetic reader support.

## test_trajectories.py

TRJ01–TRJ49 cover shared record packing, per-trajectory scientific metadata and on-demand access through explicit membership.

### AdapterTests.test_scalar_values_follow_named_axes

This test aims to verify that adapt_record packs scalar axes by their names.

- **Test ID:** TRJ01
- **Given:** A rectangular field stored as y,time,x with index-encoded values.
- **When:** Adapt its first three frames.
- **Expect:** Every time,x,y,channel position equals 100*time + 10*x + y.
- **Why:** Independent index values detect accidental axis swaps on rectangles.

### AdapterTests.test_requested_field_and_native_component_order

This test aims to verify that adapt_record preserves field and component order.

- **Test ID:** TRJ02
- **Given:** Velocity stores z then x components before time, and density is scalar.
- **When:** Select velocity followed by density.
- **Expect:** Channels contain velocity-z, velocity-x, density with their declared units.
- **Why:** Packing must not alphabetize, select only one component or lose unknown units.

### AdapterTests.test_uniform_vector_unit_applies_to_each_component

This test aims to verify that adapt_record carries a shared vector unit.

- **Test ID:** TRJ03
- **Given:** A two-component field declares unit m/s and no component-specific units.
- **When:** Adapt the vector field.
- **Expect:** Both output channel descriptions retain m/s.
- **Why:** A known common unit must not become unknown during channel packing.

### AdapterTests.test_unknown_scalar_and_coordinate_units_remain_unknown

This test aims to verify that adapt_record does not invent physical units.

- **Test ID:** TRJ04
- **Given:** A scalar field has no value or coordinate units.
- **When:** Adapt the field.
- **Expect:** Its scalar channel unit and all three coordinate units are None.
- **Why:** Field names and numerical coordinates do not establish physical units.

### AdapterTests.test_coordinates_preserve_physical_values_and_precision

This test aims to verify that adapt_record preserves selected physical coordinates.

- **Test ID:** TRJ05
- **Given:** Uneven float64 times, integer x and descending float32 y coordinates.
- **When:** Adapt three stored frames with declared seconds and meters.
- **Expect:** The exact time prefix, spatial ordering, dtypes and units are retained.
- **Why:** Adapter selection must not invent cadence, shift time or reorder spatial points.

### AdapterTests.test_context_and_targets_use_the_selected_frame_prefix

This test aims to verify that adapt_record separates selected context and targets.

- **Test ID:** TRJ06
- **Given:** Four stored frames with history two and total selected frames three.
- **When:** Adapt the trajectory and inspect context and targets.
- **Expect:** Context starts with values zero and 100, targets contain only frame 200.
- **Why:** History and total frames must not be confused with prediction length.

### AdapterTests.test_output_arrays_own_independent_storage

This test aims to verify that adapt_record owns its packed arrays and coordinates.

- **Test ID:** TRJ07
- **Given:** An immutable source field with float64 scientific values.
- **When:** Adapt it twice and mutate the first result's values and coordinates.
- **Expect:** Output is owned contiguous float32, and source and second result are unchanged.
- **Why:** Consumer transforms must not corrupt scientific records or another dataset read.

### AdapterTests.test_identity_and_original_provenance_are_retained

This test aims to verify that adapt_record retains scientific identity and provenance.

- **Test ID:** TRJ08
- **Given:** A record names a source, group and native valid split with nested provenance.
- **When:** Adapt the selected field.
- **Expect:** The same reference, source ID and immutable provenance mapping remain available.
- **Why:** Data transformations must preserve the evidence used to audit official membership.

### AdapterTests.test_selected_field_metadata_remains_available

This test aims to verify that adapt_record preserves selected field metadata.

- **Test ID:** TRJ09
- **Given:** State declares boundary metadata and an unselected field has unrelated metadata.
- **When:** Adapt state alone.
- **Expect:** Only state's existing immutable metadata appears in field_metadata.
- **Why:** Later boundary work needs the original declarations without retaining source arrays.

### AdapterTests.test_record_argument_requires_a_record

This test aims to verify that adapt_record rejects non-Record inputs.

- **Test ID:** TRJ10
- **Given:** None, a field and a mapping that resembles record data.
- **When:** Pass each value to adapt_record.
- **Expect:** TypeError rejects each input.
- **Why:** Structural guesses bypass Datum's validated scientific record contract.

### AdapterTests.test_task_argument_requires_a_forecast_config

This test aims to verify that adapt_record requires a validated ForecastConfig.

- **Test ID:** TRJ11
- **Given:** None and a mapping with forecast-looking values.
- **When:** Adapt a record with each task.
- **Expect:** TypeError rejects the task before field packing.
- **Why:** Frame and field selection must use the shared validated task declaration.

### AdapterTests.test_missing_selected_field_is_not_ignored

This test aims to verify that adapt_record rejects absent selected fields.

- **Test ID:** TRJ12
- **Given:** A record contains state but the task also requests pressure.
- **When:** Adapt the requested fields.
- **Expect:** ValueError names pressure and the record identity.
- **Why:** Silently dropping a variable changes the model's scientific task.

### AdapterTests.test_static_fields_are_not_repeated_over_time

This test aims to verify that adapt_record rejects selected static fields.

- **Test ID:** TRJ13
- **Given:** A static x,y material field has no evolution axis.
- **When:** Request it as the forecast state.
- **Expect:** ValueError rejects the field.
- **Why:** Repeating a static coefficient as a dynamical variable would invent observations.

### AdapterTests.test_evolution_axis_must_be_named_time

This test aims to verify that adapt_record requires the explicit time evolution axis.

- **Test ID:** TRJ14
- **Given:** A field evolves over an axis declared phase rather than time.
- **When:** Adapt it for forecasting.
- **Expect:** ValueError rejects the unsupported evolution declaration.
- **Why:** An arbitrary ordered coordinate must not silently become physical time.

### AdapterTests.test_missing_spatial_axis_is_not_broadcast

This test aims to verify that adapt_record rejects fields lacking a spatial axis.

- **Test ID:** TRJ15
- **Given:** A time-varying field declares only x or only y spatial variation.
- **When:** Adapt it to a two-dimensional trajectory.
- **Expect:** ValueError rejects both incomplete spatial declarations.
- **Why:** The adapter must not fabricate a missing dimension by broadcasting.

### AdapterTests.test_extra_axis_requires_a_channel_declaration

This test aims to verify that adapt_record rejects unexplained dimensions.

- **Test ID:** TRJ16
- **Given:** A time,x,y field has an undeclared member axis of length two.
- **When:** Adapt the field.
- **Expect:** ValueError rejects the extra axis.
- **Why:** Ensemble members or tensor dimensions cannot be guessed to be output channels.

### AdapterTests.test_channel_axis_cannot_also_be_spatial

This test aims to verify that adapt_record keeps channel and spatial axes distinct.

- **Test ID:** TRJ17
- **Given:** A Datum field labels its x dimension as a two-component channel axis.
- **When:** Adapt the field as a spatial trajectory.
- **Expect:** ValueError rejects the conflicting interpretation.
- **Why:** One dimension cannot simultaneously represent spatial points and field components.

### AdapterTests.test_all_physical_coordinate_vectors_are_required

This test aims to verify that adapt_record requires time, x and y coordinates.

- **Test ID:** TRJ18
- **Given:** A well-shaped field omits one of its physical coordinate vectors.
- **When:** Adapt each incomplete declaration.
- **Expect:** ValueError rejects every missing coordinate.
- **Why:** Array positions alone do not define the physical domain or observation times.

### AdapterTests.test_selected_frame_count_must_be_available

This test aims to verify that adapt_record refuses an insufficient stored trajectory.

- **Test ID:** TRJ19
- **Given:** Four stored frames and a task requesting five.
- **When:** Adapt the record.
- **Expect:** ValueError rejects the unmet frame count.
- **Why:** Truncation must not silently shorten the forecast task.

### AdapterTests.test_selected_fields_require_equal_time_prefixes

This test aims to verify that adapt_record rejects misaligned selected observation times.

- **Test ID:** TRJ20
- **Given:** Two fields have equal shapes but different time values in frame one.
- **When:** Select both fields.
- **Expect:** ValueError rejects their incompatible time prefixes.
- **Why:** Channel stacking must not combine observations from different physical times.

### AdapterTests.test_unselected_time_suffixes_need_not_match

This test aims to verify that adapt_record compares only the selected time prefix.

- **Test ID:** TRJ21
- **Given:** Two fields share three observations but have different later times and lengths.
- **When:** Select exactly the common three frames.
- **Expect:** Both fields pack successfully with the exact common physical times.
- **Why:** Observations outside the declared task must not impose unnecessary alignment rules.

### AdapterTests.test_selected_fields_require_equal_spatial_coordinates

This test aims to verify that adapt_record rejects incompatible spatial grids.

- **Test ID:** TRJ22
- **Given:** Two fields have a different x or y coordinate despite equal array shapes.
- **When:** Pack the fields as channels of one trajectory.
- **Expect:** ValueError rejects each spatial misalignment.
- **Why:** Matching array sizes do not prove that values describe the same physical points.

### AdapterTests.test_selected_fields_require_equal_coordinate_units

This test aims to verify that adapt_record rejects conflicting coordinate units.

- **Test ID:** TRJ23
- **Given:** Equal numerical grids with different known units or a known/unknown pair.
- **When:** Pack the fields together.
- **Expect:** ValueError rejects each incompatible unit declaration.
- **Why:** Equal numbers in seconds and milliseconds need not denote equal physical times.

### AdapterTests.test_float32_overflow_is_rejected

This test aims to verify that adapt_record rejects values overflowing model precision.

- **Test ID:** TRJ24
- **Given:** A finite float64 scientific value larger than float32's finite range.
- **When:** Adapt the selected trajectory to float32.
- **Expect:** ValueError rejects the nonfinite converted value.
- **Why:** A valid source array must not silently become infinite model input.

### AdapterTests.test_unselected_fields_do_not_constrain_the_task

This test aims to verify that adapt_record ignores unselected static and extreme fields.

- **Test ID:** TRJ25
- **Given:** State accompanies a static mask and an unselected float64 field above float32 range.
- **When:** Select state only.
- **Expect:** A one-channel trajectory containing state's original values is returned.
- **Why:** Source records may legitimately retain fields irrelevant to the forecast task.

### DatasetTests.test_construction_and_length_do_not_read_records

This test aims to verify that TrajectoryDataset construction and length are lazy.

- **Test ID:** TRJ26
- **Given:** Two references and a reader deliberately failing if called.
- **When:** Construct the dataset and inspect its length.
- **Expect:** The length is two and the reader has no calls.
- **Why:** Dataset setup must not materialize trajectories before they are requested.

### DatasetTests.test_references_are_snapshotted_and_wrapper_is_frozen

This test aims to verify that TrajectoryDataset owns its reference sequence.

- **Test ID:** TRJ27
- **Given:** A caller-owned reference list and a validated forecast task.
- **When:** Construct the dataset, mutate that list and try replacing its references.
- **Expect:** The stored tuple keeps the original identity and replacement is refused.
- **Why:** External mutation must not silently change the dataset's assigned membership.

### DatasetTests.test_references_require_a_list_or_tuple

This test aims to verify that TrajectoryDataset requires explicit ordered references.

- **Test ID:** TRJ28
- **Given:** A set, iterator, string or mapping instead of a list or tuple.
- **When:** Construct each dataset.
- **Expect:** TypeError rejects each container.
- **Why:** Membership order must be explicit and construction must not consume lazy iterators.

### DatasetTests.test_empty_reference_collection_is_rejected

This test aims to verify that TrajectoryDataset rejects an empty role.

- **Test ID:** TRJ29
- **Given:** No trajectory references.
- **When:** Construct a dataset.
- **Expect:** ValueError rejects the empty collection.
- **Why:** An experiment role needs observations and must not silently yield no batches.

### DatasetTests.test_references_require_record_refs

This test aims to verify that TrajectoryDataset validates every reference entry.

- **Test ID:** TRJ30
- **Given:** A valid reference followed by an ID string or Record object.
- **When:** Construct the dataset.
- **Expect:** TypeError rejects the unsupported entry without invoking the reader.
- **Why:** Group identity must remain available before any scientific data are loaded.

### DatasetTests.test_duplicate_record_ids_are_rejected

This test aims to verify that TrajectoryDataset rejects repeated record identities.

- **Test ID:** TRJ31
- **Given:** The same record ID appears twice with equal or different group IDs.
- **When:** Construct the dataset.
- **Expect:** ValueError rejects both duplicate-ID collections.
- **Why:** Multiplicity must not silently overweight one scientific record.

### DatasetTests.test_distinct_records_may_share_a_group

This test aims to verify that TrajectoryDataset permits related records within one role.

- **Test ID:** TRJ32
- **Given:** Two distinct record IDs share their declared scientific group.
- **When:** Construct the dataset.
- **Expect:** Both references remain present in their supplied order.
- **Why:** Group separation applies across roles, not to relatives inside one role.

### DatasetTests.test_reader_must_be_callable

This test aims to verify that TrajectoryDataset requires a callable record reader.

- **Test ID:** TRJ33
- **Given:** None or a record catalog mapping in the reader position.
- **When:** Construct each dataset.
- **Expect:** TypeError rejects the reader.
- **Why:** On-demand reads require an explicit callable contract rather than inferred lookup.

### DatasetTests.test_dataset_task_must_be_a_forecast_config

This test aims to verify that TrajectoryDataset validates its forecast declaration.

- **Test ID:** TRJ34
- **Given:** A valid reader and references but a mapping or None as task.
- **When:** Construct each dataset.
- **Expect:** TypeError rejects the task without a record read.
- **Why:** Invalid task configuration should fail before lazy access begins.

### DatasetTests.test_indices_require_python_integers

This test aims to verify that TrajectoryDataset rejects unsupported index types.

- **Test ID:** TRJ35
- **Given:** Boolean, NumPy integer, floating-point, string and slice indices.
- **When:** Index a one-record dataset with each value.
- **Expect:** TypeError occurs before invoking the reader.
- **Why:** Index coercion and implicit slicing could hide unintended reads or membership changes.

### DatasetTests.test_bounds_are_checked_before_reading

This test aims to verify that TrajectoryDataset checks bounds before record I/O.

- **Test ID:** TRJ36
- **Given:** A two-record dataset and indices two, minus three and a large positive integer.
- **When:** Request each out-of-range index.
- **Expect:** IndexError occurs with no reader calls.
- **Why:** Invalid positions must not trigger expensive reads or wrap into valid membership.

### DatasetTests.test_negative_index_reads_the_corresponding_identity

This test aims to verify that TrajectoryDataset supports ordinary negative indexing.

- **Test ID:** TRJ37
- **Given:** Two records ordered b then a.
- **When:** Request index minus one and minus two.
- **Expect:** The reader receives a then b exactly once per access.
- **Why:** Negative indexing must follow declared membership order without sorting identities.

### DatasetTests.test_each_access_performs_one_fresh_record_read

This test aims to verify that TrajectoryDataset does not cache loaded trajectories.

- **Test ID:** TRJ38
- **Given:** A reader returns the same identity first with zero then with 1000 at frame zero.
- **When:** Request that position twice.
- **Expect:** Two reader calls occur and each result reflects the corresponding read.
- **Why:** The dataset must keep memory bounded to requested results and expose source read behavior.

### DatasetTests.test_reader_must_return_a_record

This test aims to verify that TrajectoryDataset validates the reader's return type.

- **Test ID:** TRJ39
- **Given:** A reader returns None or a field instead of a Record.
- **When:** Request its dataset position.
- **Expect:** TypeError rejects the result after exactly one read.
- **Why:** Adaptation must not accept unvalidated source results by structural coincidence.

### DatasetTests.test_reader_identity_must_match_record_and_group

This test aims to verify that TrajectoryDataset verifies the complete requested identity.

- **Test ID:** TRJ40
- **Given:** A reader returns the wrong record ID or the wrong group ID.
- **When:** Request record-a/group-a.
- **Expect:** ValueError rejects each mismatched reference before adaptation.
- **Why:** Reading a different scientific identity invalidates the assigned split membership.

### DatasetTests.test_iteration_propagates_reader_index_errors

This test aims to verify that TrajectoryDataset iteration preserves source IndexErrors.

- **Test ID:** TRJ41
- **Given:** The second record reader call raises an IndexError representing malformed source data.
- **When:** Consume the dataset iterator after its first valid trajectory.
- **Expect:** The identical source exception propagates rather than terminating iteration silently.
- **Why:** Python's implicit sequence iteration would otherwise hide an incomplete experiment role.

### DatasetTests.test_different_trajectories_may_have_different_times_and_grids

This test aims to verify that TrajectoryDataset imposes no cross-record grid equality.

- **Test ID:** TRJ42
- **Given:** One record has a two-by-three grid and another a three-by-two grid at different times.
- **When:** Read both trajectories from the same dataset.
- **Expect:** Each keeps its own shape and physical times.
- **Why:** Reader-level variation is valid; any batching compatibility rule belongs to a later layer.

### GeneratedIntegrationTests.test_generated_kfold_preparation_and_replay_remain_usable

This test aims to verify that TrajectoryDataset adapts prepared generated k-fold roles.

- **Test ID:** TRJ43
- **Given:** Six real diffusion trajectories persisted with three cyclic group folds.
- **When:** Replay the preparation and lazily adapt every saved role through its record catalog.
- **Expect:** Identities, scientific values, times and source provenance match the saved records.
- **Why:** The shared adapter must preserve generated experiments alongside external sources.

### GeneratedIntegrationTests.test_generated_holdout_preparation_and_replay_remain_usable

This test aims to verify that TrajectoryDataset adapts prepared generated holdout roles.

- **Test ID:** TRJ44
- **Given:** Six real diffusion trajectories persisted with two fixed-test repeated holdouts.
- **When:** Replay the preparation and adapt every saved role through the eager record catalog.
- **Expect:** Each dataset retains its saved membership and the generated time/channel values.
- **Why:** Supporting The Well must not remove the existing repeated-holdout experiment path.

### WellIntegrationTests.test_official_roles_keep_native_membership_and_numeric_values

This test aims to verify that TrajectoryDataset consumes official Well role references.

- **Test ID:** TRJ45
- **Given:** Local train, valid and test HDF5 fixtures with distinct samples and reversed y,x storage.
- **When:** Read each official role using collection.read and select velocity then density.
- **Expect:** Exact independent channel values, role identities and native valid provenance survive.
- **Why:** The integration must map scientific axes while preserving The Well's prescribed assignment.

### WellIntegrationTests.test_well_access_reads_only_requested_sample_and_closes_file

This test aims to verify that TrajectoryDataset defers Well reads to one requested sample.

- **Test ID:** TRJ46
- **Given:** Indexed local Well fixtures and an unrelated sample corrupted with NaN afterward.
- **When:** Construct a train dataset and read only its second trajectory twice.
- **Expect:** Construction reads nothing, both reads succeed, and no HDF5 handle remains open.
- **Why:** The dataset must neither preload other samples nor cache data or retain file handles.

### WellIntegrationTests.test_helmholtz_selector_uses_the_same_adapter

This test aims to verify that TrajectoryDataset accepts the supported Helmholtz source.

- **Test ID:** TRJ47
- **Given:** A tiny valid Well file declares helmholtz_staircase and sample-specific times.
- **When:** Read a test-role trajectory through the shared adapter.
- **Expect:** The dataset name, native test provenance and physical sample times are retained.
- **Why:** The adapter must depend on scientific records rather than hard-coded turbulent-source names.

### ImportTests.test_module_import_needs_no_training_or_hdf5_backend

This test aims to verify that importing trajectories requires no training or HDF5 backend.

- **Test ID:** TRJ48
- **Given:** A fresh interpreter with import hooks rejecting torch, neuralop, lightning and h5py.
- **When:** Import the trajectories module.
- **Expect:** Import succeeds without touching any deliberately blocked dependency.
- **Why:** Scientific adaptation and injected readers must remain usable independently of model stacks.

### AdapterTests.test_unselected_frames_do_not_require_float32_range

This test aims to verify that adapt_record converts only selected observations.

- **Test ID:** TRJ49
- **Given:** Three ordinary frames followed by a finite float64 frame above float32 range.
- **When:** Adapt a task selecting only the first three frames.
- **Expect:** Adaptation succeeds with the exact selected values in float32.
- **Why:** Conversion must not reject the task because of unselected observations.

## test_data_config.py

### DataConfigTests.test_forecast_keeps_field_order

This test aims to verify that ForecastConfig preserves the requested field order.

- **Test ID:** DCFG01
- **Given:** Velocity precedes density in an explicit field list.
- **When:** Construct the forecast declaration.
- **Expect:** The field tuple is velocity then density.
- **Why:** Channel packing must follow an explicit reproducible order.

### DataConfigTests.test_forecast_copies_field_list

This test aims to verify that ForecastConfig owns its field selection.

- **Test ID:** DCFG02
- **Given:** A caller-owned field list contains state.
- **When:** Construct the declaration and mutate the original list.
- **Expect:** The declaration still selects only state.
- **Why:** Caller mutation must not change the experiment task.

### DataConfigTests.test_fields_require_ordered_sequence

This test aims to verify that ForecastConfig rejects unordered or scalar field selections.

- **Test ID:** DCFG03
- **Given:** A string, set, mapping or None is supplied as fields.
- **When:** Construct each forecast declaration.
- **Expect:** Each selection raises TypeError.
- **Why:** A channel order cannot be inferred from an unordered selection.

### DataConfigTests.test_fields_cannot_be_empty

This test aims to verify that ForecastConfig requires a forecast field.

- **Test ID:** DCFG04
- **Given:** An empty field list.
- **When:** Construct the declaration.
- **Expect:** ValueError names task.fields.
- **Why:** An empty model state cannot define prediction targets.

### DataConfigTests.test_fields_cannot_repeat

This test aims to verify that ForecastConfig rejects repeated field names.

- **Test ID:** DCFG05
- **Given:** State is selected twice.
- **When:** Construct the declaration.
- **Expect:** ValueError rejects the duplicate.
- **Why:** A repeated field would silently duplicate prediction channels.

### DataConfigTests.test_field_names_are_nonblank_strings

This test aims to verify that ForecastConfig requires nonblank string field names.

- **Test ID:** DCFG06
- **Given:** An empty string, whitespace or an integer field name.
- **When:** Construct each declaration.
- **Expect:** TypeError or ValueError rejects each name.
- **Why:** The adapter needs explicit field identities rather than positions.

### DataConfigTests.test_history_requires_python_integer

This test aims to verify that ForecastConfig rejects noninteger history counts.

- **Test ID:** DCFG07
- **Given:** Boolean, fractional and string history counts.
- **When:** Construct each forecast declaration.
- **Expect:** TypeError names task.history.
- **Why:** History counts must not be coerced from other types.

### DataConfigTests.test_history_is_positive

This test aims to verify that ForecastConfig requires at least one context frame.

- **Test ID:** DCFG08
- **Given:** Zero and negative history counts.
- **When:** Construct each forecast declaration.
- **Expect:** ValueError names task.history.
- **Why:** Autoregressive prediction needs an initial context.

### DataConfigTests.test_frames_require_python_integer

This test aims to verify that ForecastConfig rejects noninteger total frame counts.

- **Test ID:** DCFG09
- **Given:** Boolean, fractional and string frame counts.
- **When:** Construct each declaration.
- **Expect:** TypeError names task.frames.
- **Why:** Stored observations are selected by integer counts.

### DataConfigTests.test_frames_include_context_and_target

This test aims to verify that ForecastConfig requires at least two stored frames.

- **Test ID:** DCFG10
- **Given:** Total frame counts zero, one and negative one.
- **When:** Construct each declaration.
- **Expect:** ValueError names task.frames.
- **Why:** At least one context and one target are needed.

### DataConfigTests.test_history_leaves_forecast_target

This test aims to verify that ForecastConfig rejects history consuming every selected frame.

- **Test ID:** DCFG11
- **Given:** History is equal to or greater than three selected frames.
- **When:** Construct the declaration.
- **Expect:** ValueError identifies the history/frame relationship.
- **Why:** The task must leave observations to predict.

### DataConfigTests.test_both_well_sources_use_official_membership

This test aims to verify that parse_case_config retains the two supported Well source declarations.

- **Test ID:** DCFG12
- **Given:** Each supported dataset name with a collection identity and revision.
- **When:** Parse its official-membership case.
- **Expect:** A WellSourceConfig retains identity, revision, raw path and the single assignment.
- **Why:** External experiment configuration must identify the intended immutable collection.

### DataConfigTests.test_generated_configuration_retains_seed_and_parameters

This test aims to verify that parse_case_config preserves generated scientific settings.

- **Test ID:** DCFG13
- **Given:** A six-record diffusion source with distinct generation and split seeds.
- **When:** Parse the case.
- **Expect:** Datum source and split types retain the supplied parameters and seeds.
- **Why:** Supporting external sources must preserve reproducible generated experiments.

### DataConfigTests.test_repeated_holdout_configuration_is_preserved

This test aims to verify that parse_case_config preserves repeated grouped holdout settings.

- **Test ID:** DCFG14
- **Given:** Three repeats with one validation group and two fixed test groups.
- **When:** Parse the generated case.
- **Expect:** All holdout counts, policy and seed are retained.
- **Why:** Existing repeated-holdout experiments must remain expressible.

### DataConfigTests.test_fold_selection_preserves_order

This test aims to verify that CaseConfig preserves assignment execution order.

- **Test ID:** DCFG15
- **Given:** Selected folds are two then zero.
- **When:** Parse the case.
- **Expect:** The case retains the tuple two then zero.
- **Why:** Case execution must follow the declared assignment order.

### DataConfigTests.test_fold_selection_requires_ordered_sequence

This test aims to verify that CaseConfig rejects unordered fold selections.

- **Test ID:** DCFG16
- **Given:** A scalar, set, mapping or None for folds.
- **When:** Replace the fold selection in a valid case.
- **Expect:** TypeError identifies folds.
- **Why:** Execution order must be supplied explicitly.

### DataConfigTests.test_fold_selection_is_nonempty

This test aims to verify that CaseConfig requires a selected assignment.

- **Test ID:** DCFG17
- **Given:** An empty fold list.
- **When:** Replace a valid case selection.
- **Expect:** ValueError identifies folds.
- **Why:** A case must name an assignment to execute.

### DataConfigTests.test_fold_indices_are_nonnegative_python_integers

This test aims to verify that CaseConfig validates assignment indices without coercion.

- **Test ID:** DCFG18
- **Given:** Boolean, fractional, string and negative indices.
- **When:** Replace a valid case selection with each index.
- **Expect:** TypeError or ValueError rejects every invalid index.
- **Why:** Assignments are addressed by nonnegative integer identity.

### DataConfigTests.test_fold_indices_are_unique

This test aims to verify that CaseConfig rejects repeated assignment execution.

- **Test ID:** DCFG19
- **Given:** Fold zero occurs twice.
- **When:** Replace a valid case selection.
- **Expect:** ValueError identifies duplicate folds.
- **Why:** Duplicate selection must not launch the same experiment twice.

### DataConfigTests.test_generated_fold_indices_are_in_range

This test aims to verify that CaseConfig rejects nonexistent generated assignments.

- **Test ID:** DCFG20
- **Given:** Index three for a three-fold or three-repeat plan.
- **When:** Parse each case.
- **Expect:** ValueError identifies the assignment count.
- **Why:** A selected index must exist in the declared plan.

### DataConfigTests.test_well_rejects_resampled_split_policies

This test aims to verify that CaseConfig requires official membership for Well sources.

- **Test ID:** DCFG21
- **Given:** A Well case with either generated split policy.
- **When:** Parse the case.
- **Expect:** ValueError requires the official split policy.
- **Why:** External roles must not be resampled into experimental folds.

### DataConfigTests.test_generated_rejects_official_split_policy

This test aims to verify that CaseConfig rejects official membership for generated sources.

- **Test ID:** DCFG22
- **Given:** A generated source with an official policy.
- **When:** Parse the case.
- **Expect:** ValueError requires a generated split policy.
- **Why:** Generated data has no native official directory assignment.

### DataConfigTests.test_official_membership_has_only_assignment_zero

This test aims to verify that CaseConfig allows only the single official assignment.

- **Test ID:** DCFG23
- **Given:** A Well case selecting one or zero followed by one.
- **When:** Parse each case.
- **Expect:** ValueError requires folds zero only.
- **Why:** One official membership must not be presented as repeated evaluation folds.

### DataConfigTests.test_kfold_count_cannot_exceed_records

This test aims to verify that CaseConfig rejects impossible group k-fold declarations.

- **Test ID:** DCFG24
- **Given:** Seven partitions requested for six records.
- **When:** Parse the generated case.
- **Expect:** ValueError identifies n_splits.
- **Why:** There cannot be more independent groups than records.

### DataConfigTests.test_holdout_counts_leave_training_records

This test aims to verify that CaseConfig rejects holdout counts consuming the population.

- **Test ID:** DCFG25
- **Given:** Three validation and three test groups for six records.
- **When:** Parse the generated case.
- **Expect:** ValueError requires records for training.
- **Why:** Even the maximum possible group count must leave a training role.

### DataConfigTests.test_source_discriminators_are_explicit

This test aims to verify that parse_case_config rejects unsupported source/provider combinations.

- **Test ID:** DCFG26
- **Given:** Missing or incompatible generated/external provider selectors.
- **When:** Parse each source declaration.
- **Expect:** ValueError identifies the source selector.
- **Why:** A provider must not be guessed from its other fields.

### DataConfigTests.test_unknown_keys_are_rejected

This test aims to verify that parse_case_config rejects ignored settings at each declaration level.

- **Test ID:** DCFG27
- **Given:** An extra key at case, source, split or task level.
- **When:** Parse each modified declaration.
- **Expect:** ValueError names the unknown key.
- **Why:** Misspellings and resampling controls must not be silently ignored.

### DataConfigTests.test_missing_keys_are_rejected

This test aims to verify that parse_case_config rejects incomplete case declarations.

- **Test ID:** DCFG28
- **Given:** A required case, source, split or task setting is absent.
- **When:** Parse each incomplete declaration.
- **Expect:** ValueError identifies the missing key.
- **Why:** Required scientific choices must not acquire accidental defaults.

### DataConfigTests.test_official_policy_rejects_seed

This test aims to verify that parse_case_config rejects a seed on official membership.

- **Test ID:** DCFG29
- **Given:** A Well split declares policy official and seed 43.
- **When:** Parse the case.
- **Expect:** ValueError names the extra seed.
- **Why:** Official directory membership is not a random split.

### DataConfigTests.test_paths_preserve_literal_components

This test aims to verify that parse_case_config joins paths without changing their meaning.

- **Test ID:** DCFG30
- **Given:** Relative paths contain parent, home and environment markers.
- **When:** Parse with an explicit absolute base.
- **Expect:** Both paths retain their literal components below that base.
- **Why:** Lexical cleanup can change path meaning when symlinks are present.

### DataConfigTests.test_relative_paths_require_absolute_base

This test aims to verify that parse_case_config requires an explicit absolute path base.

- **Test ID:** DCFG31
- **Given:** Relative input/output paths with no base or a relative base.
- **When:** Parse each case.
- **Expect:** ValueError identifies the missing or relative base.
- **Why:** The working directory must not implicitly choose the dataset.

### DataConfigTests.test_absolute_paths_need_no_base

This test aims to verify that parse_case_config preserves explicit absolute paths.

- **Test ID:** DCFG32
- **Given:** Absolute raw and artifact paths without base_dir.
- **When:** Parse the case.
- **Expect:** Both absolute locations are retained.
- **Why:** Server configurations can state their locations directly.

### DataConfigTests.test_direct_case_requires_absolute_artifact_path

This test aims to verify that CaseConfig requires direct callers to supply an absolute output location.

- **Test ID:** DCFG33
- **Given:** An otherwise valid case with a relative artifact path.
- **When:** Replace the output declaration.
- **Expect:** ValueError names artifact_path.
- **Why:** Typed construction must not silently use process working-directory state.

### DataConfigTests.test_input_and_output_declarations_must_differ

This test aims to verify that CaseConfig rejects identical Well input/output paths.

- **Test ID:** DCFG34
- **Given:** A Well artifact path equal to its raw dataset directory.
- **When:** Parse the case.
- **Expect:** ValueError identifies the two path declarations.
- **Why:** Experiment output must have its own declared location.

### DataConfigTests.test_parsing_preserves_caller_mapping

This test aims to verify that parse_case_config leaves caller-owned mappings unchanged.

- **Test ID:** DCFG35
- **Given:** Nested generated and Well request dictionaries.
- **When:** Parse each declaration.
- **Expect:** Each original dictionary equals its untouched copy.
- **Why:** Parsing must not consume discriminator keys or alter scientific settings.

### DataConfigTests.test_parsed_parameters_are_snapshots

This test aims to verify that parse_case_config retains immutable generated parameter values.

- **Test ID:** DCFG36
- **Given:** Caller-owned generated parameters.
- **When:** Parse then change the original parameters.
- **Expect:** The parsed parameters retain their original values and reject assignment.
- **Why:** Later caller mutation must not change experiment provenance.

### DataConfigTests.test_parsing_has_no_data_or_random_side_effects

This test aims to verify that parse_case_config does not read data or generate memberships.

- **Test ID:** DCFG37
- **Given:** Filesystem resolution, generation, indexing, split-making and RNG calls are forced to fail.
- **When:** Parse generated and Well cases with nonexistent paths.
- **Expect:** Both declarations succeed without triggering any guarded operation.
- **Why:** Inspecting configuration must remain cheap and independent of local datasets.

### DataConfigTests.test_import_does_not_require_training_or_hdf5

This test aims to verify that data_config imports without model or HDF5 libraries.

- **Test ID:** DCFG38
- **Given:** A fresh interpreter rejects imports of torch, neuralop, lightning, h5py and the_well.
- **When:** Import and construct an official split declaration.
- **Expect:** The interpreter succeeds without those dependencies.
- **Why:** Configuration inspection must not require the training or reader backend.

### DataConfigTests.test_current_campaign_remains_expressible

This test aims to verify that parse_case_config preserves every currently declared generated campaign case.

- **Test ID:** DCFG39
- **Given:** The current all_experiments.json per-case source, split, fold and task settings.
- **When:** Parse each canonical case using the shared declaration parser.
- **Expect:** Every source setting, selected fold and forecast setting is retained.
- **Why:** The schema change must preserve existing generated experiment definitions.

### DataConfigTests.test_recipe_availability_is_deferred

This test aims to verify that parse_case_config retains a generated recipe selector without invoking a solver.

- **Test ID:** DCFG40
- **Given:** A declaration selecting forced_navier_stokes.
- **When:** Parse its source and generated split.
- **Expect:** The selector is retained without generation.
- **Why:** Source configuration must not become a second recipe registry.

### DataConfigTests.test_parsed_kfold_case_prepares_and_replays

This test aims to verify that parsed generated declarations work with real Datum group-fold preparation.

- **Test ID:** DCFG41
- **Given:** Six small diffusion trajectories and three group folds.
- **When:** Prepare and reload using the parsed source and split.
- **Expect:** All six records and three disjoint 2/2/2 role assignments are restored.
- **Why:** Generated experiments need working declarations beyond parser acceptance.

### DataConfigTests.test_parsed_holdout_case_prepares_and_replays

This test aims to verify that parsed generated declarations work with real Datum repeated holdout preparation.

- **Test ID:** DCFG42
- **Given:** Six diffusion records with three repeated fixed-test holdouts.
- **When:** Prepare and reload using the parsed source and split.
- **Expect:** All repeats have 3/1/2 roles and share the same test references.
- **Why:** The external source extension must retain the existing holdout protocol.

### DataConfigTests.test_case_declaration_is_frozen

This test aims to verify that CaseConfig cannot be modified in place.

- **Test ID:** DCFG43
- **Given:** A parsed generated case.
- **When:** Assign a different case name.
- **Expect:** FrozenInstanceError rejects the assignment.
- **Why:** A validated case must remain stable for its consumers.

### DataConfigTests.test_case_copies_fold_selection

This test aims to verify that CaseConfig owns its selected fold list.

- **Test ID:** DCFG44
- **Given:** A caller-owned selection of folds two then zero.
- **When:** Parse the case and reverse the original list.
- **Expect:** The parsed selection remains two then zero.
- **Why:** Caller mutation must not change the validated execution order.

## test_evaluation.py

### EvaluationTests.test_evaluation_source_uses_history_plus_forecast

This test aims to verify that evaluation generates history plus forecast frames.

- **Test ID:** EV01
- **Given:** A trained source with two history frames and a request for four predictions.
- **When:** Build the source configuration for a 16x16 evaluation grid.
- **Expect:** The source requests six frames at size 16 and keeps the original time spacing.
- **Why:** A forecast step needs a target after the complete input history.

### EvaluationTests.test_evaluation_source_does_not_mutate_training_source

This test aims to verify that evaluation leaves the training source unchanged.

- **Test ID:** EV02
- **Given:** A saved 8x8, four-frame training source.
- **When:** Build an evaluation source with a new size and horizon.
- **Expect:** The original source and its parameters remain unchanged.
- **Why:** Evaluation must not alter the provenance of the trained models.

### EvaluationTests.test_original_seed_is_rejected

This test aims to verify that evaluation rejects the training population's seed.

- **Test ID:** EV03
- **Given:** A training population generated with seed 31.
- **When:** Request independent evaluation with that same seed.
- **Expect:** A ValueError identifies the seed conflict.
- **Why:** A separate grid or horizon does not make the sampled initial conditions independent.

### EvaluationTests.test_one_hundred_steps_generate_history_and_targets

This test aims to verify that a 100-step forecast includes the input history.

- **Test ID:** EV07
- **Given:** A training history of 10 frames.
- **When:** Request 100 forecast steps at 128x128.
- **Expect:** Datum is configured to save 110 frames at 128x128.
- **Why:** Forecast length counts targets, not the observed history.

### EvaluationTests.test_normalized_checkpoint_requires_scale

This test aims to verify that normalized checkpoints require their saved scale.

- **Test ID:** EV08
- **Given:** A run configured for max-absolute normalization and a checkpoint without a scale.
- **When:** Load the checkpoint for evaluation.
- **Expect:** A ValueError identifies the missing scale.
- **Why:** Predictions cannot be evaluated in physical units without training normalization.

### EvaluationTests.test_matching_scientific_group_is_rejected

This test aims to verify that evaluation rejects overlap with the original population.

- **Test ID:** EV04
- **Given:** An original manifest and a generated test record with the same group ID.
- **When:** Check evaluation data independence.
- **Expect:** A ValueError names the overlapping group.
- **Why:** Training, validation and old test relatives must not enter independent evaluation.

### EvaluationTests.test_comparison_ignores_old_data_paths

This test aims to verify that moved data paths do not block model comparison.

- **Test ID:** EV09
- **Given:** Two saved models with the same source and history but different old data paths.
- **When:** Resolve their shared evaluation settings.
- **Expect:** The models are accepted as sharing the same source.
- **Why:** A saved directory path does not define the scientific test population.

### EvaluationTests.test_comparison_rejects_different_source_settings

This test aims to verify that model comparison rejects different training sources.

- **Test ID:** EV10
- **Given:** Two saved models whose source configurations use different seeds.
- **When:** Resolve their shared evaluation settings.
- **Expect:** A ValueError identifies the incompatible run.
- **Why:** One evaluation must have an unambiguous original population and PDE.

### EvaluationTests.test_numerical_solver_cap_can_be_reduced

This test aims to verify that evaluation can override a numerical solver cap.

- **Test ID:** EV05
- **Given:** A source with max_step 0.001.
- **When:** Build a higher-resolution source with max_step 0.0005.
- **Expect:** The numerical cap changes without changing the observation interval.
- **Why:** Refining the grid can require smaller integration steps.

### EvaluationTests.test_multi_model_fine_grid_and_longer_rollout

This test aims to verify that saved models evaluate a longer fine-grid forecast.

- **Test ID:** EV06
- **Given:** FNO, SNO and LSNO checkpoints for 8x8, four-frame diffusion trajectories.
- **When:** Evaluate them at 16x16 for four forecasts using two independently seeded trajectories.
- **Expect:** Data, each model's four predictions, metrics, provenance and field plots are saved.
- **Why:** Resolution transfer and longer rollouts must work together without training-data leakage.

### EvaluationTests.test_gif_stride_preserves_actual_steps_and_time

This test aims to verify that GIF frames retain their actual forecast time.

- **Test ID:** EV11
- **Given:** Six forecasts, history two and observation times 0.2 through 0.7.
- **When:** Animate with a stride of two.
- **Expect:** Forecasts 1, 3, 5 and 6 appear with their original time and frame labels.
- **Why:** Skipping animation frames must not misrepresent the simulation timeline.

### EvaluationTests.test_comparison_gif_shows_every_model_and_error

This test aims to verify that a comparison GIF animates every model's error.

- **Test ID:** EV13
- **Given:** A numerical trajectory and two models with distinct predictions.
- **When:** Render their comparison GIF.
- **Expect:** Each frame shows the reference and both models with their signed errors.
- **Why:** A shared animation must compare every model against the same trajectory.

### EvaluationTests.test_gif_field_color_limits_follow_numerical_trajectory

This test aims to verify that GIF field colors use numerical limits.

- **Test ID:** EV14
- **Given:** Numerical values from -3 to 4 and predictions from -100 to 100.
- **When:** Render a GIF that skips the frame containing the numerical minimum.
- **Expect:** Every numerical and prediction field uses fixed limits -3 and 4.
- **Why:** Prediction outliers must not wash out comparable numerical fields.

### EvaluationTests.test_gif_stride_must_be_positive

This test aims to verify that evaluation rejects a nonpositive GIF stride.

- **Test ID:** EV12
- **Given:** A GIF stride of zero.
- **When:** Start evaluation.
- **Expect:** A ValueError identifies gif_stride before data generation.
- **Why:** Animation sampling needs a positive interval.

### EvaluationTests.test_independent_evaluation_rejects_well_before_generation

This test aims to verify that independent evaluation rejects external Well populations.

- **Test ID:** EV15
- **Given:** A saved Well run using its official membership and an unread local raw path.
- **When:** Request a generated evaluation population.
- **Expect:** Evaluation reports the official-test requirement without generating data or output.
- **Why:** Independent simulation controls cannot resample a fixed external benchmark.

### EvaluationTests.test_solver_grid_inheritance_and_override

- **Test ID:** EV16
- **Given:** Current and historical solver-grid keys in a generated training source.
- **When:** Select a new evaluation grid, optionally overriding the solver resolution.
- **Expect:** Training metadata stays intact; evaluation uses the requested grid pair.
- **Why:** Comparing resolutions requires control of numerical and observation grids independently.

### EvaluationTests.test_fixed_diffusivity_pairs_initial_conditions

- **Test ID:** EV17
- **Given:** A scalar or mixed isotropic training source and one independent seed.
- **When:** Generate test trajectories at two fixed diffusivities.
- **Expect:** Both populations share initial fields and group IDs. Their futures and record IDs differ.
- **Why:** Paired comparisons isolate changes in the diffusion rate.

### EvaluationTests.test_fixed_diffusivity_checks_problem_and_value

- **Test ID:** EV18
- **Given:** An invalid scalar, anisotropic diffusion, or a different PDE.
- **When:** Override the physical diffusivity.
- **Expect:** The evaluator rejects the request before generating records.
- **Why:** This override describes a positive isotropic tensor.

### EvaluationTests.test_wave_advection_and_tensor_sweeps_pair_initial_fields

- **Test ID:** EV19
- **Given:** Mixed recipes for isotropic wave speed, principal directions in anisotropic wave and diffusion, and Fourier advection speed.
- **When:** Evaluate two fixed physics values per case using the same independent seed.
- **Expect:** Both runs reproduce the same initial data and group IDs with distinct trajectories and record IDs. The original training declaration is preserved.

### EvaluationTests.test_physical_overrides_reject_incompatible_problems_and_invalid_values

- **Test ID:** EV20
- **Given:** Concurrent overrides, incompatible recipes, invalid coefficients or zero advection velocity.
- **When:** Resolve a fixed physical parameter for evaluation.
- **Expect:** The override is rejected. Omitted Fourier velocity components use the generator's reference velocity.

## test_model_comparison.py

### ModelComparisonTests.test_repeated_model_labels_preserve_saved_run_order

This test aims to verify that repeated model labels follow saved-run order.

- **Test ID:** MC22
- **Given:** Saved runs ordered FNO, SNO, FNO and FNO.
- **When:** Derive display labels and model occurrence indexes.
- **Expect:** FNO labels have suffixes 1, 2 and 3 while the unique SNO label has none.
- **Why:** Saved-test and independent comparisons must identify the same model consistently.

### ModelComparisonTests.test_final_statistics_report_mean_square

This test aims to verify that final statistics report the prediction mean square.

- **Test ID:** MC01
- **Given:** Two scalar frames with known predicted values.
- **When:** Calculate final-frame statistics.
- **Expect:** The mean square matches the hand calculation across all pixels.
- **Why:** The table must report a meaningful final-frame field statistic.

### ModelComparisonTests.test_final_statistics_average_each_peak_ratio

This test aims to verify that peak ratios are averaged per trajectory.

- **Test ID:** MC08
- **Given:** Two scalar frames with different reference and predicted peaks.
- **When:** Calculate final-frame statistics.
- **Expect:** The peak ratio is the mean of the two individual ratios.
- **Why:** Each trajectory must contribute equally despite its field scale.

### ModelComparisonTests.test_mean_square_standard_deviation_uses_trajectory_values

This test aims to verify that mean-square SD is computed across trajectories.

- **Test ID:** MC11
- **Given:** Two final predictions with per-trajectory mean squares 2 and 8.
- **When:** Calculate final-frame statistics.
- **Expect:** The population standard deviation of the mean squares is 3.
- **Why:** SD must describe variability between trajectories rather than pixels.

### ModelComparisonTests.test_peak_ratio_standard_deviation_uses_trajectory_values

This test aims to verify that peak-ratio SD is computed across trajectories.

- **Test ID:** MC12
- **Given:** Two final fields with predicted-to-reference peak ratios 1 and 2.
- **When:** Calculate final-frame statistics.
- **Expect:** The population standard deviation of the ratios is 0.5.
- **Why:** The table must report variation of the same quantity it averages.

### ModelComparisonTests.test_peak_ratio_accepts_exact_multichannel_prediction_with_zero_channel

This test aims to verify that an exact multichannel prediction has peak ratio one.

- **Test ID:** MC23
- **Given:** An exact prediction of a reference frame with channel values 1 and 0.
- **When:** Calculate final-frame statistics with invalid division treated as an error.
- **Expect:** Peak ratio is 1 with population SD 0 and mean square 0.5.
- **Why:** A zero reference channel must not prevent evaluating a valid multichannel frame.

### ModelComparisonTests.test_zero_reference_channel_is_excluded_only_from_peak_ratio

This test aims to verify that zero reference channels are excluded only from peak ratios.

- **Test ID:** MC24
- **Given:** Reference channels 2 and 0, with predictions 0 and either 0 or 100.
- **When:** Calculate final-frame statistics for both predictions.
- **Expect:** Both peak ratios are 0 while mean squares are respectively 0 and 5000.
- **Why:** Reference values determine peak eligibility; prediction values in an excluded channel must still contribute to other field statistics.

### ModelComparisonTests.test_peak_ratio_weights_trajectories_equally_with_different_eligible_channels

This test aims to verify that peak ratios equally weight trajectories with different channel counts.

- **Test ID:** MC25
- **Given:** One trajectory with eligible channel ratio 2 and another with ratios 3 and 4.
- **When:** Calculate final-frame statistics with a zero reference channel in the first trajectory.
- **Expect:** The trajectory ratios 2 and 3.5 yield mean 2.75 and population SD 0.75.
- **Why:** Pooling eligible channels would give trajectories unequal weight and change both statistics.

### ModelComparisonTests.test_comparison_figure_has_no_overshoot

This test aims to verify that the comparison figure omits overshoot.

- **Test ID:** MC07
- **Given:** Two models with relative errors, mean squares and peak ratios.
- **When:** Plot their forecast comparison.
- **Expect:** Both models and the remaining metrics appear without overshoot text.
- **Why:** The figure should contain only the requested comparison metrics.

### ModelComparisonTests.test_comparison_table_shows_standard_deviations

This test aims to verify that the table displays across-trajectory standard deviations.

- **Test ID:** MC09
- **Given:** Two steps and known field and peak statistics with standard deviations.
- **When:** Plot one model's forecast comparison.
- **Expect:** Each metric and the reference show their mean and standard deviation; mean squares use scientific notation.
- **Why:** The table must show trajectory variability for every reported statistic.

### ModelComparisonTests.test_comparison_curve_shows_standard_deviation

This test aims to verify that rollout error bars display standard deviations.

- **Test ID:** MC10
- **Given:** A first-step mean relative error of 10% with standard deviation 2%.
- **When:** Plot the forecast comparison.
- **Expect:** Its first error bar spans 8% to 12%.
- **Why:** The whiskers must correspond to across-trajectory variability.

### ModelComparisonTests.test_curve_markers_align_with_error_bars

This test aims to verify that every curve marker aligns with its error bar.

- **Test ID:** MC17
- **Given:** A 40-step forecast with different means and standard deviations per step.
- **When:** Plot its rollout curve and error bars.
- **Expect:** The markers and error bars share the same forecast steps and mean values.
- **Why:** Error bars must be visibly attached to the points they describe.

### ModelComparisonTests.test_comparison_curve_clips_lower_error_bar_at_zero

This test aims to verify that the lower error bar stops at zero.

- **Test ID:** MC15
- **Given:** A first-step mean relative error of 1% with standard deviation 3%.
- **When:** Plot the forecast comparison.
- **Expect:** Its first error bar spans 0% to 4%.
- **Why:** Relative errors cannot be negative and the plot labels this truncation.

### ModelComparisonTests.test_vorticity_table_scales_enstrophy_standard_deviation

This test aims to verify that enstrophy SD uses half the squared-field SD.

- **Test ID:** MC16
- **Given:** Mean squared vorticity 0.5 ± 0.1 and reference 0.7 ± 0.2.
- **When:** Plot a vorticity comparison.
- **Expect:** Enstrophy is 0.25 ± 0.05 and the reference is 0.35 ± 0.1.
- **Why:** Both the mean and SD must reflect the one-half enstrophy convention.

### ModelComparisonTests.test_peak_ratio_rejects_zero_reference

This test aims to verify that final statistics reject an undefined peak ratio.

- **Test ID:** MC02
- **Given:** A final reference frame whose values are all zero.
- **When:** Calculate final-frame statistics.
- **Expect:** A ValueError identifies the undefined peak ratio.
- **Why:** Division by a zero reference peak must not produce a misleading number.

### ModelComparisonTests.test_different_history_lengths_are_rejected

This test aims to verify that comparisons reject different history lengths.

- **Test ID:** MC03
- **Given:** Two runs with the same case and split but different history lengths.
- **When:** Compare the selected runs.
- **Expect:** A ValueError identifies different saved forecasting tasks.
- **Why:** Models must be assessed with the same forecast origin and test data.

### ModelComparisonTests.test_no_saved_models_reports_fold

This test aims to verify that comparison discovery reports an empty fold.

- **Test ID:** MC04
- **Given:** A problem directory with an empty runs folder.
- **When:** Search for saved runs in fold 2.
- **Expect:** A ValueError identifies the fold and runs directory.
- **Why:** A missing model must not result in a blank comparison figure.

### ModelComparisonTests.test_evaluation_averages_each_trajectorys_relative_error

This test aims to verify that evaluation averages relative errors per trajectory.

- **Test ID:** MC06
- **Given:** Two test trajectories with different amplitudes and relative errors.
- **When:** Evaluate two forecast steps with deterministic model predictions.
- **Expect:** Mean relative L2 is 25% at step one and 75% at step two.
- **Why:** Each trajectory must contribute equally regardless of its field amplitude.

### ModelComparisonTests.test_evaluation_reports_error_standard_deviation

This test aims to verify that evaluation reports relative-error SD per step.

- **Test ID:** MC13
- **Given:** Two trajectories with errors 50% and 0%, then 100% and 50%.
- **When:** Evaluate their forecast steps.
- **Expect:** Population standard deviation is 25% at both steps.
- **Why:** The curve's error bars must reflect variability between trajectories.

### ModelComparisonTests.test_evaluation_reports_reference_mean_square_standard_deviation

This test aims to verify that evaluation reports reference mean-square SD.

- **Test ID:** MC14
- **Given:** Two final reference frames with scalar values 4 and 8.
- **When:** Evaluate the two forecasts.
- **Expect:** Reference mean square is 40 with population standard deviation 24.
- **Why:** The reference table value should include its variation across trajectories.

### ModelComparisonTests.test_saved_models_create_comparison_figure

This test aims to verify that comparison evaluates saved models on their test fold.

- **Test ID:** MC05
- **Given:** A moved problem folder with normalized FNO and LSNO runs.
- **When:** Compare their best checkpoints after removing run metadata and scale files.
- **Expect:** Both models are plotted in a PNG in the problem's comparison directory.
- **Why:** Saved data, checkpoint restoration, scaling and rendering must work together.

### ModelComparisonTests.test_well_saved_test_data_preserves_official_membership

This test aims to verify that saved-model comparison loads official Well membership.

- **Test ID:** MC18
- **Given:** A saved Well snapshot and separate native HDF5 files for all roles.
- **When:** Restore test data through the comparison loader.
- **Expect:** The source case stays lazy and returns native test values 200 through 217.
- **Why:** Comparison must use authoritative external identities without generated CSV files.

### ModelComparisonTests.test_unknown_physical_timeline_uses_step_label

This test aims to verify that Well comparison plots do not invent a common timestep.

- **Test ID:** MC19
- **Given:** A plot description with no shared physical timeline.
- **When:** Plot a forecast comparison.
- **Expect:** The horizontal axis says Autoregressive step without a delta time.
- **Why:** External trajectories may have different physical observation times.

### ModelComparisonTests.test_comparison_rejects_different_saved_membership

This test aims to verify that comparison rejects inconsistent saved record roles.

- **Test ID:** MC20
- **Given:** A generated case and a valid run snapshot with swapped train/test roles.
- **When:** Validate the run's comparison data contract.
- **Expect:** A same-membership error occurs before checkpoint evaluation.
- **Why:** Model curves must summarize exactly the same test identities.

### ModelComparisonTests.test_comparison_output_alias_cannot_write_into_raw_well

This test aims to verify that comparison output aliases cannot write raw Well data.

- **Test ID:** MC21
- **Given:** A Well run whose artifact comparisons directory symlinks to the raw collection.
- **When:** Request its default comparison figure with evaluation deliberately forbidden.
- **Expect:** Path overlap is rejected before evaluating models or writing an image.
- **Why:** Disjoint declared artifact roots do not make symlinked output children safe.


## test_all_experiments.py

### AllExperimentsTests.test_campaign_uses_mse_for_training

This test aims to verify that the campaign selects MSE for training.

- **Test ID:** AE19
- **Given:** The all-experiments configuration.
- **When:** Load its resolved training settings.
- **Expect:** The selected loss is mse.
- **Why:** This diagnostic run must not optimize the relative L2 objective.

### AllExperimentsTests.test_comparison_declares_each_model_architecture

This test aims to verify that the campaign declares each model's settings.

- **Test ID:** AE23
- **Given:** The all-experiments configuration.
- **When:** Inspect its comparison model parameters.
- **Expect:** LSNO, SNO and FNO each have explicit architecture settings.
- **Why:** Readers must be able to find each model's configurable settings in one place.

### AllExperimentsTests.test_campaign_has_one_model_section_and_per_case_folds

This test aims to verify that the campaign declares models and folds once.

- **Test ID:** AE24
- **Given:** The all-experiments JSON configuration.
- **When:** Inspect its top-level sections and data settings.
- **Expect:** Models are in models, each case declares its folds, and model and comparison are absent.
- **Why:** The configuration should have one clear place for each choice.

### AllExperimentsTests.test_resume_rejects_removed_plan_schema

This test aims to verify that resume rejects an obsolete configuration schema.

- **Test ID:** AE25
- **Given:** A saved plan with the earlier base-model section and equivalent resolved models.
- **When:** Compare it with the current canonical campaign plan.
- **Expect:** The plans do not match the canonical saved configuration.
- **Why:** Resume must reproduce the exact saved canonical configuration without legacy fallbacks.

### AllExperimentsTests.test_resume_rejects_a_changed_model_architecture

This test aims to verify that resume rejects a changed model architecture.

- **Test ID:** AE26
- **Given:** A saved plan with a different LSNO core width.
- **When:** Compare it with the current canonical campaign plan.
- **Expect:** The plans do not match.
- **Why:** A checkpoint must not be resumed with a different architecture.

### AllExperimentsTests.test_loss_setting_reaches_joint_training

This test aims to verify that the runner passes the selected loss to joint training.

- **Test ID:** AE20
- **Given:** Experiment settings selecting either mse or relative_l2.
- **When:** Construct the joint-training module for each selection.
- **Expect:** The constructor receives the selected loss.
- **Why:** Changing the configuration must change the objective used in joint training.

### AllExperimentsTests.test_loss_setting_reaches_transport_pretraining

This test aims to verify that the runner passes the selected loss to pretraining.

- **Test ID:** AE21
- **Given:** Experiment settings selecting either mse or relative_l2.
- **When:** Construct the transport-pretraining module for each selection.
- **Expect:** The constructor receives the selected loss.
- **Why:** The diagnostic must also remove relative L2 from transport pretraining.

### AllExperimentsTests.test_campaign_does_not_select_a_single_case

This test aims to verify that the campaign does not require a problem selection.

- **Test ID:** AE14
- **Given:** The all-experiments configuration.
- **When:** Read its run settings.
- **Expect:** The configuration has no case field.
- **Why:** Every configured problem should be included by default.

### AllExperimentsTests.test_campaign_schedules_all_fifteen_cases

This test aims to verify that the complete campaign schedules every problem.

- **Test ID:** AE15
- **Given:** The all-experiments configuration with CPU execution for the scheduling check.
- **When:** Start the campaign without a case index.
- **Expect:** Each of the fifteen case indices is passed to the comparison runner.
- **Why:** No problem should be omitted from the configured campaign.

### AllExperimentsTests.test_all_generated_problem_variants_are_present

This test aims to verify that the configuration includes every planned generated variant.

- **Test ID:** AE01
- **Given:** The requested diffusion, wave, advection, Burgers, Navier-Stokes and Euler variants.
- **When:** Read the complete configuration.
- **Expect:** All fifteen named cases appear once with distinct preparation paths.
- **Why:** Each requested problem must be addressable as a separate array job.

### AllExperimentsTests.test_each_case_uses_requested_trajectory_count_and_observations

This test aims to verify that every case requests the same trajectory and time settings.

- **Test ID:** AE02
- **Given:** The complete generated-data configuration.
- **When:** Read the source settings of each case.
- **Expect:** Cases 9–12 request 1,278 trajectories to keep complete parameter groups. The remaining cases request 1,280. All cases request 50 frames.
- **Why:** All comparisons must use the requested sample count and frame count.

### AllExperimentsTests.test_mixed_diffusion_prepares_balanced_disjoint_initial_fields

- **Test ID:** AE27
- **Given:** Five independent initial fields and the five diffusivities configured for case 8.
- **When:** Generate the trajectories, load fold 0 and replay its saved snapshot.
- **Expect:** Every field occurs at all five diffusivities in exactly one role. The task exposes one state channel.

### AllExperimentsTests.test_forced_recipe_retains_its_numerical_declaration

This test aims to verify that case parsing retains forced-flow numerical settings.

- **Test ID:** AE16
- **Given:** An explicit forced_navier_stokes source declaration.
- **When:** Parse the canonical case without invoking a solver.
- **Expect:** It uses a 256-point solve grid, 64-point output, unit observations and 1e-4 integration steps.
- **Why:** Preparation must retain the intended PDE, solve resolution and integration settings.

### AllExperimentsTests.test_unimplemented_recipe_is_rejected_by_generation

This test aims to verify that generation rejects a declared recipe without a solver.

- **Test ID:** AE18
- **Given:** An unknown_recipe declaration reduced to a small numerical request.
- **When:** Invoke the generated-source dispatcher.
- **Expect:** A ValueError identifies the unsupported recipe.
- **Why:** A valid declaration must not silently substitute another PDE implementation.

### AllExperimentsTests.test_source_loader_prepares_forced_flow_with_saved_roles

This test aims to verify that source-case preparation supports forced-flow records.

- **Test ID:** AE17
- **Given:** A small forced_navier_stokes declaration with a valid generated split.
- **When:** Load it through the runner's source-case API and replay its saved preparation.
- **Expect:** Six training, two validation and two test trajectories retain all twelve physical observations.
- **Why:** The implemented recipe must reach training through public generation and saved membership.

### AllExperimentsTests.test_each_case_can_generate_its_declared_field

This test aims to verify that every configured problem can generate its declared field.

- **Test ID:** AE03
- **Given:** Each case's settings with one record and two frames, using a small forced-flow grid.
- **When:** Generate a trajectory using Datum.
- **Expect:** The declared field is finite and has the configured grid and expected channels.
- **Why:** A case with incompatible solver settings must fail before a large array job.

### AllExperimentsTests.test_generated_observation_times_match_configuration

This test aims to verify that every case records observations at the configured interval.

- **Test ID:** AE09
- **Given:** The original cases' numerical settings, with one record and two frames.
- **When:** Generate a trajectory using Datum.
- **Expect:** Its observation times are zero and the configured dt times stride.
- **Why:** Forecast steps must correspond to the requested physical time interval.

### AllExperimentsTests.test_model_dimensions_follow_each_data_shape

This test aims to verify that all models fit scalar, wave and ridge data dimensions.

- **Test ID:** AE04
- **Given:** Scalar 64, scalar 128, two-channel 128 and scalar 256 grids.
- **When:** Resolve and construct each configured model for each data shape.
- **Expect:** Model input channels, output channels and shearlet grids match the data.
- **Why:** A shared campaign must handle both wave channels and the larger ridge grid.

### AllExperimentsTests.test_automatic_shears_follow_each_case_grid

This test aims to verify that comparison shear schedules follow each case grid.

- **Test ID:** AE22
- **Given:** Scalar 64, 128 and 256 grids with automatic shear schedules.
- **When:** Resolve LSNO and SNO for each grid.
- **Expect:** The 64 and 128 grids use six levels and the 256 grid uses seven.
- **Why:** A shared configuration must not reuse the base model's grid schedule.

### AllExperimentsTests.test_models_predict_for_each_distinct_data_shape

This test aims to verify that each model predicts the configured field dimensions.

- **Test ID:** AE07
- **Given:** Ten-frame histories on scalar 64, scalar 128, two-channel 128 and scalar 256 grids.
- **When:** Run one forward pass of each configured model for each data shape.
- **Expect:** Each prediction has the corresponding channel and spatial dimensions.
- **Why:** Correct constructor settings must also produce fields matching the target.

### AllExperimentsTests.test_split_has_requested_disjoint_counts

This test aims to verify that the configured group split has the requested role sizes.

- **Test ID:** AE05
- **Given:** 1,280 independent trajectory groups and the configured five-fold split.
- **When:** Build the split without generating fields.
- **Expect:** Each fold has 768 train, 256 validation and 256 test records with no overlap.
- **Why:** Trajectory roles must stay disjoint and divide evenly across eight GPUs.

### AllExperimentsTests.test_execution_settings_match_the_requested_hardware

This test aims to verify that the campaign requests the specified GPUs and worker counts.

- **Test ID:** AE06
- **Given:** The complete experiment configuration.
- **When:** Read its execution and generation settings.
- **Expect:** It requests eight GPUs, four loading workers per process and 52 generation workers.
- **Why:** Generation and model training must use the intended server resources.

### AllExperimentsTests.test_comparison_uses_the_requested_models_and_image_count

This test aims to verify that the campaign selects the requested model comparison.

- **Test ID:** AE10
- **Given:** The complete experiment configuration.
- **When:** Read its comparison settings.
- **Expect:** LSNO, SNO and FNO run in order with five inspection trajectories per role.
- **Why:** Each case must produce the requested model and trajectory comparisons.

### AllExperimentsTests.test_comparison_selects_all_five_folds

This test aims to verify that the comparison selects every configured fold.

- **Test ID:** AE12
- **Given:** The complete experiment configuration with five group folds.
- **When:** Read the resolved comparison settings.
- **Expect:** The selected folds are zero, one, two, three and four in order.
- **Why:** Every fold must get its own trained models and test comparison.

### AllExperimentsTests.test_all_case_directories_use_declared_artifact_paths

This test aims to verify that every case directory follows its explicit artifact path.

- **Test ID:** AE13
- **Given:** The all-experiments configuration with explicit per-case artifact paths.
- **When:** Load the comparison settings.
- **Expect:** Each artifact path resolves relative to the configuration file.
- **Why:** Data, model runs and comparison artifacts should be organized by problem.

### AllExperimentsTests.test_campaign_uses_the_requested_training_duration

This test aims to verify that each model uses the requested training duration.

- **Test ID:** AE11
- **Given:** The complete experiment configuration.
- **When:** Read its training and pretraining settings.
- **Expect:** Joint training uses 150 epochs and transport pretraining is disabled.
- **Why:** The campaign must preserve the configured full training protocol.

### AllExperimentsTests.test_two_channel_case_trains_and_saves_both_channel_comparisons

This test aims to verify that the wave case runs all three models end to end.

- **Test ID:** AE08
- **Given:** A small two-channel wave population and one training epoch per model.
- **When:** Generate its split, train the configured models and create the comparison.
- **Expect:** The comparison saves one image for displacement and one for velocity.
- **Why:** Wave experiments must carry both channels through training and plotting.

## test_experiment_plots.py

### ExperimentPlotTests.test_loss_curves_use_per_step_and_full_rollout_metrics

- **Test ID:** EP01
- **Given:** Per-step train and validation losses and full-rollout validation metrics.
- **When:** Plot the metrics.
- **Expect:** The first panel contains both per-step curves in epoch order; the second contains the full-rollout curve.
- **Why:** Losses with different reductions must remain clearly separated.

## test_runner_progress.py

### RunnerProgressTests.test_workers_report_normalization_scales

This test aims to verify that workers report the scales used for their inputs.

- **Test ID:** RPR16
- **Given:** Pretraining, joint training and testing with two channel scales.
- **When:** Start each worker with its training operation replaced by a stub.
- **Expect:** Each stage names its inputs and shows both scales with run context.
- **Why:** Users need to see when and how fields are normalized.

### RunnerProgressTests.test_evaluation_workers_report_prediction_denormalization

This test aims to verify that evaluation workers report prediction restoration.

- **Test ID:** RPR17
- **Given:** Joint training and testing with two channel scales.
- **When:** Start each worker with its training operation replaced by a stub.
- **Expect:** Each reports restoring its predictions for physical-unit relative L2.
- **Why:** Users need to know which metrics use physical units and the scale used.

### RunnerProgressTests.test_disabled_normalization_does_not_report_scaling

This test aims to verify that unscaled workers do not claim to scale fields.

- **Test ID:** RPR18
- **Given:** Pretraining, joint training and testing with no normalization scale.
- **When:** Start each worker with its training operation replaced by a stub.
- **Expect:** No normalization or denormalization message is printed.
- **Why:** Progress messages must reflect the configured operations.

### RunnerProgressTests.test_fresh_training_reports_starting_from_scratch

This test aims to verify that fresh training reports a scratch start.

- **Test ID:** RPR09
- **Given:** A fresh run without transport pretraining.
- **When:** Start joint training.
- **Expect:** The message says no joint checkpoint will be loaded and training starts from scratch.
- **Why:** A new run's initialization should be clear even if unrelated checkpoints exist.

### RunnerProgressTests.test_resume_without_joint_checkpoint_reports_starting_from_scratch

This test aims to verify that a resume without a checkpoint reports a scratch start.

- **Test ID:** RPR10
- **Given:** A resumed run without a joint checkpoint or transport pretraining.
- **When:** Start joint training.
- **Expect:** The message says the run has no joint checkpoint and starts from scratch.
- **Why:** Users must know whether an interrupted run actually restored model weights.

### RunnerProgressTests.test_fresh_joint_training_reports_pretrained_initialization

This test aims to verify that fresh joint training reports pretrained initialization.

- **Test ID:** RPR11
- **Given:** A fresh joint run with transport pretraining enabled.
- **When:** Start joint training using the pretrained model.
- **Expect:** The message says no joint checkpoint is loaded and identifies pretrained weights.
- **Why:** Pretrained initialization must not be described as starting from scratch.

### RunnerProgressTests.test_fresh_pretraining_reports_starting_from_scratch

This test aims to verify that fresh transport pretraining reports a scratch start.

- **Test ID:** RPR12
- **Given:** A fresh transport pretraining run.
- **When:** Start pretraining.
- **Expect:** The message says no checkpoint is loaded and pretraining starts from scratch.
- **Why:** The user should know that pretraining starts with new weights.

### RunnerProgressTests.test_resume_without_joint_checkpoint_reports_pretrained_initialization

This test aims to verify that a resume without a joint checkpoint reports pretrained weights.

- **Test ID:** RPR15
- **Given:** A resumed run with pretraining enabled and no joint checkpoint.
- **When:** Start joint training.
- **Expect:** The message says no joint checkpoint exists and pretrained weights are used.
- **Why:** Restarting joint training can still use the completed transport pretraining.

### RunnerProgressTests.test_resume_without_pretraining_checkpoint_reports_starting_from_scratch

This test aims to verify that missing pretraining checkpoints are reported.

- **Test ID:** RPR13
- **Given:** A resumed run with no pretraining checkpoint in its own directory.
- **When:** Start transport pretraining.
- **Expect:** The message says there is no local checkpoint and pretraining starts from scratch.
- **Why:** A resumed experiment may still need to begin pretraining again.

### RunnerProgressTests.test_joint_resume_reports_checkpoint_overrides_pretraining

This test aims to verify that joint resume explains which weights take precedence.

- **Test ID:** RPR14
- **Given:** A local joint checkpoint and enabled transport pretraining.
- **When:** Resume joint training.
- **Expect:** The message says the joint checkpoint replaces the pretrained initialization.
- **Why:** Loading pretraining first must not imply its weights remain after checkpoint restore.

### RunnerProgressTests.test_missing_preparation_reports_generation

This test aims to verify that missing data is reported as generation.

- **Test ID:** RPR01
- **Given:** The diffusion preparation path does not exist and four workers are configured.
- **When:** Load the case with the data adapter replaced by a stub.
- **Expect:** The message names the problem, fold, destination and worker count.
- **Why:** Users need to recognize the potentially long data generation stage.

### RunnerProgressTests.test_existing_preparation_reports_loading

This test aims to verify that existing data is reported as loading.

- **Test ID:** RPR02
- **Given:** The configured diffusion preparation directory exists.
- **When:** Load the case with the data adapter replaced by a stub.
- **Expect:** The message names the saved data path and says it is being loaded.
- **Why:** Reusing a preparation must be distinguishable from generating it.

### RunnerProgressTests.test_nonzero_distributed_rank_does_not_repeat_message

This test aims to verify that nonzero ranks do not print progress messages.

- **Test ID:** RPR03
- **Given:** A worker with LOCAL_RANK equal to three.
- **When:** Report a training stage.
- **Expect:** The worker writes no progress message.
- **Why:** Eight workers should not print eight copies of the same event.

### RunnerProgressTests.test_resume_reports_selected_training_checkpoint

This test aims to verify that training reports its local resume checkpoint.

- **Test ID:** RPR04
- **Given:** A local last.ckpt in the selected LSNO run.
- **When:** Resume joint training with a stub trainer.
- **Expect:** The message includes the problem, fold, model and checkpoint path.
- **Why:** Users need to identify the weights being restored for this run.

### RunnerProgressTests.test_loss_plot_reports_output_path

This test aims to verify that loss plotting reports its destination.

- **Test ID:** RPR05
- **Given:** An LSNO run with metrics supplied by a stub.
- **When:** Generate the loss plot with rendering replaced by stubs.
- **Expect:** The message identifies the problem, fold, model and PNG path.
- **Why:** Users need to know when and where the training curves are saved.

### RunnerProgressTests.test_pretrained_weights_report_their_checkpoint

This test aims to verify that loading pretraining reports its checkpoint.

- **Test ID:** RPR07
- **Given:** LSNO joint training with a saved transport pretraining checkpoint.
- **When:** Load the pretrained model through a stub checkpoint reader.
- **Expect:** The message identifies the problem, fold, model and checkpoint path.
- **Why:** It must be clear which pretrained weights initialize joint training.

### RunnerProgressTests.test_plotting_reports_the_loaded_model_checkpoint

This test aims to verify that plotting reports its model checkpoint.

- **Test ID:** RPR08
- **Given:** A selected LSNO checkpoint and a stub model.
- **When:** Restore the model for plotting.
- **Expect:** The message identifies the problem, fold, model and checkpoint path.
- **Why:** A plotted prediction must be traceable to the model weights it used.

### RunnerProgressTests.test_training_and_test_stages_are_announced

This test aims to verify that joint training and testing are announced.

- **Test ID:** RPR06
- **Given:** A fresh LSNO run with transport pretraining disabled.
- **When:** Execute it with stage launches and plots replaced by stubs.
- **Expect:** Messages announce training and testing in order and name the test checkpoint.
- **Why:** The user must be able to distinguish training from later evaluation.

## test_comparison_runner.py

### ComparisonRunnerTests.test_all_cases_create_separate_comparison_images

This test aims to verify that an all-case run creates comparisons for both problems.

- **Test ID:** CR15
- **Given:** Two small generated cases, one fold and one FNO model.
- **When:** Generate the data, train the models and compare both cases.
- **Expect:** Each case has its own saved test comparison image.
- **Why:** The all-case entry point must connect case selection to real training and plotting.

### ComparisonRunnerTests.test_each_model_saves_train_and_validation_images

This test aims to verify that every trained model saves its requested inspection images.

- **Test ID:** CR01
- **Given:** One requested train and validation trajectory for LSNO, SNO and FNO.
- **When:** Finish the configured one-fold comparison.
- **Expect:** Each model run has a PNG for both roles and the selected scalar channel.
- **Why:** Readers need to see each model's predictions on training and validation data.

### ComparisonRunnerTests.test_each_model_saves_a_loss_plot

This test aims to verify that each completed model saves its loss curves.

- **Test ID:** CR17
- **Given:** Three models with training and validation epoch metrics.
- **When:** Finish the comparison.
- **Expect:** Each run contains a PNG at plots/loss.png.
- **Why:** The learning curves must be available for each trained model.

### ComparisonRunnerTests.test_each_model_saves_train_and_validation_gifs

This test aims to verify that each model saves animated forecasts.

- **Test ID:** CR25
- **Given:** Each model forecasts two frames for one train and validation record.
- **When:** Finish the comparison.
- **Expect:** Each selected record has a two-frame GIF.
- **Why:** Both the training and validation predictions must be inspectable over time.

### ComparisonRunnerTests.test_saved_comparison_discovers_completed_models

This test aims to verify that saved comparisons include each completed model.

- **Test ID:** CR26
- **Given:** Completed LSNO, SNO and FNO runs for the same problem and fold.
- **When:** Compare saved models on CPU.
- **Expect:** One comparison contains all three best checkpoints and a test image.
- **Why:** Already trained models must be comparable without repeating training.

### ComparisonRunnerTests.test_saved_run_plots_without_training

This test aims to verify that plot_saved_run plots a saved model without training.

- **Test ID:** CR18
- **Given:** A completed LSNO run with metrics and its validation-selected checkpoint.
- **When:** Regenerate its plots on CPU.
- **Expect:** The loss and trajectory PNGs exist and no worker is launched.
- **Why:** Existing training results must be inspectable without repeating training.

### ComparisonRunnerTests.test_inspection_images_include_prediction_errors

This test aims to verify that inspection images request signed error panels.

- **Test ID:** CR19
- **Given:** A saved LSNO checkpoint and one train and validation trajectory.
- **When:** Generate the inspection figures.
- **Expect:** Each plot includes model prediction minus numerical solution.
- **Why:** Field errors must be visible alongside the numerical and predicted fields.

### ComparisonRunnerTests.test_saved_model_comparison_includes_signed_error_panels

This test aims to verify that saved model comparisons show signed errors.

- **Test ID:** CR33
- **Given:** Completed models evaluated on the same test trajectory.
- **When:** Generate the saved comparison figure.
- **Expect:** Each model's error panel contains prediction minus numerical data.
- **Why:** Model comparisons should reveal both the magnitude and sign of errors.

### ComparisonRunnerTests.test_comparison_uses_each_models_best_validation_checkpoint

This test aims to verify that the final image uses each model's best validation checkpoint.

- **Test ID:** CR02
- **Given:** Completed LSNO, SNO and FNO runs with best and last checkpoints.
- **When:** Read the saved fold comparison provenance.
- **Expect:** Every model's recorded checkpoint is its best-epoch file.
- **Why:** Test results must not select checkpoints using test data or the final epoch.

### ComparisonRunnerTests.test_comparison_records_each_models_normalization

This test aims to verify that a model comparison records each model's scales.

- **Test ID:** CR35
- **Given:** Three normalized models trained on the same fold.
- **When:** Read the saved multi-model comparison provenance.
- **Expect:** Each model points to its own saved normalization statistics.
- **Why:** The physical-unit predictions must be traceable to each checkpoint's scale.

### ComparisonRunnerTests.test_saved_inspection_reports_scaling

This test aims to verify that saved inspection plots report their scaling.

- **Test ID:** CR36
- **Given:** A completed normalized LSNO run and its saved scale.
- **When:** Regenerate its training and validation plots.
- **Expect:** The messages show the saved scale for normalizing inputs and restoring predictions.
- **Why:** The plotted fields must be identifiable as physical-unit predictions.

### ComparisonRunnerTests.test_saved_comparison_reports_each_models_scaling

This test aims to verify that saved comparisons report each model's scaling.

- **Test ID:** CR37
- **Given:** Completed normalized LSNO, SNO and FNO runs with saved scales.
- **When:** Regenerate the fold's multi-model comparison.
- **Expect:** Each model reports its own input and prediction scaling.
- **Why:** Each checkpoint's predictions must use its own recorded physical scale.

### ComparisonRunnerTests.test_comparison_uses_only_saved_test_group

This test aims to verify that the comparison uses a test trajectory from the saved fold.

- **Test ID:** CR03
- **Given:** Completed model runs using a saved group-based split.
- **When:** Read the comparison's test identity and the inspection identities.
- **Expect:** The test record belongs to the fold and its group is absent from both inspection roles.
- **Why:** Selecting the comparison image must not leak its trajectory into training or validation.

### ComparisonRunnerTests.test_models_inspect_the_same_train_and_validation_records

This test aims to verify that all models inspect the same records within each role.

- **Test ID:** CR11
- **Given:** LSNO, SNO and FNO trained on the same saved fold.
- **When:** Read their train and validation inspection identities.
- **Expect:** All three runs identify the same record for each role.
- **Why:** Visual comparisons should use matching numerical trajectories.

### ComparisonRunnerTests.test_each_model_run_records_source_revisions

This test aims to verify that each model run records the requested source revisions.

- **Test ID:** CR13
- **Given:** A comparison started with Datum and operatorbench revision identifiers.
- **When:** Read the provenance of each completed model run.
- **Expect:** Each run records both supplied identifiers.
- **Why:** All model results must identify the code used to produce them.

### ComparisonRunnerTests.test_resume_rejects_a_missing_completed_result

This test aims to verify that resume requires a completed run's test result.

- **Test ID:** CR14
- **Given:** A completed FNO run whose result file has been removed.
- **When:** Resume the model within the comparison.
- **Expect:** A FileNotFoundError identifies the missing completed run result.
- **Why:** A comparison must not treat an incomplete saved run as a complete result.

### ComparisonRunnerTests.test_final_comparison_image_is_saved

This test aims to verify that the fold comparison is saved as a PNG.

- **Test ID:** CR04
- **Given:** Three models evaluated on the first test trajectory of fold zero.
- **When:** Finish the comparison.
- **Expect:** The fold output contains a PNG for channel zero.
- **Why:** The numerical solution and all model predictions must be inspectable together.

### ComparisonRunnerTests.test_resume_reuses_completed_model_runs

This test aims to verify that resuming a comparison does not retrain completed models.

- **Test ID:** CR05
- **Given:** A comparison whose three model runs have completed.
- **When:** Resume it with unchanged settings.
- **Expect:** No new model training starts.
- **Why:** An interrupted image stage must not require repeating completed training.

### ComparisonRunnerTests.test_resume_rejects_older_plan_without_retraining

This test aims to verify that resume rejects a saved plan using an earlier schema.

- **Test ID:** CR16
- **Given:** Completed model checkpoints and a saved plan with the earlier model section.
- **When:** Resume the campaign with its current canonical configuration layout.
- **Expect:** A plan mismatch is reported before starting training.
- **Why:** Resume requires the exact current declaration instead of guessing a legacy migration.

### ComparisonRunnerTests.test_resume_rejects_changed_comparison_plan

This test aims to verify that resume rejects changes to the comparison plan.

- **Test ID:** CR06
- **Given:** A completed comparison and a changed trajectory image count.
- **When:** Resume using the altered configuration.
- **Expect:** A ValueError reports that the plan changed.
- **Why:** Saved outputs must not be silently mixed with a different request.

### ComparisonRunnerTests.test_each_selected_fold_runs_models_in_configured_order

This test aims to verify that each selected fold runs the configured model sequence.

- **Test ID:** CR07
- **Given:** Five saved folds and the default LSNO, SNO, FNO sequence.
- **When:** Coordinate the comparison with training and plotting replaced by recorded calls.
- **Expect:** Each fold starts LSNO, SNO and FNO in order and gets one comparison.
- **Why:** Array jobs must carry out every selected model and fold once in a predictable order.

### ComparisonRunnerTests.test_each_fold_is_compared_after_all_its_models_finish

This test aims to verify that each fold is compared after its models finish.

- **Test ID:** CR34
- **Given:** Two folds and the configured LSNO, SNO and FNO models.
- **When:** Run the case with training and rendering recorded as events.
- **Expect:** Each fold trains all three models, then saves its own comparison, before the next fold starts.
- **Why:** A fold's comparison must include every configured model and use its own test trajectory.

### ComparisonRunnerTests.test_selected_folds_use_their_own_test_groups

This test aims to verify that distinct cyclic folds select distinct test groups.

- **Test ID:** CR12
- **Given:** The saved three-fold group split used by the comparison.
- **When:** Load folds zero and one.
- **Expect:** Their selected first test groups are different.
- **Why:** The comparison for each fold must use that fold's own test membership.

### ComparisonRunnerTests.test_rejects_image_count_larger_than_a_saved_role

This test aims to verify that the requested image count fits the saved role.

- **Test ID:** CR08
- **Given:** Two trajectories per role and a request to plot three per role.
- **When:** Start the comparison.
- **Expect:** A ValueError identifies the training role before any model runs.
- **Why:** The runner must not silently plot fewer trajectories than requested.

### ComparisonRunnerTests.test_prediction_uses_only_the_initial_history

This test aims to verify that plotting forecasts never reads future target frames.

- **Test ID:** CR09
- **Given:** Two trajectories with equal initial history and different future frames.
- **When:** Forecast each trajectory with the same deterministic model.
- **Expect:** Both predicted trajectories are identical.
- **Why:** Future numerical data must not enter the model's autoregressive input.

### ComparisonRunnerTests.test_model_parameters_are_validated_before_training_starts

This test aims to verify that incompatible model inputs fail before training.

- **Test ID:** CR10
- **Given:** An FNO override with one input channel for a two-frame scalar history.
- **When:** Start a comparison including FNO.
- **Expect:** A ValueError identifies the input-channel mismatch before any model runs.
- **Why:** A late architecture error must not waste completed training of earlier models.

### LossSeriesTests.test_plot_saved_run_rejects_an_alias_to_another_fold

This test aims to verify that saved-run plotting rejects an alias to another fold.

- **Test ID:** CR32
- **Given:** A fold-zero run path links to a fold-one run in the same problem.
- **When:** Request saved-run plots through the alias.
- **Expect:** ValueError occurs before loading any data or checkpoint.
- **Why:** Plotting must not silently use the linked fold's saved model.

### LossSeriesTests.test_saved_comparisons_reject_run_link_to_another_problem

This test aims to verify that saved comparisons reject an unrelated linked run.

- **Test ID:** CR31
- **Given:** Problem A's runs directory links to a completed run for problem B.
- **When:** Discover saved models for problem A.
- **Expect:** A ValueError identifies the mismatched problem directory.
- **Why:** The comparison must not load another problem's trained model.

### LossSeriesTests.test_failed_gif_save_preserves_existing_file

This test aims to verify that a failed GIF render preserves the saved animation.

- **Test ID:** CR30
- **Given:** An existing GIF and a writer that fails on its first frame.
- **When:** Save a replacement animation.
- **Expect:** The error propagates and the original file remains unchanged.
- **Why:** An interrupted render must not replace a usable previous result.

### LossSeriesTests.test_saved_comparisons_separate_folds_and_histories

This test aims to verify that saved comparisons group compatible forecasts.

- **Test ID:** CR28
- **Given:** Completed runs from two folds and two history lengths, and one active run.
- **When:** Compare the saved models.
- **Expect:** Each fold and history has its own image, and the active run is omitted.
- **Why:** Models must share a test trajectory and forecast origin in a comparison.

### LossSeriesTests.test_plot_comparison_command_uses_problem_directory

This test aims to verify that the comparison command uses the selected problem.

- **Test ID:** CR29
- **Given:** A problem directory and the CPU plotting option.
- **When:** Run the saved comparison entry point.
- **Expect:** plot_saved_comparisons receives that directory and device.
- **Why:** The command must compare the requested problem without launching training.

### LossSeriesTests.test_gif_animates_prediction_and_signed_error

This test aims to verify that GIF frames use matching predictions and errors.

- **Test ID:** CR27
- **Given:** Two numerical frames and different predictions at both times.
- **When:** Render the forecast GIF.
- **Expect:** Each frame contains the numerical field, prediction and prediction minus numerical field.
- **Why:** The animation must show the actual forecast and error at every time.

### LossSeriesTests.test_plot_saved_run_checks_preparation_before_loading_data

This test aims to verify that plot_saved_run checks saved data before loading.

- **Test ID:** CR24
- **Given:** A run whose saved preparation cannot be verified.
- **When:** Request its saved plots.
- **Expect:** The verification error propagates and no data are loaded or generated.
- **Why:** A plotting command must never silently recreate a missing dataset.

### LossSeriesTests.test_plot_saved_run_rejects_a_locked_run

This test aims to verify that plot_saved_run does not modify an active run's plots.

- **Test ID:** CR22
- **Given:** A model run whose coordinator holds the run lock, with valid settings/path checks stubbed.
- **When:** Request plots for that run.
- **Expect:** A RuntimeError reports that another coordinator is using the run.
- **Why:** Plotting and training must not publish conflicting images and provenance.

### LossSeriesTests.test_plot_command_uses_requested_run_and_device

This test aims to verify that the plot command passes its options to plot_saved_run.

- **Test ID:** CR23
- **Given:** A saved run path, a trajectory count of two and the CPU device.
- **When:** Run the plotting entry point.
- **Expect:** plot_saved_run receives the path, count and device.
- **Why:** Plot-only jobs must use the selected checkpoint directory and resource settings.

### LossSeriesTests.test_resumed_epoch_replaces_previous_metrics

This test aims to verify that resumed epoch metrics replace older values.

- **Test ID:** CR20
- **Given:** An initial log for epochs zero and one and a resumed log for epoch one.
- **When:** Read the saved metric series.
- **Expect:** Epoch zero stays and epoch one uses the resumed values.
- **Why:** A restarted epoch must not appear twice or show stale measurements.

### LossSeriesTests.test_plots_are_created_before_test_evaluation

This test aims to verify that training plots are saved before test evaluation.

- **Test ID:** CR21
- **Given:** A completed training stage and a request for one inspection trajectory.
- **When:** Execute the remaining model-run stages.
- **Expect:** The loss and inspection plots are requested before the test worker.
- **Why:** Readers need the training results even if the later test stage fails.

## test_comparison_config.py

### ComparisonConfigTests.test_no_case_needs_to_be_selected

This test aims to verify that a comparison configuration can omit a selected case.

- **Test ID:** CC28
- **Given:** Valid cases and run settings with no case field.
- **When:** Load the comparison settings.
- **Expect:** The resolved run selects the first declared case, diffusion.
- **Why:** Worker settings must identify the case even when the input uses the default.

### ComparisonConfigTests.test_configured_model_order

This test aims to verify that comparison keeps the configured model order.

- **Test ID:** CC01
- **Given:** A models object listing LSNO, SNO and FNO in that order.
- **When:** Load the comparison configuration.
- **Expect:** The model names are lsno, sno and fno in that order.
- **Why:** Models must run in the order chosen in the configuration.

### ComparisonConfigTests.test_selected_fold_is_kept

This test aims to verify that the comparison uses the selected fold.

- **Test ID:** CC02
- **Given:** An experiment selecting fold three in its case.folds.
- **When:** Load the comparison configuration.
- **Expect:** The selected comparison folds contain only fold three.
- **Why:** The comparison must use the experiment's explicit split.

### ComparisonConfigTests.test_configured_trajectory_count_is_five

This test aims to verify that the image count is five trajectories per role.

- **Test ID:** CC03
- **Given:** An experiment specifying five trajectories per role.
- **When:** Load the comparison configuration.
- **Expect:** trajectories_per_role is five.
- **Why:** The requested train and validation inspection count must be explicit.

### ComparisonConfigTests.test_user_can_select_models_in_order

This test aims to verify that a comparison retains the requested model order.

- **Test ID:** CC04
- **Given:** A model selection containing fno followed by lsno.
- **When:** Load the comparison configuration.
- **Expect:** The same two names appear in that order.
- **Why:** Users must control which models run and in what order.

### ComparisonConfigTests.test_user_can_select_folds

This test aims to verify that a comparison retains the requested folds.

- **Test ID:** CC05
- **Given:** A ten-fold split and comparison folds seven and two.
- **When:** Load the comparison configuration.
- **Expect:** The selected folds are seven and two in that order.
- **Why:** The comparison must use the saved memberships selected by the user.

### ComparisonConfigTests.test_user_can_choose_trajectory_count

This test aims to verify that the image trajectory count is configurable.

- **Test ID:** CC06
- **Given:** A comparison requesting two trajectories per role.
- **When:** Load the comparison configuration.
- **Expect:** trajectories_per_role is two.
- **Why:** Users should be able to control the number of inspection images.

### ComparisonConfigTests.test_model_parameters_are_kept_separately

This test aims to verify that each selected model keeps its constructor overrides.

- **Test ID:** CC07
- **Given:** An FNO width of eight and an LSNO core width of six.
- **When:** Load the comparison configuration.
- **Expect:** Each override remains attached to its named model.
- **Why:** Architectures have different constructor settings.

### ComparisonConfigTests.test_explicit_architecture_settings_are_used

This test aims to verify that comparison retains explicit architecture settings.

- **Test ID:** CC16
- **Given:** An LSNO model with core width six.
- **When:** Load the campaign configuration.
- **Expect:** The LSNO comparison parameters contain core width six.
- **Why:** An explicit architecture choice should carry through to its comparison.

### ComparisonConfigTests.test_grid_is_derived_from_comparison_data

This test aims to verify that the comparison leaves grid selection to the data.

- **Test ID:** CC29
- **Given:** An LSNO model with no grid override.
- **When:** Load a campaign configuration.
- **Expect:** The LSNO comparison parameters do not contain grid_size.
- **Why:** The runner must obtain the grid size from each selected case.

### ComparisonConfigTests.test_automatic_shears_are_resolved_per_case

This test aims to verify that comparison accepts an automatic shear schedule.

- **Test ID:** CC30
- **Given:** LSNO and SNO comparison settings with shears set to auto.
- **When:** Load the comparison settings.
- **Expect:** Both models receive the automatic schedule marker None.
- **Why:** Each case must choose its schedule using its own training grid.

### ComparisonConfigTests.test_explicit_comparison_shears_are_preserved

This test aims to verify that comparison keeps a user-supplied shear schedule.

- **Test ID:** CC31
- **Given:** An LSNO comparison with shear schedule [1, 2].
- **When:** Load the comparison settings.
- **Expect:** The LSNO schedule is [1, 2].
- **Why:** Users must be able to select directional scales explicitly.

### ComparisonConfigTests.test_automatic_warp_smoothing_is_selected

This test aims to verify that automatic warp smoothing reaches the model.

- **Test ID:** CC32
- **Given:** LSNO settings with warp_sigma set to auto.
- **When:** Load the campaign settings.
- **Expect:** The resolved LSNO setting uses None for its automatic smoothing.
- **Why:** The model must derive its default smoothing from the actual grid.

### ComparisonConfigTests.test_unknown_model_parameter_is_rejected

This test aims to verify that misspelled model constructor parameters are rejected.

- **Test ID:** CC08
- **Given:** An FNO parameter named hidden_channnels.
- **When:** Load the comparison configuration.
- **Expect:** A TypeError identifies the FNO parameter section.
- **Why:** An architecture typo must not silently use a different model.

### ComparisonConfigTests.test_model_parameters_must_be_an_object

This test aims to verify that model settings must be an object.

- **Test ID:** CC09
- **Given:** An FNO model whose settings are a list.
- **When:** Load the comparison configuration.
- **Expect:** A TypeError identifies models.fno.
- **Why:** Each model must have an explicit parameter object.

### ComparisonConfigTests.test_duplicate_models_are_rejected

This test aims to verify that the same model cannot be selected twice.

- **Test ID:** CC10
- **Given:** A models object containing fno twice.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the duplicate JSON key.
- **Why:** Duplicate names would collide in comparison results and run directories.

### ComparisonConfigTests.test_unknown_model_is_rejected

This test aims to verify that comparison model names must be supported.

- **Test ID:** CC11
- **Given:** A comparison containing the misspelled model name snn.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies models.
- **Why:** A misspelling must not silently select another architecture.

### ComparisonConfigTests.test_duplicate_folds_are_rejected

This test aims to verify that the same fold cannot be selected twice.

- **Test ID:** CC12
- **Given:** A comparison selecting fold one twice.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies duplicate folds.
- **Why:** Each fold should produce one distinct set of model runs.

### ComparisonConfigTests.test_out_of_range_fold_is_rejected

This test aims to verify that comparison folds exist in the saved split.

- **Test ID:** CC13
- **Given:** A ten-fold split and requested fold ten.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the out-of-range fold.
- **Why:** The runner must not use an undefined test membership.

### ComparisonConfigTests.test_invalid_trajectory_count_is_rejected

This test aims to verify that the requested trajectory count is a positive integer.

- **Test ID:** CC14
- **Given:** Counts zero, negative one, true and one and a half.
- **When:** Load each comparison configuration.
- **Expect:** Each count raises a TypeError or ValueError naming trajectories_per_role.
- **Why:** The number of inspection images must be explicit and usable.

### ComparisonConfigTests.test_single_run_loader_rejects_campaign

This test aims to verify that the single-run loader rejects campaign settings.

- **Test ID:** CC15
- **Given:** A campaign configuration with a models section.
- **When:** Load it with the single-model experiment loader.
- **Expect:** A ValueError identifies the models section.
- **Why:** A worker must not silently ignore the requested model sequence.

### ComparisonConfigTests.test_repeated_holdout_uses_repeat_count

This test aims to verify that comparison folds use the repeated-holdout count.

- **Test ID:** CC17
- **Given:** Two holdout repeats and requested fold two.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the out-of-range fold.
- **Why:** The number of saved holdout repeats determines the available roles.

### ComparisonConfigTests.test_invalid_fold_type_is_rejected

This test aims to verify that a comparison fold index is an integer.

- **Test ID:** CC18
- **Given:** A fold list containing true.
- **When:** Load the comparison configuration.
- **Expect:** A TypeError identifies the case folds.
- **Why:** A boolean must not silently select a numbered fold.

### ComparisonConfigTests.test_empty_models_are_rejected

This test aims to verify that at least one model is selected.

- **Test ID:** CC19
- **Given:** An empty models object.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies models.
- **Why:** A comparison without models cannot produce predictions.

### ComparisonConfigTests.test_empty_folds_are_rejected

This test aims to verify that at least one fold is selected.

- **Test ID:** CC20
- **Given:** An empty fold list.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the case folds.
- **Why:** A comparison needs a saved train, validation and test split.

### ComparisonConfigTests.test_artifact_path_resolves_relative_to_config

This test aims to verify that a case artifact path is resolved from the JSON directory.

- **Test ID:** CC21
- **Given:** A case with artifact_path results/diffusion.
- **When:** Load the comparison configuration.
- **Expect:** Its artifact path is the absolute results/diffusion path beside the JSON file.
- **Why:** Launching from another directory must not change experiment storage.

### ComparisonConfigTests.test_removed_shared_root_is_rejected

This test aims to verify that removed data.root shorthand is rejected.

- **Test ID:** CC22
- **Given:** Canonical per-case paths plus a data.root value.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the unknown root setting.
- **Why:** Paths must have one explicit per-case declaration.

### ComparisonConfigTests.test_missing_artifact_path_is_rejected

This test aims to verify that each case explicitly declares its artifact directory.

- **Test ID:** CC23
- **Given:** A case missing artifact_path.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the missing artifact_path.
- **Why:** A case name does not imply an output directory.

### ComparisonConfigTests.test_resolved_settings_can_be_loaded_as_a_single_run

This test aims to verify that resolved campaign cases remain usable by model workers.

- **Test ID:** CC24
- **Given:** A campaign with an explicit artifact directory.
- **When:** Add a resolved model, save the experiment and load it as a single run.
- **Expect:** The reloaded case declarations equal the original resolved declarations.
- **Why:** Workers must use the coordinator's sources, paths, tasks and selected folds.

### ComparisonConfigTests.test_loading_does_not_create_artifact_directories

This test aims to verify that resolving an artifact path creates no directories.

- **Test ID:** CC25
- **Given:** A case whose artifact directory does not exist.
- **When:** Load the comparison configuration.
- **Expect:** The directory is still absent.
- **Why:** Inspecting settings should not start preparing an experiment.

### ComparisonConfigTests.test_artifact_path_aliases_are_rejected

This test aims to verify that symlink aliases cannot give two cases the same outputs.

- **Test ID:** CC26
- **Given:** Two case paths resolving to the same directory through a symlink.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies non-distinct artifact paths.
- **Why:** Separate cases must not overwrite each other's saved membership or runs.

### ComparisonConfigTests.test_artifact_path_must_be_nonblank

This test aims to verify that artifact_path names a directory explicitly.

- **Test ID:** CC27
- **Given:** Empty and whitespace artifact paths.
- **When:** Load each comparison configuration.
- **Expect:** A ValueError identifies artifact_path for each value.
- **Why:** A blank path must not silently select the configuration directory.

### ComparisonConfigTests.test_each_case_retains_its_own_fold_selection

This test aims to verify that comparison membership selections remain per case.

- **Test ID:** CC33
- **Given:** Two generated cases selecting folds [7, 2] and [4, 1] respectively.
- **When:** Load the campaign configuration.
- **Expect:** Both ordered selections remain intact and comparison has no global folds.
- **Why:** Different scientific cases may require different saved assignments.

### ComparisonConfigTests.test_mixed_generated_and_official_cases_keep_distinct_membership_policies

This test aims to verify that generated and official assignments coexist in one campaign.

- **Test ID:** CC34
- **Given:** A generated case with folds [3, 1] and a Well case with official fold zero.
- **When:** Select Well by index with transport pretraining enabled or disabled.
- **Expect:** The run selects Well fold zero while both cases retain their own policies.
- **Why:** Adding a benchmark must not resample its official membership or remove generated experiments.

### ComparisonConfigTests.test_global_fold_selection_is_rejected

This test aims to verify that campaigns reject removed global fold settings.

- **Test ID:** CC35
- **Given:** Canonical per-case memberships plus data.folds.
- **When:** Load the campaign configuration.
- **Expect:** A ValueError identifies the unknown global folds setting.
- **Why:** Fold intent must have one authoritative per-case declaration.

## test_rollout_plots.py

### RolloutPlotTests.test_gif_rejects_overflow_in_error

- **Test ID:** RP16
- **Given:** Opposite finite values whose difference exceeds float64.
- **When:** Save an animated forecast.
- **Expect:** A ValueError reports that the error cannot be represented.
- **Why:** GIF error panels must not silently display an overflowing difference.

### RolloutPlotTests.test_displays_numerical_fields_and_model_outputs

This test aims to verify that the plotted fields match the supplied trajectories.

- **Test ID:** RP01
- **Given:** Three numerical fields and two model trajectories with known values.
- **When:** Plot the first and last forecast steps.
- **Expect:** Each row contains its supplied field at each selected step.
- **Why:** A comparison must show the actual numerical data and predictions.

### RolloutPlotTests.test_labels_steps_and_original_frames

This test aims to verify that titles distinguish forecast steps from trajectory frames.

- **Test ID:** RP02
- **Given:** Forecast step indices zero and two starting at trajectory frame ten.
- **When:** Plot the selected fields.
- **Expect:** Their titles identify steps one and three and frames ten and twelve.
- **Why:** The initial history shifts the forecast relative to the original trajectory.

### RolloutPlotTests.test_default_frames_are_first_middle_and_last

This test aims to verify that the default plot samples the forecast duration.

- **Test ID:** RP03
- **Given:** A trajectory with five forecast steps.
- **When:** Plot without supplying frame indices.
- **Expect:** The figure shows indices zero, two and four.
- **Why:** The default view should show early, middle and late predictions.

### RolloutPlotTests.test_short_trajectory_has_no_repeated_default_frames

This test aims to verify that default frames do not repeat for a short forecast.

- **Test ID:** RP04
- **Given:** A trajectory with two forecast steps.
- **When:** Plot without supplying frame indices.
- **Expect:** The figure has two field columns.
- **Why:** Repeating a field would imply more forecast times than exist.

### RolloutPlotTests.test_fields_share_one_color_scale

This test aims to verify that numerical and predicted fields share their color scale.

- **Test ID:** RP05
- **Given:** Numerical fields and predictions with different minimum and maximum values.
- **When:** Plot one forecast step.
- **Expect:** Every field uses the minimum and maximum across the displayed fields.
- **Why:** Equal colors must represent equal values across models.

### RolloutPlotTests.test_error_panels_show_signed_prediction_minus_reference

This test aims to verify that error panels show prediction minus numerical solution.

- **Test ID:** RP06
- **Given:** Two predictions offset by plus two and minus three.
- **When:** Plot errors for one forecast step.
- **Expect:** Their panels contain plus two and minus three respectively.
- **Why:** The error sign must be consistent between compared models.

### RolloutPlotTests.test_error_panels_share_symmetric_color_scale

This test aims to verify that all error panels share a symmetric color scale.

- **Test ID:** RP07
- **Given:** Two predictions with errors of plus two and minus three.
- **When:** Plot both errors.
- **Expect:** Both panels use limits minus three and plus three.
- **Why:** Error colors must be comparable across models and signs.

### RolloutPlotTests.test_rejects_mismatched_trajectory_shape

This test aims to verify that predictions must match the numerical trajectory shape.

- **Test ID:** RP08
- **Given:** Three numerical frames and two predicted frames.
- **When:** Plot the trajectories.
- **Expect:** A ValueError identifies the mismatched prediction.
- **Why:** Fields from different times or grids must not be compared silently.

### RolloutPlotTests.test_rejects_nonfinite_values

This test aims to verify that nonfinite fields cannot be plotted as valid data.

- **Test ID:** RP09
- **Given:** A prediction containing a NaN.
- **When:** Plot the trajectory.
- **Expect:** A ValueError identifies the prediction's nonfinite values.
- **Why:** Missing numerical values can hide a failed forecast.

### RolloutPlotTests.test_rejects_out_of_range_frame

This test aims to verify that frame indices must lie within the forecast.

- **Test ID:** RP10
- **Given:** A three-step forecast and requested index three.
- **When:** Plot the selected index.
- **Expect:** A ValueError identifies the invalid frame.
- **Why:** A plot must not silently substitute another forecast time.

### RolloutPlotTests.test_rejects_empty_predictions

This test aims to verify that at least one named prediction is required.

- **Test ID:** RP11
- **Given:** A numerical trajectory and an empty prediction mapping.
- **When:** Plot the comparison.
- **Expect:** A ValueError identifies the missing predictions.
- **Why:** This figure is intended to compare numerical and model outputs.

### RolloutPlotTests.test_figure_can_be_saved

This test aims to verify that a comparison figure can be saved as a PNG.

- **Test ID:** RP12
- **Given:** A numerical trajectory and one model prediction.
- **When:** Save the comparison figure to a PNG buffer.
- **Expect:** The output has a PNG signature.
- **Why:** The experiment runner needs a durable image artifact.

### RolloutPlotTests.test_rows_identify_numerical_data_and_models

This test aims to verify that each row identifies the fields it contains.

- **Test ID:** RP13
- **Given:** Numerical data and predictions named LSNO and FNO in that order.
- **When:** Plot the comparison.
- **Expect:** The row labels are Numerical solution, LSNO and FNO.
- **Why:** Readers need to identify the model represented by each row.

### RolloutPlotTests.test_zero_error_uses_a_symmetric_scale

This test aims to verify that identical predictions have a usable error scale.

- **Test ID:** RP14
- **Given:** A prediction equal to the numerical trajectory.
- **When:** Plot its errors.
- **Expect:** The zero-valued errors use symmetric limits minus one and plus one.
- **Why:** A zero error range must not produce a degenerate color scale.

### RolloutPlotTests.test_rejects_overflow_in_error

This test aims to verify that an unrepresentable error is reported.

- **Test ID:** RP15
- **Given:** Opposite finite float64 fields near the largest representable value.
- **When:** Plot the difference between prediction and numerical data.
- **Expect:** A ValueError identifies the nonfinite error.
- **Why:** An overflow must not be displayed as a valid error field.

## test_runner.py

### CheckpointScopeTests.test_fresh_training_does_not_load_local_checkpoint

This test aims to verify that a fresh fit does not load a saved joint checkpoint.

- **Test ID:** RU40
- **Given:** The selected run contains a joint-training checkpoint.
- **When:** Start joint training without resume.
- **Expect:** Lightning receives no checkpoint path.
- **Why:** Existing weights must never be loaded into a fresh training run.

### CheckpointScopeTests.test_resume_does_not_search_other_problem_for_checkpoint

This test aims to verify that resume ignores a different problem's checkpoint.

- **Test ID:** RU41
- **Given:** Problem B has a checkpoint and problem A has none.
- **When:** Resume problem A's joint training.
- **Expect:** Lightning receives no checkpoint path.
- **Why:** A missing local checkpoint must not cause a search in another problem.

### CheckpointScopeTests.test_resume_loads_only_current_run_checkpoint

This test aims to verify that resume selects the current run's checkpoint.

- **Test ID:** RU42
- **Given:** Both the selected run and a different problem have checkpoints.
- **When:** Resume the selected run.
- **Expect:** Lightning receives the selected run's last.ckpt path.
- **Why:** Checkpoint ownership follows the problem, model and fold directory.

### CheckpointScopeTests.test_resume_rejects_checkpoint_linked_to_another_run

This test aims to verify that resume rejects a link to another run's checkpoint.

- **Test ID:** RU43
- **Given:** The current last.ckpt links to a different problem's checkpoint.
- **When:** Resume the current run.
- **Expect:** ValueError identifies the checkpoint directory boundary.
- **Why:** A local-looking link must not load another problem's weights.

### CheckpointScopeTests.test_resume_accepts_checkpoint_link_within_current_stage

This test aims to verify that resume accepts a checkpoint link within its own stage.

- **Test ID:** RU44
- **Given:** last.ckpt links to another checkpoint in the same checkpoints directory.
- **When:** Resume the current run.
- **Expect:** Lightning receives the local last.ckpt path.
- **Why:** Local checkpoint links may identify the same run's saved weights.

### CheckpointScopeTests.test_best_checkpoint_rejects_link_to_another_run

This test aims to verify that evaluation rejects a best-checkpoint link to another run.

- **Test ID:** RU45
- **Given:** The current best-epoch file links to a different problem's checkpoint.
- **When:** Select the best checkpoint for evaluation.
- **Expect:** ValueError identifies the checkpoint directory boundary.
- **Why:** Test plots and metrics must not use another run's weights.

### CheckpointScopeTests.test_pretraining_rejects_link_to_another_run

This test aims to verify that joint training rejects a pretraining link to another run.

- **Test ID:** RU46
- **Given:** The current transport checkpoint links to another problem's checkpoint.
- **When:** Load the pretrained transport for joint training.
- **Expect:** ValueError occurs before any checkpoint is read.
- **Why:** Pretraining weights must come from the selected run's own stage.

### CheckpointScopeTests.test_pretraining_resume_does_not_load_joint_checkpoint

This test aims to verify that pretraining resume ignores the joint checkpoint.

- **Test ID:** RU48
- **Given:** The same run has a joint checkpoint but no pretraining checkpoint.
- **When:** Resume transport pretraining.
- **Expect:** Lightning receives no checkpoint path.
- **Why:** Transport pretraining and joint training have separate optimizer states.

### CheckpointScopeTests.test_pretraining_rejects_linked_stage_from_another_run

This test aims to verify that pretraining cannot follow an unrelated stage directory.

- **Test ID:** RU50
- **Given:** The selected run's pretraining directory links to another problem's stage.
- **When:** Load the pretrained transport for joint training.
- **Expect:** ValueError occurs before any checkpoint is read.
- **Why:** The pretraining directory itself must stay inside the selected run.

### CheckpointScopeTests.test_prediction_rejects_checkpoint_from_another_run

This test aims to verify that prediction rejects an explicitly unrelated checkpoint.

- **Test ID:** RU49
- **Given:** A selected problem A run and a checkpoint from problem B.
- **When:** Load a prediction model with problem B's checkpoint path.
- **Expect:** ValueError occurs before reading checkpoint weights.
- **Why:** Inspection and comparison figures must use the selected model's weights.

### CheckpointScopeTests.test_saved_run_directory_must_match_configuration

This test aims to verify that a saved run is read from its configured directory.

- **Test ID:** RU47
- **Given:** A configuration for problem A and an unrelated problem B directory.
- **When:** Check the directory used to load that saved run.
- **Expect:** ValueError identifies the expected problem A run directory.
- **Why:** A copied run configuration must not redirect workers to a different problem.

### CheckpointScopeTests.test_saved_run_alias_must_match_configured_run_name

This test aims to verify that a linked run cannot masquerade as another fold.

- **Test ID:** RU51
- **Given:** A fold-zero directory links to a fold-one run in the same problem.
- **When:** Check the linked path against the fold-one run's configuration.
- **Expect:** ValueError reports that the directory does not match.
- **Why:** A link to another fold must not hide the checkpoint's run identity.

### RunnerTests.test_index_selects_case_in_configuration_order

This test aims to verify that case index selects the corresponding configured problem.

- **Test ID:** RU01
- **Given:** Cases diffusion and second in that order.
- **When:** Resolve case index one.
- **Expect:** The selected run case is second.
- **Why:** Independent SLURM tasks need a deterministic mapping from integer to problem.

### RunnerTests.test_invalid_case_index_is_rejected

This test aims to verify that case indices must lie inside the case list.

- **Test ID:** RU02
- **Given:** A configuration containing two cases.
- **When:** Resolve indices negative one and two.
- **Expect:** Both raise ValueError before data generation.
- **Why:** An array task must not silently select an unintended problem.

### RunnerTests.test_boolean_case_index_is_rejected

This test aims to verify that a boolean is not accepted as a case index.

- **Test ID:** RU03
- **Given:** True as the requested case index.
- **When:** Resolve the configuration.
- **Expect:** TypeError identifies case_index.
- **Why:** True must not silently select the second problem.

### RunnerTests.test_allocation_task_count_does_not_create_local_ranks

This test aims to verify that distributed workers retain SLURM allocation variables.

- **Test ID:** RU04
- **Given:** A notebook allocation with SLURM_NTASKS=52 and one coordinator.
- **When:** Build the local worker environment.
- **Expect:** SLURM_NTASKS is present in both worker and coordinator environments.
- **Why:** Distributed workers may need scheduler information for diagnostics and configuration.

### RunnerTests.test_slurm_multiple_tasks_can_select_separate_cases

This test aims to verify that multiple SLURM tasks can act as coordinators.

- **Test ID:** RU05
- **Given:** A SLURM step with eight tasks and no distributed rank variables.
- **When:** Check the coordinator environment.
- **Expect:** The environment is accepted.
- **Why:** Different tasks may run different case indices on separate nodes.

### RunnerTests.test_externally_launched_distributed_rank_is_rejected

This test aims to verify that the coordinator rejects externally launched ranks.

- **Test ID:** RU06
- **Given:** An existing LOCAL_RANK environment variable.
- **When:** Check the coordinator environment.
- **Expect:** A ValueError requests one coordinator per case.
- **Why:** Lightning workers must not each launch a separate experiment.

### RunnerTests.test_coordinator_lock_rejects_concurrent_resume

This test aims to verify that only one coordinator can own an existing run.

- **Test ID:** RU07
- **Given:** A run directory already locked by one coordinator.
- **When:** A second coordinator attempts to acquire the lock.
- **Expect:** A RuntimeError reports that the run is in use.
- **Why:** Concurrent resume attempts must not update the same checkpoints.

### RunnerTests.test_best_checkpoint_requires_unambiguous_file

This test aims to verify that best checkpoint selection rejects ambiguity.

- **Test ID:** RU08
- **Given:** Two best-epoch checkpoint files in one run.
- **When:** Select the best checkpoint.
- **Expect:** A ValueError reports that two files were found.
- **Why:** Evaluation must not guess which checkpoint represents the best epoch.

### RunnerTests.test_full_fno_run_selects_only_requested_case

This test aims to verify that a complete FNO run uses the indexed case.

- **Test ID:** RU09
- **Given:** Two generated cases and one CPU training epoch.
- **When:** Run case index one through generation, training and testing.
- **Expect:** Only the second case is generated, with saved status, metrics and checkpoints.
- **Why:** One array task must execute only its assigned problem end to end.

### RunnerTests.test_lsno_pretraining_and_joint_training_finish

This test aims to verify that LSNO pretraining is handed to joint training.

- **Test ID:** RU10
- **Given:** A small LSNO and one epoch for each stage.
- **When:** Run the first case through pretraining, joint training and testing.
- **Expect:** Pretraining and run statuses are completed with separate checkpoints.
- **Why:** The trained warp must be available to the joint training stage.

### RunnerTests.test_cli_runs_all_cases_when_index_is_omitted

This test aims to verify that the command line runs all cases without an index.

- **Test ID:** RU11
- **Given:** A command containing an experiment path but no case index.
- **When:** Run the command-line entry point.
- **Expect:** The all-cases runner receives the experiment path.
- **Why:** A user can run the whole campaign without specifying a problem.

### RunnerTests.test_all_cases_are_run_in_configuration_order

This test aims to verify that all configured cases are passed to the runner.

- **Test ID:** RU31
- **Given:** Two configured cases and no selected run case.
- **When:** Run the complete comparison campaign.
- **Expect:** The runner receives indices zero and one in order.
- **Why:** Every problem must receive its own comparison.

### RunnerTests.test_resume_starts_unfinished_cases_with_saved_revisions

This test aims to verify that resume also starts cases not yet reached.

- **Test ID:** RU32
- **Given:** The first case has a saved plan with source revisions and the second has not started.
- **When:** Resume the complete comparison campaign.
- **Expect:** The first case resumes and the second starts with the saved revisions.
- **Why:** An interrupted multi-problem run must continue without losing provenance.

### RunnerTests.test_all_case_run_rejects_existing_comparison_before_starting

This test aims to verify that a new campaign checks all case destinations first.

- **Test ID:** RU33
- **Given:** The second case already has a comparison directory.
- **When:** Start a new campaign without resume.
- **Expect:** The runner raises an error before starting either case.
- **Why:** Existing results must not be overwritten after earlier cases finish training.

### RunnerTests.test_all_case_resume_requires_an_existing_comparison

This test aims to verify that resume requires a previously started campaign.

- **Test ID:** RU34
- **Given:** A configuration for which no comparison directory exists.
- **When:** Resume the complete campaign.
- **Expect:** A FileNotFoundError is raised.
- **Why:** Resume should not silently start an unrelated new campaign.

### RunnerTests.test_all_case_resume_rejects_inconsistent_revisions

This test aims to verify that resumed cases share source revisions.

- **Test ID:** RU35
- **Given:** Two existing case plans recording different source revisions.
- **When:** Resume the complete campaign.
- **Expect:** A ValueError identifies the inconsistent revisions.
- **Why:** One campaign should not mix different source versions silently.

### RunnerTests.test_all_case_run_rejects_changed_configuration

This test aims to verify that changing the configuration stops the campaign.

- **Test ID:** RU36
- **Given:** A two-case campaign whose configuration changes after the first case.
- **When:** The runner moves to the second case.
- **Expect:** It raises an error before starting the second case.
- **Why:** All problems in a campaign must use the same configured settings.

### RunnerTests.test_two_cpu_workers_train_with_slurm_allocation_variables

This test aims to verify that a SLURM allocation can launch local distributed workers.

- **Test ID:** RU12
- **Given:** Two CPU workers and SLURM_NTASKS=52 in a one-case coordinator.
- **When:** Generate, train and test one FNO case with Lightning DDP.
- **Expect:** The run completes and saves the final checkpoint and test metric.
- **Why:** Allocation task counts must not prevent local multi-device training.

### RunnerTests.test_resume_after_interrupted_evaluation

This test aims to verify that a failed evaluation can resume from the saved checkpoint.

- **Test ID:** RU13
- **Given:** An FNO run interrupted after its training checkpoint is saved.
- **When:** Resume with the same settings and data.
- **Expect:** The run completes with its saved checkpoint and test result.
- **Why:** An interrupted long run should not have to repeat completed training.

### RunnerTests.test_normalized_resume_reuses_saved_statistics

This test aims to verify that normalized resume reuses its saved statistics.

- **Test ID:** RU53
- **Given:** A normalized run interrupted after its training checkpoint was saved.
- **When:** Resume the run with fitting replaced by an error if called.
- **Expect:** The run completes and normalization.json is unchanged.
- **Why:** Resuming must use the original training units instead of refitting them.

### RunnerTests.test_best_checkpoint_is_selected_for_testing

This test aims to verify that the best-validation checkpoint can be selected.

- **Test ID:** RU14
- **Given:** A run configured to test the best checkpoint.
- **When:** Train and evaluate one FNO epoch.
- **Expect:** The saved result identifies a best-epoch checkpoint.
- **Why:** Evaluation must use the explicitly requested checkpoint.

### RunnerTests.test_two_cpu_workers_complete_lsno_pretraining_and_training

This test aims to verify that distributed LSNO training includes pretraining.

- **Test ID:** RU15
- **Given:** A small LSNO and two CPU Lightning workers.
- **When:** Train one pretraining epoch, one joint epoch and test the saved model.
- **Expect:** Both stages complete with their own checkpoints and the test result.
- **Why:** Each local rank must receive the pretrained warp before joint training.

### RunnerTests.test_two_cpu_workers_use_saved_normalization_in_both_stages

This test aims to verify that distributed stages use the saved training scale.

- **Test ID:** RU52
- **Given:** LSNO with max-absolute scaling and two CPU workers.
- **When:** Run transport pretraining, joint training and test evaluation.
- **Expect:** Both checkpoints contain the scale saved in normalization.json.
- **Why:** All distributed workers and stages must use the same fitted units.

### RunnerTests.test_revisions_cannot_change_on_resume

This test aims to verify that resume does not silently change recorded revisions.

- **Test ID:** RU16
- **Given:** A resume request containing a new Datum source revision.
- **When:** Start the runner.
- **Expect:** A ValueError rejects the revision change before loading data.
- **Why:** Resumed work must retain the source provenance of the original run.

### RunnerTests.test_preparation_lock_serializes_matching_cases

This test aims to verify that one preparation cannot be generated concurrently.

- **Test ID:** RU17
- **Given:** One task holding the lock for a Datum preparation.
- **When:** Another task requests the same preparation lock.
- **Expect:** The second task acquires it only after the first releases it.
- **Why:** Two array jobs must not generate into the same directory at once.

### RunnerTests.test_command_line_passes_source_revisions

This test aims to verify that the command line forwards source revisions.

- **Test ID:** RU18
- **Given:** A case index and explicit Datum and operatorbench revisions.
- **When:** Parse the runner command line.
- **Expect:** Both revisions are passed to the experiment coordinator.
- **Why:** Saved provenance should identify the source used by an array job.

### RunnerTests.test_full_sno_run_finishes

This test aims to verify that an SNO case runs through training and testing.

- **Test ID:** RU19
- **Given:** A small SNO model and one CPU training epoch.
- **When:** Run the first configured case.
- **Expect:** The run completes and saves a test result and final checkpoint.
- **Why:** The runner must support the shearlet baseline as well as FNO and LSNO.

### RunnerTests.test_nondivisible_role_is_rejected_before_run_creation

This test aims to verify that incompatible role counts fail before workers start.

- **Test ID:** RU20
- **Given:** Three trajectories in each role and two training devices.
- **When:** Start the first configured case.
- **Expect:** The divisibility error is raised before its run directory is created.
- **Why:** Distributed loaders must not duplicate or drop held-out trajectories.

### RunnerTests.test_worker_rejects_changed_split_before_loading_data

This test aims to verify that a worker detects a changed saved split.

- **Test ID:** RU21
- **Given:** A run whose split.csv changed after its metadata was saved.
- **When:** Start a training worker.
- **Expect:** The worker reports the changed split before loading trajectories.
- **Why:** Every stage must use the same saved data membership.

### RunnerTests.test_distributed_trainer_uses_lightning_environment

This test aims to verify that local DDP explicitly uses LightningEnvironment.

- **Test ID:** RU22
- **Given:** Two CPU workers and inherited SLURM settings for 52 tasks and eight nodes.
- **When:** Construct the joint training trainer.
- **Expect:** Its strategy uses LightningEnvironment for a single-node two-worker run.
- **Why:** An allocation's task counts must not be interpreted as launched GPU ranks.

### RunnerTests.test_fork_strategy_keeps_the_requested_start_method

This test aims to verify that ddp_fork retains its requested start method.

- **Test ID:** RU23
- **Given:** A two-device execution request with strategy ddp_fork.
- **When:** Construct the distributed strategy.
- **Expect:** It uses LightningEnvironment and the fork start method.
- **Why:** Selecting the local environment must not silently replace the launcher mode.

### RunnerTests.test_single_device_auto_avoids_slurm_worker_detection

This test aims to verify that single-device auto mode avoids SLURM rank detection.

- **Test ID:** RU24
- **Given:** A single-device auto run with inherited SLURM task count and rank.
- **When:** Construct the worker environment.
- **Expect:** The worker omits SLURM_NTASKS and SLURM_PROCID while the coordinator retains them.
- **Why:** A local single-device job must not inherit a different SLURM rank.

### RunnerTests.test_distributed_worker_keeps_network_and_cuda_settings

This test aims to verify that distributed workers inherit network and GPU settings.

- **Test ID:** RU25
- **Given:** Explicit CUDA visibility and NCCL, Gloo and thread settings.
- **When:** Construct the distributed worker environment.
- **Expect:** Those settings reach the worker unchanged.
- **Why:** Cluster-specific network and device choices must remain effective.

### RunnerTests.test_unavailable_gpu_fails_before_preparation

This test aims to verify that missing CUDA is reported before data generation.

- **Test ID:** RU26
- **Given:** A run requesting a GPU on a machine without CUDA.
- **When:** Start the experiment coordinator.
- **Expect:** A ValueError reports unavailable CUDA and no data is generated.
- **Why:** A hardware error should not waste time generating an unusable dataset.

### RunnerTests.test_requested_gpu_count_must_be_visible

This test aims to verify that requested GPUs do not exceed visible devices.

- **Test ID:** RU27
- **Given:** Eight requested GPUs with only two visible through CUDA.
- **When:** Check the execution settings.
- **Expect:** A ValueError reports both requested and visible counts.
- **Why:** A job must not begin preparation when its GPU allocation is too small.

### RunnerTests.test_workers_use_a_fresh_local_rendezvous

This test aims to verify that independent jobs do not inherit another rendezvous.

- **Test ID:** RU28
- **Given:** Stale master address, port, node rank and local world-size variables.
- **When:** Construct the distributed worker environment.
- **Expect:** Those rendezvous variables are omitted from the workers.
- **Why:** Each case launches a separate process group on its allocated node.

### RunnerTests.test_nonzero_slurm_task_can_coordinate_a_distinct_case

This test aims to verify that a nonzero SLURM task can coordinate its own case.

- **Test ID:** RU29
- **Given:** SLURM task and array index seven with no external distributed rank.
- **When:** Check the coordinator environment.
- **Expect:** The coordinator is accepted.
- **Why:** Array jobs must independently launch their assigned case on any task index.

### RunnerTests.test_nonzero_slurm_task_can_run_on_one_device

This test aims to verify that a nonzero SLURM task can save a single-device run.

- **Test ID:** RU30
- **Given:** One CPU device and inherited SLURM task count 52 and task rank seven.
- **When:** Train and test a small FNO case.
- **Expect:** The run saves its final checkpoint and test result.
- **Why:** SLURM task rank must not suppress the local rank-zero output.

## test_experiment_files.py

### ExperimentFilesTests.test_run_directory_is_under_selected_preparation

This test aims to verify that create_run places a run under its selected data.

- **Test ID:** EF01
- **Given:** A resolved diffusion case and run name history-10.
- **When:** Create the run.
- **Expect:** The returned path is the preparation's runs/history-10 directory.
- **Why:** Runs for one problem must remain beside the shared data and split.

### ExperimentFilesTests.test_saved_configuration_matches_resolved_settings

This test aims to verify that config.json contains the resolved settings.

- **Test ID:** EF02
- **Given:** Resolved experiment settings with an absolute preparation path.
- **When:** Create a run and read config.json.
- **Expect:** The JSON object equals the supplied settings.
- **Why:** A run must record the settings used to construct its data and model.

### ExperimentFilesTests.test_saved_architecture_matches_supplied_description

This test aims to verify that architecture.json contains the supplied description.

- **Test ID:** EF03
- **Given:** An architecture object identifying LSNO and its width.
- **When:** Create a run and read architecture.json.
- **Expect:** The saved object equals the supplied object.
- **Why:** Model details must remain available after training.

### ExperimentFilesTests.test_run_records_fold_seed_and_case

This test aims to verify that run.json records the selected fold, seed and case.

- **Test ID:** EF04
- **Given:** Case diffusion, fold zero and seed 17.
- **When:** Create a run and inspect its metadata.
- **Expect:** The case, fold and seed match those settings.
- **Why:** These values identify the data partition and training randomness.

### ExperimentFilesTests.test_hashes_identify_preparation_files

This test aims to verify that run.json records the preparation file hashes.

- **Test ID:** EF05
- **Given:** Four preparation files with known bytes.
- **When:** Create a run and inspect the recorded checksums.
- **Expect:** Each SHA-256 matches its actual file bytes.
- **Why:** A resumed run needs to detect a changed manifest or split.

### ExperimentFilesTests.test_unknown_source_revisions_are_null

This test aims to verify that unavailable source revisions remain unknown.

- **Test ID:** EF06
- **Given:** A run created without supplying source revisions.
- **When:** Read its run.json.
- **Expect:** Datum and operatorbench revisions are null.
- **Why:** An unrecorded revision must never be guessed.

### ExperimentFilesTests.test_supplied_source_revisions_are_saved

This test aims to verify that supplied source revisions are recorded.

- **Test ID:** EF07
- **Given:** Explicit revisions abc123 for Datum and def456 for operatorbench.
- **When:** Create a run and read its metadata.
- **Expect:** Both revisions match the supplied values.
- **Why:** Source versions can affect numerical data and model behavior.

### ExperimentFilesTests.test_package_versions_are_recorded

This test aims to verify that runtime version information is saved.

- **Test ID:** EF08
- **Given:** The current Python and package environment.
- **When:** Create a run and read the versions object.
- **Expect:** Python and the six relevant package names are present, with unknown packages as null.
- **Why:** Dependency versions help explain differences between experiments.

### ExperimentFilesTests.test_existing_run_is_not_overwritten

This test aims to verify that an existing run cannot be recreated.

- **Test ID:** EF09
- **Given:** A run containing a saved configuration.
- **When:** Create the same run again.
- **Expect:** FileExistsError is raised and the original config bytes are unchanged.
- **Why:** A repeated command must not destroy an earlier experiment.

### ExperimentFilesTests.test_invalid_json_is_rejected_before_directory_creation

This test aims to verify that unserializable architecture values are rejected before creation.

- **Test ID:** EF10
- **Given:** An architecture containing a nonfinite value.
- **When:** Attempt to create a run.
- **Expect:** A ValueError is raised and no runs directory is created.
- **Why:** Bad metadata must not leave a directory that looks like an experiment.

### ExperimentFilesTests.test_missing_preparation_file_is_rejected

This test aims to verify that run creation requires the saved split file.

- **Test ID:** EF11
- **Given:** A preparation with split.csv missing.
- **When:** Attempt to create a run.
- **Expect:** FileNotFoundError is raised before the runs directory is created.
- **Why:** A run without a saved membership cannot identify its training data.

### ExperimentFilesTests.test_created_status_is_recorded

This test aims to verify that a new run starts in created status.

- **Test ID:** EF12
- **Given:** A newly created experiment run.
- **When:** Read run.json.
- **Expect:** Its status is created.
- **Why:** Creating files must not claim that training has started or finished.

### ExperimentFilesTests.test_status_update_keeps_provenance

This test aims to verify that setting running status preserves run provenance.

- **Test ID:** EF13
- **Given:** A created run with recorded preparation checksums.
- **When:** Change its status to running.
- **Expect:** The status changes and the preparation checksums remain unchanged.
- **Why:** Status updates must not erase the identity of the data.

### ExperimentFilesTests.test_invalid_status_transition_is_rejected

This test aims to verify that a created run cannot be marked completed directly.

- **Test ID:** EF14
- **Given:** A newly created run that has never started.
- **When:** Set its status to completed.
- **Expect:** A ValueError identifies the invalid transition.
- **Why:** The metadata must not claim a finished run without training.

### ExperimentFilesTests.test_failed_run_can_be_marked_running_again

This test aims to verify that a failed run can be restarted explicitly.

- **Test ID:** EF15
- **Given:** A run marked running and then failed.
- **When:** Set its status back to running.
- **Expect:** The recorded status is running.
- **Why:** A runner must be able to resume an interrupted experiment.

### ExperimentFilesTests.test_completion_requires_a_result

This test aims to verify that a completed run has a saved result.

- **Test ID:** EF16
- **Given:** A running experiment without result.json.
- **When:** Mark it completed.
- **Expect:** FileNotFoundError is raised and the status stays running.
- **Why:** Completion must not be recorded before the result is saved.

### ExperimentFilesTests.test_result_is_saved_before_completion

This test aims to verify that a running experiment saves its final result.

- **Test ID:** EF17
- **Given:** A running experiment and a test relative error of 0.2.
- **When:** Save the result and mark the run completed.
- **Expect:** result.json contains the supplied error and the status is completed.
- **Why:** Evaluation results must remain accessible after a successful run.

### ExperimentFilesTests.test_result_cannot_be_overwritten

This test aims to verify that a saved result cannot be replaced silently.

- **Test ID:** EF18
- **Given:** A running experiment with a saved test error of 0.2.
- **When:** Attempt to save a second result with error 0.5.
- **Expect:** FileExistsError is raised and the first result remains unchanged.
- **Why:** Repeated evaluation must not destroy an existing result.

### ExperimentFilesTests.test_pretraining_has_its_own_stage_directory

This test aims to verify that pretraining gets separate status and result files.

- **Test ID:** EF19
- **Given:** A running experiment with no pretraining stage.
- **When:** Create pretraining, start it and save its result.
- **Expect:** Its run.json and result.json are inside the pretraining directory.
- **Why:** Pretraining and joint training must not overwrite each other's records.

### ExperimentFilesTests.test_verify_run_accepts_unchanged_files

This test aims to verify that an unchanged run can pass the resume checks.

- **Test ID:** EF20
- **Given:** A run with its original settings and preparation files.
- **When:** Verify the run using the same settings.
- **Expect:** Verification returns without an error.
- **Why:** An unchanged experiment should be eligible for explicit resume.

### ExperimentFilesTests.test_verify_run_rejects_different_settings

This test aims to verify that resume checks reject changed settings.

- **Test ID:** EF21
- **Given:** A run created with seed 17 and a new configuration with seed 18.
- **When:** Verify the run against the new configuration.
- **Expect:** A ValueError identifies the settings mismatch.
- **Why:** Resuming must not silently change the training experiment.

### ExperimentFilesTests.test_verify_run_detects_changed_split

This test aims to verify that resume checks detect changed split membership.

- **Test ID:** EF22
- **Given:** A run whose saved split.csv is modified after run creation.
- **When:** Verify the run using its original settings.
- **Expect:** A ValueError names split.csv.
- **Why:** A different train/validation/test split would invalidate a resume.

### ExperimentFilesTests.test_verify_run_detects_changed_architecture

This test aims to verify that resume checks detect changed architecture metadata.

- **Test ID:** EF23
- **Given:** A run whose architecture.json is modified after creation.
- **When:** Verify the run using its original settings.
- **Expect:** A ValueError identifies architecture.json.
- **Why:** Resume must not silently use a different model description.

### ExperimentFilesTests.test_unsafe_run_name_is_rejected

This test aims to verify that a run name cannot escape its runs directory.

- **Test ID:** EF24
- **Given:** Resolved settings modified to use the name ../outside.
- **When:** Attempt to create a run.
- **Expect:** A ValueError identifies the run name.
- **Why:** Experiment artifacts must remain under the selected preparation.

### ExperimentFilesTests.test_runs_symlink_is_rejected

This test aims to verify that a runs directory cannot redirect writes elsewhere.

- **Test ID:** EF25
- **Given:** The preparation's runs path is a symbolic link to another directory.
- **When:** Attempt to create a run.
- **Expect:** A ValueError identifies the symbolic link.
- **Why:** An experiment should not unexpectedly write outside its preparation.

### ExperimentFilesTests.test_create_run_with_real_saved_datum_preparation

This test aims to verify that run metadata can identify a real Datum preparation.

- **Test ID:** EF26
- **Given:** Six generated trajectories with three saved disjoint folds.
- **When:** Load the data, create a run and verify its metadata.
- **Expect:** The run is created beside the data and verification succeeds.
- **Why:** The experiment files must work with actual saved simulations.

### ExperimentFilesTests.test_concurrent_creation_allows_only_one_run

This test aims to verify that concurrent creators cannot overwrite the same run.

- **Test ID:** EF27
- **Given:** Two threads attempting to create the same experiment directory.
- **When:** Both creation attempts run concurrently.
- **Expect:** One creates the run and the other receives FileExistsError.
- **Why:** Competing launchers must not silently replace each other's metadata.

### ExperimentFilesTests.test_failed_result_publication_leaves_no_partial_file

This test aims to verify that failed result publication leaves no partial result.

- **Test ID:** EF28
- **Given:** A running experiment and a deliberately failing file publication.
- **When:** Attempt to save its result.
- **Expect:** The error propagates and neither result.json nor a temporary file remains.
- **Why:** A broken write must not appear to be a completed evaluation.

### ExperimentFilesTests.test_failed_status_update_preserves_previous_metadata

This test aims to verify that a failed status update preserves the prior metadata.

- **Test ID:** EF29
- **Given:** A created run and a deliberately failing atomic file replacement.
- **When:** Attempt to set its status to running.
- **Expect:** The error propagates and run.json retains its original bytes.
- **Why:** A failed update must not corrupt the saved provenance.

### ExperimentFilesTests.test_verify_run_detects_modified_configuration_file

This test aims to verify that resume checks detect a modified saved configuration.

- **Test ID:** EF30
- **Given:** A run whose config.json was changed after creation.
- **When:** Verify it with the original settings.
- **Expect:** A ValueError identifies config.json.
- **Why:** A changed record must not be treated as the original configuration.

### ExperimentFilesTests.test_verify_run_rejects_missing_preparation_hash

This test aims to verify that resume checks reject incomplete preparation hashes.

- **Test ID:** EF31
- **Given:** A run record whose split.csv checksum was removed.
- **When:** Verify the run with its original settings.
- **Expect:** A ValueError identifies the incomplete hashes.
- **Why:** A missing checksum must not silently disable split verification.

### ExperimentFilesTests.test_result_requires_running_status

This test aims to verify that results cannot be saved before a run starts.

- **Test ID:** EF32
- **Given:** A newly created run in created status.
- **When:** Attempt to save an evaluation result.
- **Expect:** A ValueError identifies the required running status.
- **Why:** The result must correspond to a stage that was actually started.

### ExperimentFilesTests.test_pretraining_directory_cannot_be_recreated

This test aims to verify that a pretraining stage cannot be recreated.

- **Test ID:** EF33
- **Given:** A running experiment with an existing pretraining stage.
- **When:** Create the pretraining stage a second time.
- **Expect:** FileExistsError is raised.
- **Why:** The stage's prior status and result must not be overwritten.

### ExperimentFilesTests.test_completed_run_cannot_be_reopened

This test aims to verify that a completed experiment cannot be restarted in place.

- **Test ID:** EF34
- **Given:** A run with a saved result and completed status.
- **When:** Attempt to mark it running again.
- **Expect:** A ValueError rejects the transition.
- **Why:** A completed result must remain associated with its finished run.

## test_experiment_config.py

### ExperimentConfigTests.test_example_resolves_data_path

This test aims to verify that preparation paths are relative to the JSON file.

- **Test ID:** EC01
- **Given:** A case path ../runs/diffusion-data in a configuration directory.
- **When:** Load the configuration.
- **Expect:** The case path is the corresponding absolute path.
- **Why:** Running from another working directory must not select another dataset.

### ExperimentConfigTests.test_loading_does_not_create_preparation

This test aims to verify that configuration loading does not generate data.

- **Test ID:** EC02
- **Given:** A case pointing to a missing preparation directory.
- **When:** Load the configuration.
- **Expect:** The preparation directory remains absent.
- **Why:** Inspecting settings must not start expensive simulations.

### ExperimentConfigTests.test_training_defaults_are_explicit

This test aims to verify that omitted training settings use the full-protocol defaults.

- **Test ID:** EC03
- **Given:** Training settings containing only the relative L2 loss.
- **When:** Load the configuration.
- **Expect:** Epoch, optimizer, scheduler, batch, clipping and window defaults are present.
- **Why:** A saved resolved configuration must show the settings used by training.

### ExperimentConfigTests.test_lsno_pretraining_defaults_to_tenth_of_joint_epochs

This test aims to verify that LSNO pretraining defaults to one tenth of joint epochs.

- **Test ID:** EC04
- **Given:** LSNO with 500 joint epochs and an empty pretraining object.
- **When:** Load the configuration.
- **Expect:** Pretraining is enabled for 50 epochs at learning rate 0.001.
- **Why:** The resolved settings must include the default transport stage.

### ExperimentConfigTests.test_fno_pretraining_is_disabled_by_default

This test aims to verify that FNO does not enable transport pretraining.

- **Test ID:** EC05
- **Given:** An FNO model and an empty pretraining object.
- **When:** Load the configuration.
- **Expect:** Pretraining is disabled.
- **Why:** The baseline FNO has no transport module to pretrain.

### ExperimentConfigTests.test_pretraining_requires_lsno

This test aims to verify that transport pretraining cannot be enabled for SNO.

- **Test ID:** EC06
- **Given:** An SNO model with pretraining enabled.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the required LSNO model.
- **Why:** A model without a warp cannot run transport pretraining.

### ExperimentConfigTests.test_model_defaults_are_recorded

This test aims to verify that the resolved model settings include constructor defaults.

- **Test ID:** EC07
- **Given:** An LSNO model with only its required parameters.
- **When:** Load the configuration.
- **Expect:** The result includes its core width, warp settings and resolved shear schedule.
- **Why:** Model defaults affect the architecture and must be recorded.

### ExperimentConfigTests.test_model_history_must_match_rollout

This test aims to verify that model and rollout history lengths agree.

- **Test ID:** EC08
- **Given:** A model history of nine and rollout history of ten.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the history mismatch.
- **Why:** A different channel history cannot be passed to the model.

### ExperimentConfigTests.test_fno_channel_count_must_match_history

This test aims to verify that FNO input channels match the selected history.

- **Test ID:** EC09
- **Given:** Ten history frames and an FNO with nine input channels and one output channel.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the input-channel mismatch.
- **Why:** Each frame in the context must supply the expected field channels.

### ExperimentConfigTests.test_unknown_model_parameter_is_rejected

This test aims to verify that unknown model constructor settings are rejected.

- **Test ID:** EC10
- **Given:** An LSNO model containing the misspelled parameter core_wdth.
- **When:** Load the configuration.
- **Expect:** A TypeError names model.parameters.
- **Why:** A typo must not silently leave the architecture unchanged.

### ExperimentConfigTests.test_unknown_section_setting_is_rejected

This test aims to verify that an unknown training setting is rejected.

- **Test ID:** EC11
- **Given:** The misspelled training key epocs.
- **When:** Load the configuration.
- **Expect:** A ValueError names the unknown key.
- **Why:** A typo must not silently change the training duration.

### ExperimentConfigTests.test_duplicate_json_key_is_rejected

This test aims to verify that duplicate JSON keys are rejected.

- **Test ID:** EC12
- **Given:** A JSON file containing two data keys.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the duplicate key.
- **Why:** Repeated settings must not be silently replaced.

### ExperimentConfigTests.test_nonfinite_json_number_is_rejected

This test aims to verify that nonfinite JSON constants are rejected.

- **Test ID:** EC13
- **Given:** A JSON file containing NaN.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the nonfinite number.
- **Why:** NaN is not a valid reproducible training setting.

### ExperimentConfigTests.test_invalid_training_epochs_are_rejected

This test aims to verify that training epochs must be positive integers.

- **Test ID:** EC14
- **Given:** Epoch counts zero, negative one, true and 1.5.
- **When:** Load each configuration.
- **Expect:** Each is rejected with an error naming training.epochs.
- **Why:** The training duration must be explicit and valid.

### ExperimentConfigTests.test_history_must_leave_a_target

This test aims to verify that the selected frames include a target.

- **Test ID:** EC15
- **Given:** Ten total frames and a history of ten.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the history and frame relationship.
- **Why:** A rollout needs at least one frame after the context.

### ExperimentConfigTests.test_unknown_case_is_rejected

This test aims to verify that a run must select a declared case.

- **Test ID:** EC16
- **Given:** A run selecting a case named wave when only diffusion is declared.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the unknown case.
- **Why:** The runner must not generate or train on an unintended problem.

### ExperimentConfigTests.test_duplicate_preparation_paths_are_rejected

This test aims to verify that distinct cases cannot share a preparation path.

- **Test ID:** EC17
- **Given:** Two differently named cases pointing to the same preparation folder.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the duplicate paths.
- **Why:** A case must not overwrite or silently reuse another case's data.

### ExperimentConfigTests.test_run_name_cannot_escape_directory

This test aims to verify that the run name is one directory component.

- **Test ID:** EC18
- **Given:** Run names containing parent paths or directory separators.
- **When:** Load each configuration.
- **Expect:** Each is rejected.
- **Why:** Artifacts must remain inside the selected preparation's runs directory.

### ExperimentConfigTests.test_invalid_device_count_is_rejected

This test aims to verify that the device count must be positive.

- **Test ID:** EC19
- **Given:** An execution device count of zero.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies execution.devices.
- **Why:** Training cannot allocate zero workers for computation.

### ExperimentConfigTests.test_requested_checkpoint_is_explicit

This test aims to verify that evaluation can select the best saved checkpoint.

- **Test ID:** EC20
- **Given:** A run selecting the best checkpoint for testing.
- **When:** Load the configuration.
- **Expect:** The resolved test_checkpoint remains best.
- **Why:** Evaluation must identify which of the saved weights it uses.

### ExperimentConfigTests.test_result_can_be_serialized_as_json

This test aims to verify that resolved experiment settings are JSON serializable.

- **Test ID:** EC21
- **Given:** The example LSNO configuration with defaults.
- **When:** Serialize its resolved settings and read them back.
- **Expect:** The settings are unchanged.
- **Why:** A runner must be able to save the exact configuration it used.

### ExperimentConfigTests.test_fold_must_exist

This test aims to verify that the selected fold exists in the split.

- **Test ID:** EC22
- **Given:** Ten folds numbered zero through nine and a selected fold of ten.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies the out-of-range fold.
- **Why:** A run must use a defined saved membership.

### ExperimentConfigTests.test_generation_and_loading_workers_are_separate

This test aims to verify that both worker settings are retained independently.

- **Test ID:** EC23
- **Given:** Fifty-two data generation workers and four loading workers.
- **When:** Load the configuration.
- **Expect:** Each section retains its own worker count.
- **Why:** Simulation processes and batch loading processes serve different jobs.

### ExperimentConfigTests.test_example_requests_eight_gpus

This test aims to verify that the example requests eight GPUs.

- **Test ID:** EC35
- **Given:** The unified example configuration.
- **When:** Load the configuration.
- **Expect:** Execution requests the GPU accelerator and eight devices.
- **Why:** Each example job should use all eight GPUs allocated to it.

### ExperimentConfigTests.test_resolved_model_builds_through_existing_loader

This test aims to verify that resolved model settings build an LSNO.

- **Test ID:** EC24
- **Given:** A small LSNO with resolved default constructor settings.
- **When:** Write the model section and load it with the model loader.
- **Expect:** The resulting LSNO has the configured history and grid.
- **Why:** The future runner must be able to pass these settings to the model API.

### ExperimentConfigTests.test_resolved_data_loads_generated_preparation

This test aims to verify that a resolved generated case loads its saved fold.

- **Test ID:** EC25
- **Given:** Six small generated trajectories, three folds and fifty selected frames.
- **When:** Resolve the experiment and load its selected CaseConfig.
- **Expect:** The training role contains two trajectories with fifty 8-by-8 frames.
- **Why:** The runner must pass the resolved declaration through the source loader.

### ExperimentConfigTests.test_model_defaults_keep_original_initialization

This test aims to verify that resolving LSNO defaults preserves its initialized weights.

- **Test ID:** EC26
- **Given:** Identical seeds and an LSNO whose shear schedule is omitted.
- **When:** Construct one model from the original parameters and one from resolved parameters.
- **Expect:** Their initial state dictionaries match.
- **Why:** Recording defaults must not change the model being trained.

### ExperimentConfigTests.test_overflowed_json_number_is_rejected

This test aims to verify that overflowing JSON numbers are rejected.

- **Test ID:** EC27
- **Given:** A JSON number written as 1e999.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies a nonfinite number.
- **Why:** A configuration saved for reproduction must contain finite values.

### ExperimentConfigTests.test_invalid_learning_rate_is_rejected

This test aims to verify that the joint learning rate must be positive and finite.

- **Test ID:** EC28
- **Given:** Learning rates zero, negative one and true.
- **When:** Load each configuration.
- **Expect:** Each raises an error naming training.learning_rate.
- **Why:** Adam must receive a valid explicitly recorded learning rate.

### ExperimentConfigTests.test_invalid_loss_is_rejected

This test aims to verify that training accepts only implemented losses.

- **Test ID:** EC29
- **Given:** An unimplemented training loss named l1.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies training.loss.
- **Why:** The requested optimization objective must exist.

### ExperimentConfigTests.test_pretraining_duration_can_be_overridden

This test aims to verify that an explicit pretraining duration is retained.

- **Test ID:** EC30
- **Given:** Seven pretraining epochs and 500 joint epochs.
- **When:** Load the configuration.
- **Expect:** Pretraining remains set to seven epochs.
- **Why:** An explicit choice must not be replaced with the default of 50.

### ExperimentConfigTests.test_invalid_pretraining_duration_is_rejected

This test aims to verify that pretraining epochs must be positive integers.

- **Test ID:** EC31
- **Given:** Pretraining epoch counts zero, true and 1.5.
- **When:** Load each configuration.
- **Expect:** Each raises an error naming pretraining.epochs.
- **Why:** A stage must not silently run for an invalid duration.

### ExperimentConfigTests.test_negative_loading_workers_are_rejected

This test aims to verify that the number of loading workers is nonnegative.

- **Test ID:** EC32
- **Given:** A data-loading worker count of negative one.
- **When:** Load the configuration.
- **Expect:** A ValueError identifies execution.workers.
- **Why:** The data loader cannot start a negative number of workers.

### ExperimentConfigTests.test_unknown_checkpoint_choice_is_rejected

This test aims to verify that evaluation selects a supported checkpoint.

- **Test ID:** EC33
- **Given:** A test checkpoint named intermediate.
- **When:** Load the configuration.
- **Expect:** A ValueError names run.test_checkpoint.
- **Why:** The runner must know exactly which saved model to evaluate.

### ExperimentConfigTests.test_default_test_checkpoint_is_last

This test aims to verify that final weights are selected for evaluation by default.

- **Test ID:** EC34
- **Given:** A run that does not specify test_checkpoint.
- **When:** Load the configuration.
- **Expect:** test_checkpoint is last.
- **Why:** The full training protocol evaluates its final weights by default.

### ExperimentConfigTests.test_well_paths_resolve_without_reading_data

This test aims to verify that external source paths resolve without HDF5 access.

- **Test ID:** EC36
- **Given:** A Well case whose raw and artifact directories do not exist.
- **When:** Load it with pretraining disabled.
- **Expect:** Both paths are absolute and both directories remain absent.
- **Why:** Configuration inspection must not read, download or create source data.

### ExperimentConfigTests.test_well_pretraining_is_accepted_without_reading_sources

This test aims to verify that LSNO transport pretraining accepts Well declarations.

- **Test ID:** EC37
- **Given:** A generated case and a Well case with global pretraining enabled.
- **When:** Load the experiment while selecting either source kind.
- **Expect:** Pretraining remains enabled and the absent native directory stays absent.
- **Why:** The source format must not prohibit the same model's transport stage.

### ExperimentConfigTests.test_default_selection_uses_first_case_and_its_first_fold

This test aims to verify that omitted run selection follows explicit case ordering.

- **Test ID:** EC38
- **Given:** A first case with folds seven and two and no run case or fold.
- **When:** Load the experiment.
- **Expect:** The run selects diffusion and fold seven.
- **Why:** Saved worker settings must record the exact default membership.

### ExperimentConfigTests.test_case_index_selection_precedes_history_validation

This test aims to verify that CLI case selection precedes model history checks.

- **Test ID:** EC39
- **Given:** Cases with histories ten and two and a model expecting history two.
- **When:** Load with case_index one.
- **Expect:** The second case and its fold three are selected successfully.
- **Why:** A valid selected case must not be checked against the first case's task.

### ExperimentConfigTests.test_case_index_does_not_replace_explicit_incompatible_fold

This test aims to verify that CLI case selection preserves explicit fold intent.

- **Test ID:** EC40
- **Given:** An explicit run fold one and a selected case declaring only fold zero.
- **When:** Load with case_index zero.
- **Expect:** A ValueError reports that run.fold is not selected by the case.
- **Why:** Case selection must not silently choose a different membership.

### ExperimentConfigTests.test_selected_case_revalidates_mutated_fold

This test aims to verify that selected_case rejects an incompatible changed fold.

- **Test ID:** EC41
- **Given:** Resolved settings changed to select fold four outside case.folds.
- **When:** Obtain the selected case for execution.
- **Expect:** A ValueError identifies the incompatible run.fold.
- **Why:** Programmatic orchestration must obey the same membership declaration.

### ExperimentConfigTests.test_case_index_requires_valid_integer

This test aims to verify that case_index denotes one declared case.

- **Test ID:** EC42
- **Given:** Negative, boolean, noninteger and out-of-range case indices.
- **When:** Load the experiment with each index.
- **Expect:** Each raises an error naming case_index.
- **Why:** Invalid selections must not index a different problem implicitly.

### ExperimentConfigTests.test_execution_loader_controls_are_retained

This test aims to verify that resolved execution settings retain batching controls.

- **Test ID:** EC43
- **Given:** Pinned memory, persistent workers, prefetch three and a supported context.
- **When:** Load the experiment.
- **Expect:** All four controls retain their explicit values.
- **Why:** The runner must receive the user's memory and worker choices.

### ExperimentConfigTests.test_pin_memory_requires_boolean

This test aims to verify that pin_memory is an explicit boolean.

- **Test ID:** EC44
- **Given:** Numeric, string and null pin_memory values.
- **When:** Load each experiment.
- **Expect:** Each raises a TypeError naming pin_memory.
- **Why:** Truthy values must not silently enable host-memory pinning.

### ExperimentConfigTests.test_persistent_workers_require_boolean_or_none

This test aims to verify that persistent_workers distinguishes a boolean from its default.

- **Test ID:** EC45
- **Given:** Numeric and string persistent_workers values.
- **When:** Load each experiment.
- **Expect:** Each raises a TypeError naming persistent_workers.
- **Why:** Persistence controls worker lifetime and needs an unambiguous choice.

### ExperimentConfigTests.test_persistent_workers_require_processes

This test aims to verify that persistent workers require a positive worker count.

- **Test ID:** EC46
- **Given:** workers zero and persistent_workers true.
- **When:** Load the experiment.
- **Expect:** A ValueError identifies the unsupported worker combination.
- **Why:** A synchronous loader has no worker processes to retain.

### ExperimentConfigTests.test_prefetch_factor_requires_positive_integer

This test aims to verify that prefetch_factor is a positive batch count.

- **Test ID:** EC47
- **Given:** Zero, negative, boolean and noninteger prefetch values.
- **When:** Load each experiment.
- **Expect:** Each raises an error naming prefetch_factor.
- **Why:** Worker read-ahead memory must have a valid explicit bound.

### ExperimentConfigTests.test_context_requires_available_method

This test aims to verify that execution context names an available start method.

- **Test ID:** EC48
- **Given:** An unsupported multiprocessing context name.
- **When:** Load the experiment.
- **Expect:** A ValueError names multiprocessing_context.
- **Why:** Unsupported process methods must fail before workers are launched.

### ExperimentConfigTests.test_context_requires_workers

This test aims to verify that an explicit process context requires worker processes.

- **Test ID:** EC49
- **Given:** workers zero with an available multiprocessing context.
- **When:** Load the experiment.
- **Expect:** A ValueError names the context and worker requirement.
- **Why:** A synchronous loader must not silently ignore process settings.

### ExperimentConfigTests.test_context_requires_string_or_none

This test aims to verify that the process context uses a string name or default None.

- **Test ID:** EC50
- **Given:** Boolean and integer multiprocessing context values.
- **When:** Load each experiment.
- **Expect:** Each raises a TypeError naming multiprocessing_context.
- **Why:** A truthy value cannot identify a reproducible worker start method.

### ExperimentConfigTests.test_artifacts_cannot_overlap_another_cases_raw_well_data

This test aims to verify that each output path is separated from every raw Well source.

- **Test ID:** EC51
- **Given:** Generated output paths equal to, inside or containing a different case's raw Well root.
- **When:** Load each mixed-source experiment.
- **Expect:** Each configuration is rejected with both case names before files are written.
- **Why:** Generating another problem must never modify a declared external source tree.

### ExperimentConfigTests.test_artifact_symlink_cannot_alias_another_raw_well_root

This test aims to verify that cross-case raw-path protection resolves symlink aliases.

- **Test ID:** EC52
- **Given:** A generated artifact directory through a symlink into another case's raw Well root.
- **When:** Load the mixed-source experiment.
- **Expect:** A ValueError identifies the cross-case overlap and the output child remains absent.
- **Why:** Different path spellings must not bypass raw source isolation.

### ExperimentConfigTests.test_explicit_training_window_policy_is_saved

This test aims to verify that resolved settings retain the training window policy.

- **Test ID:** EC53
- **Given:** Fifty selected frames, history ten, rollout length ten and stride three.
- **When:** Load the experiment and load its resolved settings again.
- **Expect:** Both loads retain rollout_steps ten and window_stride three.
- **Why:** Workers and resume verification must use the exact requested window starts.

### ExperimentConfigTests.test_training_rollout_length_requires_positive_integer_or_none

This test aims to verify that training rollout length rejects unusable horizons.

- **Test ID:** EC54
- **Given:** Rollout lengths zero, negative one, true, 1.5 and the string ten.
- **When:** Load each experiment.
- **Expect:** Each fails with an error naming training.rollout_steps.
- **Why:** Every training window must predict a positive integral number of frames.

### ExperimentConfigTests.test_training_window_stride_requires_positive_integer

This test aims to verify that training window stride rejects invalid starts.

- **Test ID:** EC55
- **Given:** Strides zero, negative one, true, 1.5 and None.
- **When:** Load each experiment.
- **Expect:** Each fails with an error naming training.window_stride.
- **Why:** A deterministic window sequence needs a positive integral start increment.

### ExperimentConfigTests.test_training_rollout_may_equal_all_remaining_frames

This test aims to verify that a full-prefix training horizon remains valid.

- **Test ID:** EC56
- **Given:** Fifty selected frames, history ten and rollout length forty.
- **When:** Load the experiment.
- **Expect:** The explicit forty-step horizon is retained.
- **Why:** Configurable windows must still support one complete trajectory forecast.

### ExperimentConfigTests.test_training_rollout_must_fit_every_declared_case

This test aims to verify that every case can supply the shared training horizon.

- **Test ID:** EC57
- **Given:** Selected diffusion has forty targets and an unselected Well case has five.
- **When:** Load a global ten-step training horizon with pretraining disabled.
- **Expect:** A ValueError names the Well case and its available five frames.
- **Why:** A campaign must reject incompatible later cases before starting any source work.

### ExperimentConfigTests.test_comparison_rollout_must_fit_every_declared_case

This test aims to verify that comparison loading validates training horizon capacity.

- **Test ID:** EC58
- **Given:** A model comparison with fifty frames, history ten and rollout forty-one.
- **When:** Load its configuration without preparing data.
- **Expect:** A ValueError identifies diffusion and its forty available target frames.
- **Why:** Comparison campaigns must enforce the same window contract as single-model runs.

## test_pretraining.py

### WindowTests.test_pretraining_rejects_invalid_batch_size

This test aims to verify that pretraining requires positive integer batch sizes.

- **Test ID:** PT37
- **Given:** Batch sizes zero, negative one, True and 1.5.
- **When:** Set up training windows using each declared batch size.
- **Expect:** Each value raises TypeError or ValueError naming batch_size.
- **Why:** Direct window setup must retain batching validation without building rollout loaders.

### WindowTests.test_pretraining_rejects_invalid_worker_count

This test aims to verify that pretraining requires nonnegative integer worker counts.

- **Test ID:** PT38
- **Given:** Worker counts negative one, True and 1.5.
- **When:** Set up training windows using each declared worker count.
- **Expect:** Each value raises TypeError or ValueError naming workers.
- **Why:** Window loading must reject malformed execution settings before creating workers.

### WindowTests.test_pretraining_rejects_invalid_sampler_seed

This test aims to verify that pretraining requires a nonnegative integer seed.

- **Test ID:** PT39
- **Given:** Sampler seeds negative one, True and 1.5.
- **When:** Set up training windows using each declared seed.
- **Expect:** Each value raises TypeError or ValueError naming seed.
- **Why:** The window permutation must retain its explicit reproducible seed contract.

### WindowTests.test_pretraining_windows_use_saved_datum_training_role

This test aims to verify that pretraining consumes a saved Datum training role.

- **Test ID:** PT36
- **Given:** Six generated trajectories in three saved disjoint roles with 50 frames.
- **When:** Prepare and inspect the training windows.
- **Expect:** The dataset has 80 windows and its first pair matches the saved training trajectory.
- **Why:** Real generated data must enter pretraining without replacing its split or frame order.

### WindowTests.test_different_epochs_reshuffle_training_windows

This test aims to verify that pretraining changes its permutation between epochs.

- **Test ID:** PT27
- **Given:** Eight training windows and seed 17.
- **When:** Inspect the sampler at epochs zero and one.
- **Expect:** The orders differ.
- **Why:** Teacher-forced training reshuffles its windows each epoch.

### WindowTests.test_pretraining_keeps_partial_batch

This test aims to verify that pretraining retains its last partial batch.

- **Test ID:** PT28
- **Given:** Eight training windows and batch size three.
- **When:** Iterate the pretraining loader.
- **Expect:** Batch sizes are three, three and two.
- **Why:** Every teacher-forced pair must be available in each epoch.

### WindowTests.test_all_windows_match_training_frames

This test aims to verify that pretraining indexes every valid training window.

- **Test ID:** PT01
- **Given:** Four training trajectories with four frames and a two-frame history.
- **When:** Inspect each indexed window in trajectory and time order.
- **Expect:** Each context and next frame match the corresponding training trajectory slice.
- **Why:** Teacher-forced pairs must include every valid starting time without crossing trajectories.

### WindowTests.test_validation_and_test_values_are_not_used

This test aims to verify that pretraining windows draw values only from training trajectories.

- **Test ID:** PT02
- **Given:** Train, validation and test trajectories with different encoded record values.
- **When:** Inspect the dataset's source trajectories.
- **Expect:** They match the training role and contain no validation or test record values.
- **Why:** Pretraining on held-out trajectories would leak evaluation data.

### WindowTests.test_fifty_frames_create_forty_windows_per_trajectory

This test aims to verify that pretraining creates the expected number of windows.

- **Test ID:** PT03
- **Given:** Four training trajectories with 50 frames and a ten-frame history.
- **When:** Build the window dataset.
- **Expect:** It contains 160 samples.
- **Why:** Each trajectory has one one-step target for each of its final 40 frames.

### WindowTests.test_epoch_shuffle_is_reproducible

This test aims to verify that pretraining reproduces a seeded window permutation.

- **Test ID:** PT04
- **Given:** Two window samplers with seed 17 at epoch three.
- **When:** Compare their index orders.
- **Expect:** The permutations match.
- **Why:** A fixed seed and epoch must reproduce the pretraining order.

### WindowTests.test_distributed_windows_are_disjoint_and_complete

This test aims to verify that eight ranks partition every pretraining window once.

- **Test ID:** PT05
- **Given:** Four training trajectories producing eight windows and eight ranks.
- **When:** Combine the eight sampler index lists at one epoch.
- **Expect:** Each window index from zero through seven appears exactly once.
- **Why:** Distributed pretraining must not repeat or drop a teacher-forced pair.

### WindowTests.test_nondivisible_windows_are_padded

This test aims to verify that distributed pretraining pads an uneven window count.

- **Test ID:** PT06
- **Given:** Six train windows and four ranks.
- **When:** Interleave all four rank assignments in their shared global order.
- **Expect:** Every original index appears before two repeated prefix assignments.
- **Why:** Equal rank lengths must synchronize optimization without dropping training windows.

### WindowTests.test_generated_source_case_uses_all_one_step_starts

This test aims to verify that pretraining unwraps an eager generated SourceCase.

- **Test ID:** PT42
- **Given:** Two saved generated training trajectories, three frames and history one.
- **When:** Build pretraining data directly from the SourceCase.
- **Expect:** Four windows with each saved frame followed by exactly its next frame.
- **Why:** Generated and external sources must share the same teacher-forced objective.

### WindowTests.test_lazy_setup_never_reads_trajectory_values

This test aims to verify that pretraining setup uses lazy membership metadata only.

- **Test ID:** PT43
- **Given:** A real local Well SourceCase and trajectory reads that deliberately fail.
- **When:** Set up one-step pretraining windows.
- **Expect:** Setup succeeds with four windows and no trajectory access.
- **Why:** Setup must neither materialize the collection nor inspect held-out values.

### WindowTests.test_lazy_iteration_reads_only_training_role

This test aims to verify that lazy pretraining never fetches held-out trajectories.

- **Test ID:** PT44
- **Given:** Official Well roles with held-out access configured to fail immediately.
- **When:** Consume every pretraining batch.
- **Expect:** Only training datasets are accessed and all four one-step windows are returned.
- **Why:** External-source pretraining must preserve official membership without leakage.

### WindowTests.test_static_fields_follow_each_training_window

This test aims to verify that eager pretraining retains per-trajectory conditioning.

- **Test ID:** PT45
- **Given:** Separate role geometry tensors and two starting windows per training trajectory.
- **When:** Fetch every pretraining window directly.
- **Expect:** Each sample includes the unchanged geometry of its training trajectory.
- **Why:** Stationary inputs must stay paired with their source across shifted histories.

### WindowTests.test_loader_controls_reach_common_builder

This test aims to verify that pretraining forwards every loader execution control.

- **Test ID:** PT46
- **Given:** Explicit worker, pinning, persistence, prefetch, context and rank settings.
- **When:** Set up pretraining with the common eager builder captured.
- **Expect:** All controls arrive unchanged, with one-step targets and stride one.
- **Why:** Lazy and eager pretraining need the same configurable transfer and worker behavior.

### WindowTests.test_overlapping_groups_are_rejected

This test aims to verify that pretraining rejects a train group shared with validation.

- **Test ID:** PT07
- **Given:** A validation record declared in a training scientific group.
- **When:** Set up pretraining data.
- **Expect:** A ValueError identifies the overlapping groups.
- **Why:** A held-out fragment of a training trajectory is data leakage.

### PretrainingTests.test_static_pretraining_normalizes_only_dynamic_fields

This test aims to verify that normalized pretraining preserves static model inputs.

- **Test ID:** PT47
- **Given:** Zero transport, histories two, next targets four, scale two and a binary mask.
- **When:** Compute the one-step MSE and capture the actual LSNO input.
- **Expect:** Dynamic inputs are one, the mask is unchanged and normalized loss is one.
- **Why:** Geometry must condition transport without entering the forecast scale or target loss.

### PretrainingTests.test_pretraining_rejects_malformed_batch_structure

This test aims to verify that pretraining rejects ambiguous batch fields.

- **Test ID:** PT48
- **Given:** A batch missing its target, with an extra fourth tensor, or mapping form.
- **When:** Compute a transport pretraining step.
- **Expect:** ValueError names context, targets and optional static fields.
- **Why:** Unexpected batch structure must not silently discard scientific inputs.

### PretrainingTests.test_nonfinite_backward_stops_before_optimizer_update

This test aims to verify that transport pretraining rejects nonfinite gradients before updating weights.

- **Test ID:** PT41
- **Given:** A real LSNO with finite predictions and a warp gradient hook returning NaN or infinity.
- **When:** Fit one transport-pretraining batch with Adam.
- **Expect:** A gradient error identifies the warp projection and every model parameter remains unchanged.
- **Why:** A finite forward loss must not allow a bad backward pass to corrupt the checkpoint or joint model.

### PretrainingTests.test_pretraining_logs_each_objective_component

This test aims to verify that pretraining logs its objective components consistently.

- **Test ID:** PT40
- **Given:** Two constant histories at two, next frames at four and zero initial transport.
- **When:** Compute one MSE pretraining step and capture its epoch metrics.
- **Expect:** Loss and task are four, velocity is zero, and all metrics use synchronized batch-weighted epochs.
- **Why:** Consolidated logging must preserve the scientific values and distributed reduction settings.

### PretrainingTests.test_invalid_pretraining_epoch_count_is_rejected

This test aims to verify that make_pretrainer requires a positive integer duration.

- **Test ID:** PT29
- **Given:** Zero, negative, boolean and fractional pretraining epoch counts.
- **When:** Create a pretrainer with each count.
- **Expect:** Each raises an error identifying pretrain_epochs.
- **Why:** A pretraining run must have an explicit, valid duration.

### PretrainingTests.test_invalid_joint_epoch_count_is_rejected

This test aims to verify that make_pretrainer requires valid joint epochs.

- **Test ID:** PT30
- **Given:** Zero, negative, boolean and fractional joint epoch counts.
- **When:** Create a pretrainer with each count.
- **Expect:** Each raises an error identifying joint_epochs.
- **Why:** The default transport duration is calculated from the joint duration.

### PretrainingTests.test_small_joint_budget_still_has_one_pretraining_epoch

This test aims to verify that the default pretraining budget is at least one epoch.

- **Test ID:** PT31
- **Given:** A nine-epoch joint-training budget and no pretraining override.
- **When:** Create a pretrainer.
- **Expect:** Its epoch budget is one.
- **Why:** The default stage duration cannot round down to zero.

### PretrainingTests.test_unknown_pretraining_loss_is_rejected

This test aims to verify that pretraining rejects an unknown loss name.

- **Test ID:** PT32
- **Given:** An LSNO and an unrecognized loss name.
- **When:** Construct a pretraining module.
- **Expect:** A ValueError lists the supported losses.
- **Why:** A configuration typo must not silently select another objective.

### PretrainingTests.test_invalid_pretraining_learning_rate_is_rejected

This test aims to verify that pretraining requires a positive finite learning rate.

- **Test ID:** PT33
- **Given:** Zero, negative, infinite, boolean and string learning rates.
- **When:** Construct a pretraining module with each rate.
- **Expect:** Each raises an error identifying learning_rate.
- **Why:** Adam must receive an explicit usable learning rate.

### PretrainingTests.test_pretrainer_rejects_already_warp_only_model

This test aims to verify that pretraining rejects an LSNO already in warp-only mode.

- **Test ID:** PT34
- **Given:** An LSNO with warp_only already true.
- **When:** Construct a pretraining module.
- **Expect:** A ValueError requires warp_only=False initially.
- **Why:** The pretrainer must own the transition into and out of transport-only mode.

### PretrainingTests.test_pretrainer_requires_trainable_warp

This test aims to verify that pretraining rejects a fully frozen warp.

- **Test ID:** PT35
- **Given:** An LSNO whose warp parameters are all frozen.
- **When:** Construct a pretraining module.
- **Expect:** A ValueError requires trainable warp parameters.
- **Why:** A fully frozen transport model cannot learn during pretraining.

### PretrainingTests.test_pretraining_rejects_model_after_joint_handoff

This test aims to verify that a completed pretrainer cannot run in joint mode.

- **Test ID:** PT24
- **Given:** A pretraining module whose model was restored for joint training.
- **When:** Attempt another transport pretraining step.
- **Expect:** A ValueError requires warp_only=True.
- **Why:** The transport optimizer must not silently run the shearlet core.

### PretrainingTests.test_distributed_pretraining_can_continue_to_joint_training

This test aims to verify that a distributed pretrained model can train jointly.

- **Test ID:** PT25
- **Given:** An LSNO pretrained with two CPU workers.
- **When:** Restore it and run a two-worker joint-training epoch.
- **Expect:** At least one shearlet-core parameter changes.
- **Why:** The handoff must restore trainability after distributed pretraining.

### PretrainingTests.test_pretraining_checkpoint_resume_matches_uninterrupted_run

This test aims to verify that a pretraining checkpoint resumes the same run.

- **Test ID:** PT22
- **Given:** Identical LSNO models and two epochs of seeded training windows.
- **When:** Train one model continuously and resume the other after epoch one.
- **Expect:** Their warp parameters agree.
- **Why:** Resuming must restore the transport optimizer and epoch shuffle.

### PretrainingTests.test_joint_training_updates_core_after_pretraining

This test aims to verify that the pretrained model can proceed to joint training.

- **Test ID:** PT23
- **Given:** An LSNO after one transport-only training epoch.
- **When:** Restore the joint model and train one rollout epoch.
- **Expect:** At least one core parameter changes during joint training.
- **Why:** The stage handoff must re-enable the shearlet core and a fresh optimizer.

### PretrainingTests.test_two_rank_pretraining_synchronizes_warp

This test aims to verify that two Lightning workers synchronize warp parameters.

- **Test ID:** PT21
- **Given:** A small LSNO and two disjoint CPU window shards.
- **When:** Run a distributed transport-only epoch.
- **Expect:** Every warp parameter agrees across the two ranks.
- **Why:** All workers must finish pretraining with the same transport model.

### PretrainingTests.test_stream_bias_shift_leaves_velocity_unchanged_within_precision

This test aims to verify that a small constant stream bias does not change velocity.

- **Test ID:** PT20
- **Given:** An LSNO warp and its predicted velocity on a spatial field.
- **When:** Add 0.001 to the final stream-function bias.
- **Expect:** The velocities agree within float32 tolerance.
- **Why:** A constant stream offset vanishes under differentiation, apart from roundoff.

### PretrainingTests.test_only_warp_parameters_are_optimized

This test aims to verify that transport pretraining configures Adam for the warp only.

- **Test ID:** PT08
- **Given:** An LSNO and a transport-pretraining module.
- **When:** Inspect the optimizer's parameter groups.
- **Expect:** Their parameters are exactly the model's warp parameters.
- **Why:** The shearlet core must not be updated during transport pretraining.

### PretrainingTests.test_pretraining_uses_adam_without_weight_decay

This test aims to verify that transport pretraining uses the reference optimizer settings.

- **Test ID:** PT09
- **Given:** An LSNO pretrainer with learning rate 0.002.
- **When:** Inspect its optimizer.
- **Expect:** It is Adam with learning rate 0.002 and zero weight decay.
- **Why:** Pretraining uses a separate optimizer without a weight decay penalty.

### PretrainingTests.test_pretraining_objective_matches_reference

This test aims to verify that pretraining computes task loss plus velocity penalty.

- **Test ID:** PT10
- **Given:** An LSNO, two teacher-forced windows and their next-frame targets.
- **When:** Compare the pretrainer's objective with the reference step formula.
- **Expect:** The scalar losses agree.
- **Why:** Pretraining must not include a second alignment loss or a different reduction.

### PretrainingTests.test_default_pretraining_is_fifty_epochs

This test aims to verify that the default pretraining duration is 50 epochs.

- **Test ID:** PT11
- **Given:** A pretrainer for the default 500 joint epochs.
- **When:** Inspect its epoch budget.
- **Expect:** It runs 50 epochs.
- **Why:** The default transport stage uses one tenth of joint epochs.

### PretrainingTests.test_pretrainer_disables_gradient_clipping

This test aims to verify that the pretrainer disables gradient clipping.

- **Test ID:** PT26
- **Given:** A pretrainer with default settings.
- **When:** Inspect its clipping threshold.
- **Expect:** The threshold is zero.
- **Why:** The transport-only optimizer does not clip gradients in the full recipe.

### PretrainingTests.test_explicit_pretraining_epoch_count_is_used

This test aims to verify that make_pretrainer accepts an explicit epoch count.

- **Test ID:** PT12
- **Given:** A requested pretraining duration of three epochs.
- **When:** Create the pretrainer.
- **Expect:** Its epoch budget is three.
- **Why:** The number of transport-only epochs must be configurable.

### PretrainingTests.test_joint_model_restores_original_core_trainability

This test aims to verify that joint_model restores each core parameter's trainability.

- **Test ID:** PT13
- **Given:** An LSNO with one core parameter already frozen before pretraining.
- **When:** Enter pretraining and then request the joint model.
- **Expect:** The original per-parameter requires_grad flags are restored.
- **Why:** Pretraining must not undo the caller's intentional freezing choices.

### PretrainingTests.test_joint_model_disables_warp_only

This test aims to verify that joint_model leaves transport-only mode.

- **Test ID:** PT14
- **Given:** An LSNO pretraining module in warp-only mode.
- **When:** Request the model for joint training.
- **Expect:** The same model has warp_only=False and can be passed to RolloutTraining.
- **Why:** Joint training must evaluate the shearlet correction again.

### PretrainingTests.test_non_lagrangian_model_is_rejected

This test aims to verify that transport pretraining rejects models without a warp.

- **Test ID:** PT15
- **Given:** A standard FNO baseline.
- **When:** Construct a transport-pretraining module.
- **Expect:** A TypeError requires an LSNO.
- **Why:** A model without transport cannot perform this stage.

### PretrainingTests.test_one_epoch_matches_reference_optimizer_update

This test aims to verify that one pretraining update matches the reference.

- **Test ID:** PT16
- **Given:** Identical LSNO models and the same explicit shared-loader window order.
- **When:** Run one teacher-forced pretraining epoch in each implementation.
- **Expect:** Corresponding warp parameters agree within float32 tolerance.
- **Why:** The reference defines the transport-stage objective and Adam update; identical order also prevents roundoff differences in the constant stream gauge.

### PretrainingTests.test_pretraining_does_not_update_core_parameters

This test aims to verify that transport pretraining leaves the shearlet core unchanged.

- **Test ID:** PT17
- **Given:** A small LSNO and an epoch of teacher-forced windows.
- **When:** Run transport-only pretraining.
- **Expect:** Every core parameter equals its value before training.
- **Why:** The core belongs to the later joint-training stage.

### PretrainingTests.test_pretraining_updates_warp_parameters

This test aims to verify that transport pretraining updates the warp.

- **Test ID:** PT18
- **Given:** A small LSNO and teacher-forced training windows.
- **When:** Run one epoch of transport-only pretraining.
- **Expect:** At least one warp parameter differs from its initial value.
- **Why:** The pretraining stage must actually optimize transport.

### PretrainingTests.test_two_rank_pretraining_matches_single_rank_predictions

This test aims to verify that two-rank pretraining matches single-rank predictions.

- **Test ID:** PT19
- **Given:** Identical LSNO models, training windows and a global batch size of four.
- **When:** Train for two epochs with one rank and with two CPU ranks.
- **Expect:** Their transported predictions agree within float32 tolerance.
- **Why:** Distributed gradient reductions should produce an equivalent learned transport.

## test_training.py

### TrainingTests.test_nonfinite_gradient_identifies_parameter

This test aims to verify that the gradient check identifies a nonfinite parameter gradient.

- **Test ID:** TR19
- **Given:** A model whose weight gradient contains NaN.
- **When:** Check its gradients before an optimizer update.
- **Expect:** The error names the weight and the number of nonfinite values.
- **Why:** A bad backward pass should be traced before it corrupts model weights.

### TrainingTests.test_gradient_norm_overflow_is_rejected

This test aims to verify that the gradient check rejects an overflowing norm.

- **Test ID:** TR20
- **Given:** A weight gradient with finite values whose float32 norm overflows.
- **When:** Check its gradients before an optimizer update.
- **Expect:** The error names the weight and reports zero nonfinite values.
- **Why:** An infinite clipping norm can corrupt weights even when entries are finite.

### TrainingTests.test_finite_gradients_are_unchanged_by_check

This test aims to verify that checking finite gradients does not modify them.

- **Test ID:** TR21
- **Given:** A model with a finite weight gradient.
- **When:** Check its gradients before an optimizer update.
- **Expect:** The gradient retains its original value.
- **Why:** Diagnostic validation must not change a valid training update.

### TrainingTests.test_training_stops_before_update_for_nonfinite_backward

This test aims to verify that Lightning stops before applying a nonfinite gradient.

- **Test ID:** TR22
- **Given:** A model with finite forward predictions and a backward pass returning NaN.
- **When:** Train one joint rollout batch.
- **Expect:** Training reports the bad weight gradient and leaves its weight unchanged.
- **Why:** Finite predictions and loss do not guarantee a safe optimizer update.

### TrainingTests.test_two_rank_training_stops_for_one_rank_nonfinite_gradient

This test aims to verify that distributed training stops on a nonfinite gradient.

- **Test ID:** TR23
- **Given:** Two training ranks and a backward pass that returns NaN on rank one.
- **When:** Train one batch with distributed gradient averaging.
- **Expect:** Training raises an error identifying the nonfinite gradient.
- **Why:** A bad gradient on one device must not silently corrupt all model replicas.

### TrainingTests.test_training_logs_each_loss_component_per_step

This test aims to verify that Lightning reports each training loss component.

- **Test ID:** TR18
- **Given:** A transport-style model and a single training batch.
- **When:** Train one batch and inspect its epoch metrics.
- **Expect:** Task, weighted alignment and weighted velocity means match direct calculations.
- **Why:** Logged components should expose the quantities making up the objective.

### TrainingTests.test_actual_operator_checkpoints_restore_predictions

This test aims to verify that saved Lightning weights restore each operator model.

- **Test ID:** TR15
- **Given:** Small FNO, SNO and LSNO models after one training epoch.
- **When:** Restore each saved state into a fresh training module.
- **Expect:** Its rollout predictions match the trained model.
- **Why:** Checkpoints must support later evaluation of all model variants.

### TrainingTests.test_trainer_defaults_to_500_epochs

This test aims to verify that make_trainer defaults to 500 epochs.

- **Test ID:** TR16
- **Given:** A CPU trainer created without overriding its epoch count.
- **When:** Inspect its epoch budget.
- **Expect:** The epoch budget is 500.
- **Why:** The requested training duration must reach Lightning.

### TrainingTests.test_trainer_defaults_to_norm_clipping

This test aims to verify that make_trainer clips gradient norm at 10.

- **Test ID:** TR17
- **Given:** A CPU trainer created without overriding its clipping threshold.
- **When:** Inspect its gradient clipping settings.
- **Expect:** The threshold is 10 and the algorithm is norm clipping.
- **Why:** The reference training recipe clips the global gradient norm.

### TrainingTests.test_two_rank_updates_match_single_rank_for_same_global_batch

This test aims to verify that two-rank updates match one-rank updates.

- **Test ID:** TR13
- **Given:** The same model, data, seed and global batch size of two.
- **When:** Train for two epochs with one CPU rank and then two CPU ranks.
- **Expect:** The final model weights agree within float32 tolerance.
- **Why:** Distributed gradient averaging must preserve the global-batch objective.

### TrainingTests.test_two_rank_validation_matches_single_rank

This test aims to verify that distributed validation reduces over all held-out samples.

- **Test ID:** TR14
- **Given:** Identical models and the same validation trajectories split across one or two ranks.
- **When:** Perform validation without training.
- **Expect:** The reported full relative L2 metrics agree.
- **Why:** Distributed metric reduction must not bias the validation result.

### TrainingTests.test_metrics_files_are_preserved_on_resume

This test aims to verify that resuming training preserves earlier CSV metrics.

- **Test ID:** TR11
- **Given:** A completed one-epoch run and its checkpoint in an experiment folder.
- **When:** Resume training for a second epoch in the same folder.
- **Expect:** Separate CSV metric files exist for the original and resumed sessions.
- **Why:** Resuming must not silently erase the earlier loss history.

### TrainingTests.test_two_rank_training_accepts_all_operator_models

This test aims to verify that two Lightning ranks can train each operator model.

- **Test ID:** TR12
- **Given:** Small FNO, SNO and LSNO models and disjoint trajectory shards.
- **When:** Train each model for one epoch on two CPU workers.
- **Expect:** Every corresponding real or complex model parameter is synchronized.
- **Why:** Distributed training must work for the actual spectral layers, not only scalar models.

### TrainingTests.test_training_update_matches_direct_rollout

This test aims to verify that Lightning training performs the expected rollout update.

- **Test ID:** TR01
- **Given:** Identical scalar models, one shuffled batch and the same Adam settings.
- **When:** Perform one Lightning update and one direct rollout-loss update.
- **Expect:** The resulting weights agree.
- **Why:** Wiring the rollout into Lightning must preserve the training objective.

### TrainingTests.test_lightning_objective_includes_alignment_and_velocity

This test aims to verify that Lightning includes alignment and velocity in its objective.

- **Test ID:** TR02
- **Given:** Identical transport-style models with nonzero alignment and velocity weights.
- **When:** Compare Lightning's objective with the direct joint-loss calculation.
- **Expect:** Both loss values agree.
- **Why:** Lagrangian joint training must include its configured transport penalties.

### TrainingTests.test_step_lr_updates_after_each_epoch

This test aims to verify that Lightning applies StepLR after training epochs.

- **Test ID:** TR03
- **Given:** A scheduler that halves the learning rate every epoch.
- **When:** Train for two epochs starting at 0.001.
- **Expect:** The optimizer learning rate is 0.00025.
- **Why:** The full training schedule steps once per epoch rather than per batch.

### TrainingTests.test_validation_relative_error_uses_saved_validation_trajectories

This test aims to verify that Lightning validation evaluates the validation role.

- **Test ID:** TR04
- **Given:** Validation trajectories distinct from the training trajectories.
- **When:** Run one validation pass and compute the same rollout metric directly.
- **Expect:** The reported full relative L2 agrees with the direct validation result.
- **Why:** Validation metrics must not use the training or test trajectories.

### TrainingTests.test_test_relative_error_uses_saved_test_trajectories

This test aims to verify that Lightning test evaluates the test role.

- **Test ID:** TR05
- **Given:** Test trajectories distinct from the validation trajectories.
- **When:** Run one test pass and compute the same rollout metric directly.
- **Expect:** The reported full relative L2 agrees with the direct test result.
- **Why:** Final evaluation must use only held-out test data.

### TrainingTests.test_latest_checkpoint_and_csv_are_saved

This test aims to verify that make_trainer saves the latest checkpoint and metrics.

- **Test ID:** TR06
- **Given:** A one-epoch CPU training run in a temporary experiment directory.
- **When:** Fit the model with make_trainer.
- **Expect:** A last checkpoint and CSV metrics file exist inside the directory.
- **Why:** Training state and losses must be available after the process ends.

### TrainingTests.test_checkpoint_resumes_optimizer_and_scheduler

This test aims to verify that the latest checkpoint resumes optimizer and scheduler state.

- **Test ID:** TR07
- **Given:** A one-epoch checkpoint and an identical two-epoch uninterrupted run.
- **When:** Resume the checkpoint for its second epoch.
- **Expect:** Final weights and learning rates match the uninterrupted run.
- **Why:** Resuming must not restart the optimizer or change the learning-rate schedule.

### TrainingTests.test_joint_training_rejects_warp_only_model

This test aims to verify that joint training rejects a model left in transport-only mode.

- **Test ID:** TR08
- **Given:** A model whose warp_only flag is true.
- **When:** Construct the joint-training module.
- **Expect:** A ValueError identifies warp_only.
- **Why:** Joint training must not silently leave the operator core unused.

### TrainingTests.test_unknown_loss_is_rejected

This test aims to verify that joint training rejects an unknown loss name.

- **Test ID:** TR09
- **Given:** A scalar model and an unrecognized loss name.
- **When:** Construct the training module.
- **Expect:** A ValueError lists the available losses.
- **Why:** A configuration typo must not silently select another objective.

### TrainingTests.test_two_rank_training_shards_and_synchronizes

This test aims to verify that two Lightning workers shard data and synchronize updates.

- **Test ID:** TR10
- **Given:** Four training trajectories, two CPU ranks and two epochs.
- **When:** Train with a rank-aware data module and record sampler indices and weights.
- **Expect:** Each epoch covers every trajectory once and the ranks finish with equal weights.
- **Why:** Distributed training must not repeat samples or diverge between workers.

## test_batches.py

### BatchTests.test_saved_datum_case_produces_matching_validation_batches

This test aims to verify that make_loaders batches a prepared Datum case.

- **Test ID:** BT28
- **Given:** Six generated trajectories saved in three disjoint roles.
- **When:** Load the case and read its validation batch.
- **Expect:** Context and targets match the saved validation trajectories in order.
- **Why:** The batch API must consume actual Datum data without changing its roles or frames.

### BatchTests.test_missing_identity_is_rejected

This test aims to verify that make_loaders requires an identity for each trajectory.

- **Test ID:** BT22
- **Given:** Eight train trajectories and seven train record IDs.
- **When:** Build loaders.
- **Expect:** A ValueError identifies the train identity count.
- **Why:** Leakage checks need an identity for every sample.

### BatchTests.test_duplicate_record_in_one_role_is_rejected

This test aims to verify that make_loaders rejects repeated record IDs within a role.

- **Test ID:** BT23
- **Given:** Two training trajectories with the same record ID.
- **When:** Build loaders.
- **Expect:** A ValueError requires unique train record IDs.
- **Why:** A record should not silently be counted twice in an epoch.

### BatchTests.test_repeated_group_inside_one_role_is_allowed

This test aims to verify that make_loaders accepts related records in one role.

- **Test ID:** BT24
- **Given:** Two training records belonging to the same scientific group.
- **When:** Build loaders.
- **Expect:** All eight training records remain available.
- **Why:** Fragments may share a group when they stay in the same role.

### BatchTests.test_inconsistent_trajectory_shapes_are_rejected

This test aims to verify that make_loaders rejects different role trajectory shapes.

- **Test ID:** BT25
- **Given:** Fifty training frames and 49 validation frames.
- **When:** Build loaders.
- **Expect:** A ValueError requires matching role shapes.
- **Why:** All roles must use the same configured forecast interval and grid.

### BatchTests.test_history_must_leave_target_frame

This test aims to verify that make_loaders requires a forecast target.

- **Test ID:** BT26
- **Given:** Fifty-frame trajectories and a history of 50.
- **When:** Build loaders.
- **Expect:** A ValueError identifies the missing target frame.
- **Why:** Autoregressive training needs at least one frame to predict.

### BatchTests.test_invalid_seed_is_rejected

This test aims to verify that make_loaders requires a nonnegative integer seed.

- **Test ID:** BT27
- **Given:** Negative, boolean and fractional seed values.
- **When:** Build loaders with each value.
- **Expect:** Each raises an error identifying seed.
- **Why:** The training permutation needs an explicit reproducible seed.

### BatchTests.test_context_and_targets_preserve_frames

This test aims to verify that make_loaders splits each trajectory at its history length.

- **Test ID:** BT01
- **Given:** A 50-frame trajectory whose values identify each frame and a ten-frame history.
- **When:** Read the first validation sample.
- **Expect:** The context contains frames 0 to 9 and the target contains frames 10 to 49.
- **Why:** Forecast targets must immediately follow their own trajectory's context.

### BatchTests.test_full_rollout_batch_shapes

This test aims to verify that make_loaders batches complete 50-frame rollouts.

- **Test ID:** BT02
- **Given:** A ten-frame history and a per-rank batch size of three.
- **When:** Read one training batch.
- **Expect:** Context has shape (3, 10, 1, 1, 1) and targets have shape (3, 40, 1, 1, 1).
- **Why:** One training sample must correspond to one complete forecast trajectory.

### BatchTests.test_training_visits_every_trajectory_once

This test aims to verify that make_loaders visits every training trajectory once per epoch.

- **Test ID:** BT03
- **Given:** Eight distinct training trajectories.
- **When:** Iterate through one shuffled epoch.
- **Expect:** Each training index occurs exactly once.
- **Why:** Training must neither omit nor duplicate trajectories within an epoch.

### BatchTests.test_last_partial_batch_is_kept

This test aims to verify that make_loaders retains the final partial training batch.

- **Test ID:** BT04
- **Given:** Eight trajectories and batch size three.
- **When:** Iterate through the training loader.
- **Expect:** Batch sizes are three, three and two.
- **Why:** Trajectories must not disappear when a batch is incomplete.

### BatchTests.test_same_seed_and_epoch_give_same_shuffle

This test aims to verify that make_loaders reproduces a seeded epoch's training order.

- **Test ID:** BT05
- **Given:** Two loaders with seed 17 and epoch four.
- **When:** Inspect their training permutations.
- **Expect:** Both index orders are identical.
- **Why:** A fixed seed and epoch must reproduce sample ordering.

### BatchTests.test_different_epochs_change_shuffle

This test aims to verify that set_epoch changes the seeded training permutation.

- **Test ID:** BT06
- **Given:** Eight training trajectories with seed 17.
- **When:** Inspect the permutation at epochs zero and one.
- **Expect:** The two index orders differ.
- **Why:** Reusing a fixed permutation each epoch would remove epoch-wise shuffling.

### BatchTests.test_shuffle_does_not_consume_global_random_state

This test aims to verify that make_loaders uses a local random generator.

- **Test ID:** BT07
- **Given:** A saved global PyTorch RNG state and a seeded training loader.
- **When:** Iterate through one training epoch.
- **Expect:** The global RNG state is unchanged.
- **Why:** Data order should not silently change model initialization or other randomness.

### BatchTests.test_validation_and_test_order_is_fixed

This test aims to verify that make_loaders keeps validation and test order fixed.

- **Test ID:** BT08
- **Given:** A validation and test role with four trajectories each.
- **When:** Inspect their sampler orders in two training epochs.
- **Expect:** Both roles remain in saved index order for both epochs.
- **Why:** Evaluation order should be repeatable and independent of training shuffling.

### BatchTests.test_distributed_training_has_no_missing_or_repeated_trajectories

This test aims to verify that make_loaders partitions training samples across eight ranks.

- **Test ID:** BT09
- **Given:** 1,024 training trajectories, eight ranks and the same seed and epoch.
- **When:** Combine the training sampler indices from every rank.
- **Expect:** Each index from zero to 1,023 occurs exactly once.
- **Why:** Distributed training must not pad, repeat or omit training trajectories.

### BatchTests.test_distributed_validation_has_no_missing_or_repeated_trajectories

This test aims to verify that make_loaders partitions validation across eight ranks.

- **Test ID:** BT10
- **Given:** 128 validation trajectories and eight ranks.
- **When:** Combine their validation sampler indices.
- **Expect:** Each index from zero to 127 occurs exactly once.
- **Why:** Duplicated validation samples would bias evaluation metrics.

### BatchTests.test_distributed_test_has_no_missing_or_repeated_trajectories

This test aims to verify that make_loaders partitions test data across eight ranks.

- **Test ID:** BT11
- **Given:** 128 test trajectories and eight ranks.
- **When:** Combine their test sampler indices.
- **Expect:** Each index from zero to 127 occurs exactly once.
- **Why:** Each held-out trajectory must contribute once to test metrics.

### BatchTests.test_nondivisible_role_marks_repeats_as_padding

This test aims to verify that make_loaders excludes held-out repeats with validity masks.

- **Test ID:** BT12
- **Given:** Eight train, four validation and five test trajectories on two ranks.
- **When:** Read both distributed test loaders and retain valid assignments.
- **Expect:** Six assignments include all five original trajectories and one invalid repeat.
- **Why:** Equal rank execution must not count a padded trajectory twice in metrics.

### BatchTests.test_nine_validation_trajectories_pad_to_eight_equal_rank_loaders

This test aims to verify that nine validation trajectories run on eight ranks.

- **Test ID:** BT29
- **Given:** Eight training trajectories, nine validation trajectories and eight ranks.
- **When:** Read every rank's validation assignments with batch size one.
- **Expect:** Each rank has two batches, with nine valid samples and seven ignored repeats.
- **Why:** A small official validation split must remain usable on an eight-GPU node.

### BatchTests.test_shared_group_between_roles_is_rejected

This test aims to verify that make_loaders rejects a scientific group shared across roles.

- **Test ID:** BT13
- **Given:** Validation with a group ID also present in training.
- **When:** Build loaders.
- **Expect:** A ValueError names the overlapping train and val groups.
- **Why:** Related trajectories must not leak across training and validation.

### BatchTests.test_shared_record_between_roles_is_rejected

This test aims to verify that make_loaders rejects a record shared across roles.

- **Test ID:** BT14
- **Given:** Test data with a record ID also present in training.
- **When:** Build loaders.
- **Expect:** A ValueError names the overlapping train and test records.
- **Why:** A trajectory must not appear in both training and held-out evaluation.

### BatchTests.test_same_source_across_roles_is_allowed

This test aims to verify that make_loaders permits a common source ID across roles.

- **Test ID:** BT15
- **Given:** Independent train, validation and test groups from the same source.
- **When:** Build loaders.
- **Expect:** All three loaders are created.
- **Why:** A source identifies a dataset and does not by itself identify a trajectory.

### BatchTests.test_configured_workers_load_identical_batches

This test aims to verify that workers do not change the ordered validation samples.

- **Test ID:** BT16
- **Given:** The same validation role loaded with zero and two workers.
- **When:** Iterate both loaders.
- **Expect:** Their context and target batches are identical.
- **Why:** Worker count should change execution, not scientific data.

### BatchTests.test_example_split_produces_requested_counts

This test aims to verify that the example split yields the requested trajectory counts.

- **Test ID:** BT17
- **Given:** 1,280 independent groups and the single-experiment fixture's group-fold configuration.
- **When:** Build the seeded split without generating numerical trajectories.
- **Expect:** Each fold has 1,024 train, 128 validation and 128 test records.
- **Why:** The configuration must express the requested split before expensive generation.

### BatchTests.test_invalid_batch_size_is_rejected

This test aims to verify that make_loaders requires a positive integer batch size.

- **Test ID:** BT18
- **Given:** Zero, negative, boolean and fractional batch sizes.
- **When:** Build loaders with each setting.
- **Expect:** Each raises an error identifying batch_size.
- **Why:** Batch sizes must not be empty or silently coerced.

### BatchTests.test_invalid_worker_count_is_rejected

This test aims to verify that make_loaders requires a nonnegative integer worker count.

- **Test ID:** BT19
- **Given:** Negative, boolean and fractional worker counts.
- **When:** Build loaders with each setting.
- **Expect:** Each raises an error identifying workers.
- **Why:** The number of loading processes must be explicit and valid.

### BatchTests.test_rank_must_be_inside_world

This test aims to verify that make_loaders rejects a rank outside its world.

- **Test ID:** BT20
- **Given:** Two ranks and rank index two.
- **When:** Build loaders.
- **Expect:** A ValueError requires rank to be below world_size.
- **Why:** Every worker must receive a valid nonoverlapping sample shard.

### BatchTests.test_invalid_epoch_is_rejected

This test aims to verify that set_epoch requires a nonnegative integer.

- **Test ID:** BT21
- **Given:** Negative, boolean and fractional epoch values.
- **When:** Set each epoch on a training loader.
- **Expect:** Each raises an error identifying epoch.
- **Why:** The shuffle seed must correspond to an explicit epoch number.

## test_losses.py

### RolloutTests.test_nonfinite_prediction_reports_first_forecast_step

This test aims to verify that rollout reports the earliest nonfinite forecast step.

- **Test ID:** LO40
- **Given:** Two trajectories whose predictions become nonfinite on steps three and two.
- **When:** Forecast four frames after two history frames.
- **Expect:** The error identifies step two, trajectory frame three and batch sample one.
- **Why:** The first failure helps distinguish an immediate model error from rollout instability.

### RolloutTests.test_nonfinite_prediction_reports_nan_count

This test aims to verify that rollout reports NaNs in the first invalid frame.

- **Test ID:** LO41
- **Given:** One predicted frame containing two NaNs and one finite value.
- **When:** Forecast the first frame.
- **Expect:** The error reports NaN=2 and Inf=0.
- **Why:** The traceback must distinguish NaNs from infinities when diagnosing a failure.

### StepLossTests.test_relative_l2_has_the_expected_prediction_gradient

This test aims to verify that step_loss differentiates the relative L2 objective.

- **Test ID:** LO39
- **Given:** Predictions [2, 5] and targets [4, 10] for two scalar frames.
- **When:** Backpropagate the mean per-sample relative L2 loss.
- **Expect:** Prediction gradients are [-1/8, -1/20].
- **Why:** Reusing the evaluation metric must preserve gradients for training.

### StepLossTests.test_relative_l2_rejects_overflowing_target_norm

This test aims to verify that step_loss rejects an overflowing target norm.

- **Test ID:** LO29
- **Given:** Finite float32 values whose combined L2 norm overflows.
- **When:** Compute relative_l2.
- **Expect:** A ValueError reports a nonfinite metric result.
- **Why:** Dividing by infinity would report a misleading relative error.

### StepLossTests.test_nonfinite_targets_are_rejected

This test aims to verify that step_loss rejects nonfinite target values.

- **Test ID:** LO30
- **Given:** A target frame containing NaN.
- **When:** Compute MSE.
- **Expect:** A ValueError identifies the target.
- **Why:** Invalid training data must not silently produce an unusable loss.

### StepLossTests.test_relative_l2_averages_individual_sample_ratios

This test aims to verify that step_loss averages per-sample relative L2 ratios.

- **Test ID:** LO01
- **Given:** Two targets [3, 4] and [0, 2], with errors [3, 4] and [0, 1].
- **When:** Compute relative_l2 for the batch.
- **Expect:** The loss is (1 + 0.5) / 2 = 0.75.
- **Why:** A batch-wide norm would weight samples differently.

### StepLossTests.test_mse_averages_all_elements

This test aims to verify that step_loss averages squared errors over the batch and pixels.

- **Test ID:** LO02
- **Given:** Four errors with values 1, 2, 3 and 4.
- **When:** Compute mse.
- **Expect:** The loss is (1 + 4 + 9 + 16) / 4 = 7.5.
- **Why:** The reduction must match the MSE training objective.

### StepLossTests.test_relative_l2_matches_reference

This test aims to verify that step_loss matches the reference relative L2 loss.

- **Test ID:** LO03
- **Given:** A nonzero batch of multichannel target frames and predictions.
- **When:** Compute both implementations' relative L2 losses.
- **Expect:** The losses agree.
- **Why:** Full FNO-protocol training uses the per-sample relative norm.

### StepLossTests.test_mse_matches_reference

This test aims to verify that step_loss matches the reference MSE loss.

- **Test ID:** LO04
- **Given:** A batch of multichannel target frames and predictions.
- **When:** Compute both implementations' MSE losses.
- **Expect:** The losses agree.
- **Why:** Full PDEBench-protocol training uses elementwise mean squared error.

### StepLossTests.test_relative_l2_rejects_zero_target

This test aims to verify that step_loss rejects a zero relative L2 denominator.

- **Test ID:** LO05
- **Given:** One nonzero and one zero target frame.
- **When:** Compute relative_l2.
- **Expect:** A ValueError identifies the zero target norm.
- **Why:** Relative error is undefined for a zero target.

### StepLossTests.test_unknown_loss_is_rejected

This test aims to verify that step_loss rejects an unknown loss name.

- **Test ID:** LO06
- **Given:** A prediction and target with an unrecognized loss name.
- **When:** Compute the loss.
- **Expect:** A ValueError lists the supported loss names.
- **Why:** A misspelled loss must not silently become MSE.

### StepLossTests.test_mismatched_shapes_are_rejected

This test aims to verify that step_loss rejects mismatched prediction and target shapes.

- **Test ID:** LO07
- **Given:** A two-sample prediction and a one-sample target.
- **When:** Compute mse.
- **Expect:** A ValueError requires identical shapes.
- **Why:** Broadcasting must not silently change the sample-wise objective.

### StepLossTests.test_mismatched_dtypes_are_rejected

This test aims to verify that step_loss rejects different tensor dtypes.

- **Test ID:** LO08
- **Given:** A float32 prediction and a float64 target.
- **When:** Compute mse.
- **Expect:** A ValueError identifies the dtype requirement.
- **Why:** Implicit promotion can change precision and performance.

### RolloutTests.test_rollout_does_not_change_model_training_mode

This test aims to verify that rollout leaves the model's training mode unchanged.

- **Test ID:** LO33
- **Given:** A model in evaluation mode.
- **When:** Forecast one frame.
- **Expect:** The model remains in evaluation mode.
- **Why:** Callers control whether evaluation or training behavior is active.

### RolloutTests.test_no_grad_context_is_respected

This test aims to verify that rollout respects an enclosing no_grad context.

- **Test ID:** LO34
- **Given:** A parameterized model and a context frame.
- **When:** Forecast inside torch.no_grad.
- **Expect:** The prediction does not require gradients.
- **Why:** Evaluation should not retain an autograd graph.

### RolloutTests.test_auxiliary_without_velocity_penalty_is_rejected

This test aims to verify that rollout requires reg in auxiliary output.

- **Test ID:** LO35
- **Given:** A model returning a prediction and an empty auxiliary dictionary.
- **When:** Forecast one frame.
- **Expect:** A ValueError identifies the missing reg field.
- **Why:** A missing model penalty must not be silently replaced by zero.

### RolloutTests.test_nonfinite_velocity_penalty_is_rejected

This test aims to verify that rollout rejects a nonfinite velocity penalty.

- **Test ID:** LO36
- **Given:** A model returning a valid frame and a NaN reg penalty.
- **When:** Forecast one frame.
- **Expect:** A ValueError identifies velocity.
- **Why:** A nonfinite regularizer must not reach an optimizer update.

### RolloutTests.test_nonfinite_predictions_are_rejected

This test aims to verify that rollout rejects nonfinite model predictions.

- **Test ID:** LO31
- **Given:** A model that returns infinite values.
- **When:** Forecast a frame.
- **Expect:** A ValueError identifies the predictions.
- **Why:** Invalid forecasts must not silently enter metrics or optimizer updates.

### RolloutTests.test_predictions_feed_back_into_history

This test aims to verify that rollout feeds each prediction into the next step.

- **Test ID:** LO09
- **Given:** Context [1, 2] and a model that adds one to its latest input.
- **When:** Forecast three frames.
- **Expect:** Predictions are [3, 4, 5].
- **Why:** Full rollout uses model feedback rather than future true frames.

### RolloutTests.test_history_channels_are_ordered_by_time_then_component

This test aims to verify that rollout packs history channels in temporal order.

- **Test ID:** LO10
- **Given:** Two frames with components [1, 2] and [3, 4].
- **When:** Forecast using a model that records its input channels.
- **Expect:** The model receives channels [1, 2, 3, 4].
- **Why:** Mixing time and field components changes the model input.

### RolloutTests.test_rollout_matches_reference_predictions

This test aims to verify that rollout matches reference autoregressive predictions.

- **Test ID:** LO11
- **Given:** Identical toy transport models and a two-frame context batch.
- **When:** Forecast two steps in both implementations.
- **Expect:** The prediction tensors agree.
- **Why:** The reference rollout defines history updates and frame ordering.

### RolloutTests.test_rollout_gradient_flows_through_feedback

This test aims to verify that rollout retains gradients through earlier predictions.

- **Test ID:** LO12
- **Given:** A scalar-weight model forecasting two steps from a context value of one.
- **When:** Differentiate only its final prediction with respect to the weight.
- **Expect:** The derivative is twice the weight.
- **Why:** Detaching feedback would change the full-rollout gradient.

### RolloutTests.test_checkpointed_predictions_match

This test aims to verify that checkpointed rollout preserves predictions.

- **Test ID:** LO13
- **Given:** Identical transport models and context.
- **When:** Roll out with and without activation checkpointing.
- **Expect:** Both prediction sequences agree.
- **Why:** Checkpointing must only change how activations are stored.

### RolloutTests.test_checkpointed_gradient_matches

This test aims to verify that checkpointed rollout preserves gradients.

- **Test ID:** LO14
- **Given:** Identical transport models and target frames.
- **When:** Backpropagate a rollout loss with and without checkpointing.
- **Expect:** Their weight gradients agree.
- **Why:** Recomputing model steps must not change the training update.

### RolloutTests.test_nonpositive_steps_are_rejected

This test aims to verify that rollout requires at least one forecast step.

- **Test ID:** LO15
- **Given:** A context and zero or negative step counts.
- **When:** Request a rollout.
- **Expect:** Each count raises ValueError.
- **Why:** A rollout without a prediction cannot define a forecast loss.

### RolloutTests.test_noninteger_steps_are_rejected

This test aims to verify that rollout requires an integer step count.

- **Test ID:** LO16
- **Given:** Boolean, fractional and string step counts.
- **When:** Request a rollout.
- **Expect:** Each count raises TypeError.
- **Why:** Forecast horizons must not be silently coerced.

### RolloutTests.test_wrong_output_shape_is_rejected

This test aims to verify that rollout rejects a model with the wrong output channel count.

- **Test ID:** LO17
- **Given:** A one-channel context and a model predicting two channels.
- **When:** Forecast one frame.
- **Expect:** A ValueError identifies the prediction shape.
- **Why:** Feedback must represent the same physical field as the context.

### RolloutLossTests.test_target_shape_must_match_forecast

This test aims to verify that rollout_loss rejects a target with the wrong horizon.

- **Test ID:** LO37
- **Given:** Two predicted frames and one target frame.
- **When:** Compute a rollout loss.
- **Expect:** A ValueError requires identical prediction and target shapes.
- **Why:** Broadcasting must not silently repeat a target over forecast steps.

### RolloutLossTests.test_negative_alignment_weight_is_rejected

This test aims to verify that rollout_loss rejects a negative alignment weight.

- **Test ID:** LO38
- **Given:** A rollout with alignment fields and an alignment weight of minus one.
- **When:** Compute the rollout loss.
- **Expect:** A ValueError requires a nonnegative alignment weight.
- **Why:** A negative penalty would reward alignment error.

### RolloutLossTests.test_adam_update_matches_reference

This test aims to verify that rollout_loss leads to the reference Adam update.

- **Test ID:** LO32
- **Given:** Identical toy transport models, targets and Adam optimizers.
- **When:** Backpropagate each relative L2 rollout objective and step once.
- **Expect:** The updated weights agree.
- **Why:** The implemented objective should produce the same first training update.

### RolloutLossTests.test_real_models_produce_rollouts

This test aims to verify that rollout accepts the package's three model outputs.

- **Test ID:** LO25
- **Given:** Small FNO, SNO and LSNO models with two history frames.
- **When:** Forecast two frames with each model.
- **Expect:** Each result has shape (1, 2, 8, 8, 1).
- **Why:** The shared rollout must work for tensor-only and transport outputs.

### RolloutLossTests.test_lsno_rollout_loss_matches_reference_mse

This test aims to verify that rollout_loss matches the reference with an LSNO model.

- **Test ID:** LO26
- **Given:** A small LSNO with nonzero transport and correction weights and two forecast targets.
- **When:** Compute its full MSE rollout objective with both implementations.
- **Expect:** The objectives agree within float32 tolerance.
- **Why:** Real transport outputs must combine with task and alignment losses correctly.

### RolloutLossTests.test_lsno_checkpointed_gradients_match_reference

This test aims to verify that checkpointed LSNO rollout matches reference gradients.

- **Test ID:** LO27
- **Given:** Identical small LSNO models with nonzero weights, contexts and targets.
- **When:** Backpropagate checkpointed and reference relative L2 rollout losses.
- **Expect:** Corresponding parameter gradients agree within float32 tolerance.
- **Why:** Memory-saving recomputation must preserve full Lagrangian training gradients.

### RolloutLossTests.test_transport_pretraining_uses_task_and_velocity_without_alignment

This test aims to verify that rollout_loss supports the transport-only objective.

- **Test ID:** LO28
- **Given:** A transport-only LSNO, one target frame and zero alignment weight.
- **When:** Compute its one-step relative L2 objective.
- **Expect:** The total equals the reference task loss plus the velocity penalty.
- **Why:** Transport pretraining does not add a separate alignment term.

### RolloutLossTests.test_task_losses_are_per_step_and_total_is_their_sum

This test aims to verify that rollout_loss sums batch-mean task losses over steps.

- **Test ID:** LO18
- **Given:** Predictions [1, 3] and targets [2, 5] for one trajectory.
- **When:** Compute MSE rollout loss.
- **Expect:** Task losses are [1, 4] and the total is 5.
- **Why:** Full-protocol training sums the step objectives before backpropagation.

### RolloutLossTests.test_alignment_and_velocity_are_weighted_once

This test aims to verify that rollout_loss combines the weighted transport terms.

- **Test ID:** LO19
- **Given:** Predictions [1, 3], aligned fields [2, 4], targets [3, 6], penalties [0.1, 0.2] and alignment weight 0.5.
- **When:** Compute MSE rollout loss.
- **Expect:** Alignment losses are [0.5, 2], velocity remains [0.1, 0.2] and total is 15.8.
- **Why:** The alignment weight and the model's velocity weight must each be applied once.

### RolloutLossTests.test_loss_matches_reference

This test aims to verify that rollout_loss matches the reference joint objective.

- **Test ID:** LO20
- **Given:** Identical transport models, contexts and targets with nonzero values.
- **When:** Compute each full relative L2 rollout objective.
- **Expect:** The total losses agree.
- **Why:** Task, alignment and velocity terms must match the full training recipe.

### RolloutLossTests.test_gradient_matches_reference

This test aims to verify that rollout_loss matches the reference joint gradient.

- **Test ID:** LO21
- **Given:** Identical transport models, contexts and targets.
- **When:** Backpropagate both full relative L2 rollout objectives.
- **Expect:** The model weight gradients agree.
- **Why:** Matching scalar losses alone does not establish the same training update.

### RolloutLossTests.test_full_relative_metric_is_distinct_from_summed_step_loss

This test aims to verify that the whole-rollout metric differs from summed per-step losses.

- **Test ID:** LO22
- **Given:** Predictions [1, 3] and targets [2, 5] for one trajectory.
- **When:** Compute both the full relative metric and the summed step loss.
- **Expect:** The full metric is sqrt(5 / 29) and the sum is 0.9.
- **Why:** Training and evaluation reductions must not be confused.

### RolloutLossTests.test_nonzero_alignment_requires_alignment_output

This test aims to verify that rollout_loss requires alignment fields when weighted.

- **Test ID:** LO23
- **Given:** An FNO-like rollout without alignment fields and a nonzero alignment weight.
- **When:** Compute the rollout loss.
- **Expect:** A ValueError identifies missing alignment fields.
- **Why:** A requested objective must not be silently omitted.

### RolloutLossTests.test_velocity_requires_one_scalar_per_step

This test aims to verify that rollout_loss requires one velocity penalty per forecast step.

- **Test ID:** LO24
- **Given:** Two prediction steps and only one velocity penalty.
- **When:** Compute the rollout loss.
- **Expect:** A ValueError identifies the missing step penalty.
- **Why:** A shorter penalty sequence must not silently omit regularization.

## test_model_config.py

### ModelConfigTests.test_fno_modes_are_read_from_json

This test aims to verify that load_model uses the FNO modes in the JSON file.

- **Test ID:** MC01
- **Given:** An FNO configuration with n_modes [6, 4].
- **When:** Load the model.
- **Expect:** Its Fourier mode setting is [6, 4].
- **Why:** Changing the configuration must change the retained Fourier modes.

### ModelConfigTests.test_sno_shears_are_read_from_json

This test aims to verify that load_model uses the SNO shear schedule in JSON.

- **Test ID:** MC02
- **Given:** An SNO configuration with shears [1, 2].
- **When:** Load the model.
- **Expect:** Its shearlet convolutions use the schedule (1, 2).
- **Why:** The schedule determines the number and arrangement of shearlet bands.

### ModelConfigTests.test_lsno_warp_modes_are_read_from_json

This test aims to verify that load_model uses the LSNO warp modes in JSON.

- **Test ID:** MC03
- **Given:** An LSNO configuration with warp_modes 3.
- **When:** Load the model.
- **Expect:** Its warp Fourier layers use three modes.
- **Why:** The stream predictor's spectral resolution must be configurable.

### ModelConfigTests.test_unknown_model_is_rejected

This test aims to verify that load_model rejects an unknown model name.

- **Test ID:** MC04
- **Given:** A configuration naming an unsupported model.
- **When:** Load the model.
- **Expect:** A ValueError identifies the supported names.
- **Why:** A misspelled model name must not select a different architecture.

### ModelConfigTests.test_duplicate_keys_are_rejected

This test aims to verify that load_model rejects duplicate JSON keys.

- **Test ID:** MC05
- **Given:** A configuration with two model keys.
- **When:** Load the model.
- **Expect:** A ValueError names the duplicate key.
- **Why:** Silently choosing one value could run the wrong experiment.

### ModelConfigTests.test_unknown_top_level_key_is_rejected

This test aims to verify that load_model rejects unknown configuration keys.

- **Test ID:** MC06
- **Given:** A model configuration with an additional key called mode.
- **When:** Load the model.
- **Expect:** A ValueError names mode as unknown.
- **Why:** Misspelled settings must not be ignored.

### ModelConfigTests.test_missing_parameters_key_is_rejected

This test aims to verify that load_model requires the parameters key.

- **Test ID:** MC07
- **Given:** A configuration containing only a model name.
- **When:** Load the model.
- **Expect:** A ValueError names the missing parameters key.
- **Why:** Model arguments must have an explicit location in the configuration.

### ModelConfigTests.test_nonobject_parameters_are_rejected

This test aims to verify that load_model requires parameters to be an object.

- **Test ID:** MC08
- **Given:** A model configuration whose parameters are a list.
- **When:** Load the model.
- **Expect:** A TypeError identifies parameters.
- **Why:** Constructor settings need explicit names and values.

### ModelConfigTests.test_unknown_model_parameter_is_rejected

This test aims to verify that load_model rejects unknown constructor parameters.

- **Test ID:** MC09
- **Given:** An FNO configuration with a misspelled Fourier mode parameter.
- **When:** Load the model.
- **Expect:** A TypeError names the unexpected argument.
- **Why:** A misspelled setting must not silently fall back to a default.

### ModelConfigTests.test_invalid_model_parameter_is_rejected

This test aims to verify that load_model preserves constructor validation.

- **Test ID:** MC10
- **Given:** An FNO configuration with zero Fourier modes.
- **When:** Load the model.
- **Expect:** A ValueError identifies n_modes.
- **Why:** Reading JSON must not bypass the model's correctness checks.

### ModelConfigTests.test_configuration_must_be_an_object

This test aims to verify that load_model rejects a JSON array at the top level.

- **Test ID:** MC11
- **Given:** A JSON configuration containing an array.
- **When:** Load the model.
- **Expect:** A TypeError identifies the model configuration.
- **Why:** The model and its parameters must be identified by name.

### ModelConfigTests.test_model_name_must_be_a_string

This test aims to verify that load_model rejects a non-string model name.

- **Test ID:** MC12
- **Given:** A model configuration with a list as its name.
- **When:** Load the model.
- **Expect:** A TypeError identifies model.
- **Why:** Only explicit model names are valid.

## test_data.py

### DataTests.test_missing_case_is_saved

This test aims to verify that load_source_case saves a missing generated preparation.

- **Test ID:** DT01
- **Given:** A diffusion case pointing to a missing relative directory.
- **When:** Load the case.
- **Expect:** Datum's preparation manifest, split and fold CSVs exist at that path.
- **Why:** Later experiments must replay the saved data and assignments.

### DataTests.test_configured_workers_reach_datum

This test aims to verify that load_source_case passes the generation worker count to Datum.

- **Test ID:** DT02
- **Given:** A missing six-trajectory case configured with two generation workers.
- **When:** Load it while observing calls to Datum preparation.
- **Expect:** Preparation receives workers=2 and saves the case.
- **Why:** Users need direct control of generation parallelism.

### DataTests.test_existing_case_is_reused

This test aims to verify that load_source_case reuses a matching saved preparation.

- **Test ID:** DT03
- **Given:** A completed case and a configuration changing only worker count.
- **When:** Load it again with generation replaced by a deliberately failing dependency.
- **Expect:** Loading succeeds without invoking generation.
- **Why:** Execution worker counts must not cause scientific data to be regenerated.

### DataTests.test_saved_roles_are_disjoint

This test aims to verify that load_source_case returns disjoint saved scientific groups.

- **Test ID:** DT04
- **Given:** Six independent trajectories split into three group folds.
- **When:** Load fold zero.
- **Expect:** Train, validation and test group sets are pairwise disjoint and each contains two groups.
- **Why:** No trajectory group may leak between training and evaluation roles.

### DataTests.test_returned_ids_match_saved_fold

This test aims to verify that load_source_case returns the authoritative saved memberships.

- **Test ID:** DT05
- **Given:** A prepared three-fold case and requested fold one.
- **When:** Compare each returned role to Datum's loaded split CSV.
- **Expect:** Each role's record and group IDs match the saved order exactly.
- **Why:** Loading must not reshuffle or recreate saved assignments.

### DataTests.test_trajectories_match_datum_values_and_channel_layout

This test aims to verify that load_source_case converts each trajectory into time-x-y-channel order.

- **Test ID:** DT06
- **Given:** Independently generated Datum diffusion records keyed by record ID.
- **When:** Compare each role's trajectory to its original record.
- **Expect:** Every returned float32 tensor equals its matching field after moving channel last.
- **Why:** Temporal or channel transposition errors would train on incorrect physical values.

### DataTests.test_times_match_datum

This test aims to verify that load_source_case returns the physical observation times.

- **Test ID:** DT07
- **Given:** Three diffusion frames saved at 0.1 time-unit intervals.
- **When:** Load the case.
- **Expect:** The returned times are [0, 0.1, 0.2] as float64.
- **Why:** A frame index alone is not a physical time.

### DataTests.test_reuse_rejects_changed_source

This test aims to verify that load_source_case rejects a saved case requested with a different source.

- **Test ID:** DT08
- **Given:** A saved case generated with seed 31 and a new request with seed 32.
- **When:** Load the same destination.
- **Expect:** ValueError identifies the differing source configuration.
- **Why:** A reused path must not silently serve trajectories from another experiment.

### DataTests.test_reuse_rejects_changed_split

This test aims to verify that load_source_case rejects a saved case requested with a different split.

- **Test ID:** DT09
- **Given:** A saved case split with seed 43 and a new request with seed 44.
- **When:** Load the same destination.
- **Expect:** ValueError identifies the differing split configuration.
- **Why:** A request must not silently select an older fold assignment.

### DataTests.test_invalid_fold_fails_before_generation

This test aims to verify that load_experiment rejects a fold outside the selected case range.

- **Test ID:** DT10
- **Given:** Three configured folds and requested fold three.
- **When:** Load the missing case with generation replaced by a deliberately failing dependency.
- **Expect:** ValueError identifies the unselected fold and generation is not invoked.
- **Why:** Invalid fold settings should not trigger expensive simulations.

### DataTests.test_invalid_generation_worker_count_is_rejected

This test aims to verify that load_source_case requires positive integer generation workers.

- **Test ID:** DT11
- **Given:** Generation worker counts zero, negative, True or 1.5.
- **When:** Load the case.
- **Expect:** Each invalid worker count raises an error identifying workers.
- **Why:** Generation process counts must not be inferred or silently coerced.

### DataTests.test_selects_named_case

This test aims to verify that load_experiment selects one case for load_source_case to prepare.

- **Test ID:** DT12
- **Given:** Two cases with different names, paths and generation seeds.
- **When:** Load the second case.
- **Expect:** The second preparation is created and the first path remains absent.
- **Why:** Selecting one problem must not generate unrelated problems.

### DataTests.test_duplicate_cases_are_rejected

This test aims to verify that load_experiment rejects duplicate case names.

- **Test ID:** DT13
- **Given:** Two case entries both named diffusion.
- **When:** Load diffusion.
- **Expect:** ValueError requires unique case names.
- **Why:** Case selection must have only one meaning.

### DataTests.test_duplicate_json_keys_are_rejected

This test aims to verify that load_experiment rejects duplicate keys in JSON.

- **Test ID:** DT14
- **Given:** A JSON object declaring workers twice with different values.
- **When:** Load a case.
- **Expect:** ValueError names the duplicate workers key.
- **Why:** Silently choosing a value would make the experiment configuration ambiguous.

### DataTests.test_missing_field_is_rejected

This test aims to verify that load_source_case rejects a field absent from the saved records.

- **Test ID:** DT15
- **Given:** A generated diffusion case requesting the nonexistent field pressure.
- **When:** Load the case.
- **Expect:** ValueError identifies the missing field and record.
- **Why:** The adapter must not silently select a different physical variable.

### DataTests.test_repeated_holdout_uses_saved_roles

This test aims to verify that load_source_case supports saved repeated holdout folds.

- **Test ID:** DT16
- **Given:** Six trajectories with one validation group, one test group and two repeats.
- **When:** Load repeat one.
- **Expect:** The saved roles contain four train, one validation and one test trajectory.
- **Why:** Both Datum split policies must preserve their whole-group assignments.

### DataTests.test_source_identity_is_preserved

This test aims to verify that load_source_case retains each trajectory's source ID.

- **Test ID:** DT17
- **Given:** Six generated records with source_id diffusion-test.
- **When:** Load the saved roles.
- **Expect:** Every returned trajectory has source ID diffusion-test.
- **Why:** Source provenance must remain associated with its trajectory.

### DataTests.test_related_records_remain_in_one_role

This test aims to verify that load_source_case keeps records with shared groups together.

- **Test ID:** DT18
- **Given:** Six generated records arranged as three groups of two related records.
- **When:** Save and load a three-fold case.
- **Expect:** Each group's two records appear in the same role.
- **Why:** Related trajectory fragments must not leak between training and evaluation.

### DataTests.test_multiple_channels_keep_their_order

This test aims to verify that load_source_case retains multiple physical channels in order.

- **Test ID:** DT19
- **Given:** Wave records with displacement followed by velocity.
- **When:** Compare the returned train tensors with independently generated fields.
- **Expect:** Each time-x-y-channel tensor matches the two original channels in order.
- **Why:** Swapping displacement and velocity would change the training problem.

### DataTests.test_same_seed_creates_same_saved_roles

This test aims to verify that load_source_case creates the same split from the same seed.

- **Test ID:** DT20
- **Given:** Two new destinations with identical source and split configurations.
- **When:** Generate and load both cases.
- **Expect:** Each role contains the same record IDs in the same order.
- **Why:** Repeating a seeded setup must not change its initial fold assignment.

### DataTests.test_rollout_keeps_selected_initial_frames

This test aims to verify that load_source_case selects the first configured frames.

- **Test ID:** DT22
- **Given:** Five generated diffusion frames and a four-frame rollout interval.
- **When:** Compare the saved train trajectories with their original records.
- **Expect:** Each train trajectory contains exactly its first four frames in order.
- **Why:** Full-protocol training starts at the beginning of each trajectory.

### DataTests.test_rollout_context_and_targets_use_consecutive_frames

This test aims to verify that load_source_case exposes the configured forecast boundary.

- **Test ID:** DT23
- **Given:** Four selected frames and a two-frame history.
- **When:** Slice train trajectories using the returned history length.
- **Expect:** Context holds frames zero and one, and targets hold frames two and three.
- **Why:** Full rollout must forecast immediately after its context without skipping frames.

### DataTests.test_rollout_truncates_times

This test aims to verify that load_source_case returns times for the selected frames.

- **Test ID:** DT24
- **Given:** Five frames at 0.1 time-unit intervals and a three-frame interval.
- **When:** Load the case.
- **Expect:** Its times are 0, 0.1 and 0.2.
- **Why:** Frame coordinates must describe exactly the returned trajectory values.

### DataTests.test_full_fifty_frame_rollout_uses_ten_frame_context

This test aims to verify that load_source_case prepares a fifty-frame full rollout.

- **Test ID:** DT29
- **Given:** Six trajectories with 50 frames and a history of 10 frames.
- **When:** Split each role at its returned history length.
- **Expect:** Every trajectory has 10 context frames and 40 forecast targets.
- **Why:** The full 50-frame protocol forecasts the entire remaining trajectory.

### DataTests.test_example_configuration_prepares_data

This test aims to verify that the example configuration prepares a rollout.

- **Test ID:** DT30
- **Given:** The example experiment with six small trajectories in a temporary directory.
- **When:** Load its diffusion case.
- **Expect:** Each role contains 50 frames and the history length is 10.
- **Why:** The configuration should work without a large simulation or repository data.

### DataTests.test_rollout_rejects_more_frames_than_generated

This test aims to verify that load_source_case rejects a forecast interval longer than its data.

- **Test ID:** DT25
- **Given:** Three generated frames and a request for four selected frames.
- **When:** Load the case.
- **Expect:** A ValueError identifies the requested and available frame counts.
- **Why:** Silently shortening a forecast changes the experiment.

### DataTests.test_rollout_rejects_history_without_targets_before_generation

This test aims to verify that parse_case_config rejects a history occupying the full interval.

- **Test ID:** DT26
- **Given:** A three-frame interval with three context frames.
- **When:** Load a case while generation is replaced by a deliberately failing dependency.
- **Expect:** A ValueError identifies task.history before generation is called.
- **Why:** A forecast needs at least one target and invalid settings should not run simulations.

### DataTests.test_rollout_rejects_invalid_history

This test aims to verify that parse_case_config requires a positive integer history.

- **Test ID:** DT27
- **Given:** History settings zero, negative, a boolean and a fractional value.
- **When:** Load the case with each setting.
- **Expect:** Each raises an error identifying task.history.
- **Why:** Context length cannot be fractional, negative or empty.

### DataTests.test_rollout_rejects_invalid_frame_count

This test aims to verify that parse_case_config requires at least two integer frames.

- **Test ID:** DT28
- **Given:** Frame counts zero, one, a boolean and a fractional value.
- **When:** Load the case with each setting.
- **Expect:** Each raises an error identifying task.frames.
- **Why:** A forecast needs at least one context frame and one target frame.

### DataTests.test_record_times_remain_independent_of_batch_layout

This test aims to verify that adapt_record preserves each trajectory's physical times.

- **Test ID:** DT21
- **Given:** One generated trajectory sampled twice as far apart as the others.
- **When:** Load the batch-compatible case and adapt its saved records.
- **Expect:** Eager values retain saved record order and each adapted time array is unchanged.
- **Why:** Batch layout checks describe tensor compatibility, not equal physical sampling across records.


## test_fno.py

### FNOConstructionTests.test_uses_native_model

This test aims to verify that FNO2d is a neuralop FNO model.

- **Test ID:** FN01
- **Given:** A standard FNO wrapper with ten inputs and one output.
- **When:** Inspect the constructed model.
- **Expect:** The model is an instance of neuralop.models.FNO.
- **Why:** The baseline must use the established FNO implementation.

### FNOConstructionTests.test_uses_native_fno_blocks

This test aims to verify that FNO2d uses neuralop's FNO blocks.

- **Test ID:** FN02
- **Given:** A standard FNO wrapper.
- **When:** Inspect its model's hidden blocks.
- **Expect:** They are neuralop FNOBlocks.
- **Why:** The baseline should retain the backend's block computation.

### FNOConstructionTests.test_defaults_match_requested_width_depth_and_bandwidth

This test aims to verify that FNO2d selects the baseline's size and bandwidth.

- **Test ID:** FN03
- **Given:** Ten input channels and one output channel without other options.
- **When:** Inspect the resolved native model.
- **Expect:** It has width 20, four layers and neuralop modes (24, 22).
- **Why:** These settings keep the reference width, depth and retained frequency counts.

### FNOConstructionTests.test_leaves_other_native_defaults

This test aims to verify that FNO2d retains the native FNO's remaining defaults.

- **Test ID:** FN04
- **Given:** A wrapper and an independently constructed native FNO with matching dimensions and seed.
- **When:** Compare their initialized named parameters.
- **Expect:** Parameter names and tensor values match exactly.
- **Why:** Hidden changes to native defaults or initialization would alter the baseline.

### FNOConstructionTests.test_channel_and_layer_counts_must_be_integers

This test aims to verify that FNO2d rejects noninteger channel and layer counts.

- **Test ID:** FN05
- **Given:** Each channel or layer count is True, 2.5, '2' or None.
- **When:** Construct FNO2d.
- **Expect:** TypeError identifies the changed count.
- **Why:** Architecture sizes must not depend on implicit numeric conversion.

### FNOConstructionTests.test_channel_and_layer_counts_meet_minimum

This test aims to verify that FNO2d rejects counts below their minimum.

- **Test ID:** FN06
- **Given:** Input channels, output channels or layers equal zero, or hidden width equal one.
- **When:** Construct FNO2d.
- **Expect:** ValueError identifies the changed count.
- **Why:** Native channel MLP defaults need nonempty dimensions and at least two hidden channels.

### FNOConstructionTests.test_modes_require_ordered_pair

This test aims to verify that FNO2d requires an ordered pair of mode counts.

- **Test ID:** FN07
- **Given:** An integer, string, set, empty list, one-item list or three-item list for n_modes.
- **When:** Construct FNO2d.
- **Expect:** TypeError or ValueError identifies n_modes.
- **Why:** Each of the two spatial axes requires one explicit mode count.

### FNOConstructionTests.test_modes_require_positive_integers

This test aims to verify that FNO2d rejects invalid individual mode counts.

- **Test ID:** FN08
- **Given:** Either mode count set to True, 2.5, zero or minus one.
- **When:** Construct FNO2d.
- **Expect:** TypeError or ValueError identifies n_modes.
- **Why:** Fourier bandwidth must use positive integers rather than coercion.

### FNOConstructionTests.test_mode_list_is_copied

This test aims to verify that FNO2d owns its mode declaration.

- **Test ID:** FN09
- **Given:** A model constructed with caller-owned list [4, 4].
- **When:** Change the caller's list to [8, 4].
- **Expect:** The model still declares modes (4, 4).
- **Why:** Later edits to a configuration list must not change a constructed model.

### FNOBehaviorTests.test_forward_matches_native_model

This test aims to verify that FNO2d matches the native model's output.

- **Test ID:** FN10
- **Given:** Wrapper and native FNOs with the same seed and two-channel 8x10 inputs.
- **When:** Evaluate both models.
- **Expect:** Their outputs are exactly equal.
- **Why:** The wrapper should preserve the complete native model computation.

### FNOBehaviorTests.test_input_gradient_matches_native_model

This test aims to verify that FNO2d matches the native model's input gradients.

- **Test ID:** FN11
- **Given:** Matched FNOs and equal differentiable two-channel inputs.
- **When:** Differentiate each mean squared prediction with respect to its input.
- **Expect:** Input gradients are exactly equal.
- **Why:** The wrapper must not change backpropagation through the baseline.

### FNOBehaviorTests.test_parameter_gradients_match_native_model

This test aims to verify that FNO2d matches the native model's parameter gradients.

- **Test ID:** FN12
- **Given:** Matched FNOs and identical two-channel inputs.
- **When:** Backpropagate each mean squared prediction.
- **Expect:** Every matching parameter gradient is exactly equal.
- **Why:** The baseline's learning signals should remain those of the native model.

### FNOBehaviorTests.test_optimizer_update_matches_native_model

This test aims to verify that FNO2d matches one native Adam update.

- **Test ID:** FN13
- **Given:** Matched FNOs, equal inputs and fresh Adam optimizers with learning rate 0.001.
- **When:** Backpropagate mean squared predictions and step both optimizers.
- **Expect:** Every matching parameter is exactly equal afterward.
- **Why:** Equivalent predictions should also yield equivalent training updates.

### FNOBehaviorTests.test_output_shape

This test aims to verify that FNO2d preserves the spatial grid and uses configured output channels.

- **Test ID:** FN14
- **Given:** A two-input, three-output model and a batch of four 8x9 fields.
- **When:** Evaluate the model.
- **Expect:** Output shape is (4, 3, 8, 9).
- **Why:** The next-frame predictor must retain spatial positions and requested variable count.

### FNOBehaviorTests.test_checkpoint_round_trip

This test aims to verify that FNO2d restores a nested native model's weights.

- **Test ID:** FN15
- **Given:** Two independently initialized models with the same architecture.
- **When:** Load the first wrapper's state dictionary into the second.
- **Expect:** The restored model produces the same output exactly.
- **Why:** A trained model must be restorable for later evaluation.

### FNOBehaviorTests.test_nested_checkpoint_round_trip

This test aims to verify that FNO2d restores when nested inside another module.

- **Test ID:** FN22
- **Given:** Two parent modules containing independently initialized FNO2d models.
- **When:** Load the first parent's state dictionary into the second.
- **Expect:** Loading succeeds and both parents produce the same output.
- **Why:** Training checkpoints need ordinary prefixed PyTorch model state.

### FNOBehaviorTests.test_model_can_fit_small_fixed_batch

This test aims to verify that FNO2d can reduce error on a simple fixed training batch.

- **Test ID:** FN23
- **Given:** Four seeded 8x8 fields and targets equal to half the field plus 0.25.
- **When:** Train a small FNO for 80 Adam updates at learning rate 0.01.
- **Expect:** Mean squared error falls below one tenth of its initial value.
- **Why:** A real optimization check can reveal failures that forward parity alone misses.

### FNOBehaviorTests.test_cuda_matches_native_model

This test aims to verify that FNO2d matches neuralop's model on CUDA.

- **Test ID:** FN16
- **Given:** Matched wrapper and native models and the same CUDA input.
- **When:** Evaluate both models on CUDA.
- **Expect:** Their output tensors agree exactly.
- **Why:** The intended GPU environment requires device-specific verification.

### FNOInputTests.test_rejects_non_tensor

This test aims to verify that FNO2d rejects non-tensor input.

- **Test ID:** FN17
- **Given:** A Python list passed to FNO2d.
- **When:** Evaluate the model.
- **Expect:** TypeError requires a torch.Tensor.
- **Why:** Implicit conversion would hide input dtype and device.

### FNOInputTests.test_rejects_wrong_rank_or_empty_axes

This test aims to verify that FNO2d requires four nonempty axes.

- **Test ID:** FN18
- **Given:** A three-dimensional tensor or an empty batch.
- **When:** Evaluate the model.
- **Expect:** ValueError identifies the nonempty four-axis contract.
- **Why:** Batch, channel and two spatial axes must be explicit.

### FNOInputTests.test_rejects_unsupported_dtype

This test aims to verify that FNO2d accepts only float32 inputs.

- **Test ID:** FN19
- **Given:** Float64, float16 or integer inputs.
- **When:** Evaluate the model.
- **Expect:** TypeError requires float32.
- **Why:** The pinned model's Fourier path uses complex64 parameters.

### FNOInputTests.test_rejects_wrong_channel_count

This test aims to verify that FNO2d rejects an incorrect number of input channels.

- **Test ID:** FN20
- **Given:** A model configured for two input channels and a one-channel input.
- **When:** Evaluate the model.
- **Expect:** ValueError requires two channels.
- **Why:** History and variable channels must match the model's lifting layer.

### FNOInputTests.test_rejects_odd_height

This test aims to verify that FNO2d rejects an odd grid height.

- **Test ID:** FN21
- **Given:** A float32 input on a 9x8 grid.
- **When:** Evaluate the model.
- **Expect:** ValueError requires even height.
- **Why:** The pinned backend uses an incorrect inverse frequency shift for odd heights.

## test_metrics.py

### ErrorMetricTests.test_l1_averages_trajectory_norms

This test aims to verify that l1_error averages complete trajectory L1 norms.

- **Test ID:** MT01
- **Given:** Two trajectories with errors [1, -2] and [4, 0].
- **When:** Compute l1_error.
- **Expect:** The mean of 3 and 4, namely 3.5.
- **Why:** L1 is a sum within each trajectory, not elementwise MAE.

### ErrorMetricTests.test_l2_averages_trajectory_norms

This test aims to verify that l2_error averages complete trajectory Euclidean norms.

- **Test ID:** MT02
- **Given:** Two trajectories with errors [3, 4] and [0, 2].
- **When:** Compute l2_error.
- **Expect:** The mean of 5 and 2, namely 3.5.
- **Why:** A global norm or RMSE would apply a different reduction.

### ErrorMetricTests.test_full_relative_averages_individual_ratios

This test aims to verify that relative_l2_full averages per-trajectory ratios.

- **Test ID:** MT03
- **Given:** Reference trajectories [3, 4] and [0, 2], with errors [0, 5] and [0, 1].
- **When:** Compute relative_l2_full.
- **Expect:** The mean of 1 and 0.5, namely 0.75.
- **Why:** A ratio of global norms would weight trajectories differently.

### ErrorMetricTests.test_per_step_relative_averages_each_time

This test aims to verify that relative_l2_per_step averages ratios at each time.

- **Test ID:** MT04
- **Given:** References [[2, 4], [4, 8]] and corresponding errors [[1, 2], [4, 2]].
- **When:** Compute relative_l2_per_step.
- **Expect:** The two time-step scores are [0.75, 0.375].
- **Why:** Keeping time separate exposes changes in forecast accuracy.

### ErrorMetricTests.test_full_relative_matches_reference

This test aims to verify that relative_l2_full matches the reference on nonzero multichannel trajectories.

- **Test ID:** MT05
- **Given:** Seeded float32 predictions and strictly positive references with shape (3, 4, 5, 6, 2).
- **When:** Compare the full relative errors.
- **Expect:** Both implementations return the same value to float32 tolerance.
- **Why:** The evaluation score must preserve the reference reduction.

### ErrorMetricTests.test_per_step_relative_matches_reference

This test aims to verify that relative_l2_per_step matches the reference on multichannel trajectories.

- **Test ID:** MT06
- **Given:** Seeded float32 predictions and strictly positive references with shape (3, 4, 5, 6, 2).
- **When:** Compare the relative errors at each time.
- **Expect:** Both implementations agree at float32 tolerance.
- **Why:** Forecast curves must use the reference's per-sample ratio and batch mean.

### ErrorMetricTests.test_full_relative_rejects_zero_trajectory

This test aims to verify that relative_l2_full rejects a zero reference trajectory.

- **Test ID:** MT07
- **Given:** A batch with one nonzero and one all-zero reference trajectory.
- **When:** Compute its full relative error.
- **Expect:** ValueError names the nonzero trajectory-norm requirement.
- **Why:** The ratio for the zero trajectory is mathematically undefined.

### ErrorMetricTests.test_per_step_relative_rejects_zero_frame

This test aims to verify that relative_l2_per_step rejects a zero reference frame.

- **Test ID:** MT08
- **Given:** A nonzero trajectory whose second reference frame is all zero.
- **When:** Compute per-step relative error.
- **Expect:** ValueError names the nonzero frame-norm requirement.
- **Why:** A nonzero trajectory norm does not make every frame ratio defined.

### ErrorMetricTests.test_error_rejects_broadcastable_shapes

This test aims to verify that error metrics reject different tensor shapes.

- **Test ID:** MT09
- **Given:** A prediction with two trajectories and a reference with one.
- **When:** Call each error metric.
- **Expect:** ValueError requires the same shape.
- **Why:** Broadcasting would compare a trajectory against the wrong target silently.

### ErrorMetricTests.test_error_rejects_dtype_mismatch

This test aims to verify that error metrics reject mixed input dtypes.

- **Test ID:** MT10
- **Given:** Identical trajectory shapes in float32 and float64.
- **When:** Compute l2_error.
- **Expect:** ValueError requires matching dtypes and devices.
- **Why:** Silent promotion can alter numerical comparisons and runtime.

### ErrorMetricTests.test_metric_rejects_non_tensor

This test aims to verify that metrics reject inputs that are not tensors.

- **Test ID:** MT11
- **Given:** A Python list as the prediction.
- **When:** Compute l1_error.
- **Expect:** TypeError identifies prediction as requiring a tensor.
- **Why:** Implicit conversion would hide input ownership and device choice.

### ErrorMetricTests.test_metric_rejects_unsupported_dtype

This test aims to verify that metrics reject unsupported tensor dtypes.

- **Test ID:** MT12
- **Given:** Integer, boolean, complex or half-precision predictions.
- **When:** Compute l1_error.
- **Expect:** TypeError requires float32 or float64.
- **Why:** These metrics have not been verified for other precisions or complex fields.

### ErrorMetricTests.test_metric_rejects_empty_or_incorrect_axes

This test aims to verify that error metrics require five nonempty axes.

- **Test ID:** MT13
- **Given:** A four-dimensional tensor or an empty trajectory batch.
- **When:** Compute l1_error.
- **Expect:** ValueError identifies the five-axis layout requirement.
- **Why:** Empty averages and ambiguous trajectory axes have no defined score.

### ErrorMetricTests.test_metric_rejects_nonfinite_input

This test aims to verify that error metrics reject nonfinite field values.

- **Test ID:** MT14
- **Given:** A reference containing NaN, positive infinity or negative infinity.
- **When:** Compute l2_error.
- **Expect:** ValueError identifies the nonfinite reference.
- **Why:** Invalid data must not silently contaminate evaluation.

### ErrorMetricTests.test_metric_rejects_overflowed_result

This test aims to verify that l1_error rejects overflow during reduction.

- **Test ID:** MT15
- **Given:** Two finite float32 errors of 3e38 in one trajectory.
- **When:** Compute l1_error.
- **Expect:** ValueError reports the nonfinite result.
- **Why:** Finite inputs can still produce an unrepresentable metric.

### ErrorMetricTests.test_relative_rejects_overflowed_target_norm

This test aims to verify that relative_l2_full rejects an overflowed target norm.

- **Test ID:** MT16
- **Given:** A float32 reference with four finite values of 3e38 and an identical prediction.
- **When:** Compute the full relative error.
- **Expect:** ValueError reports the nonfinite norm.
- **Why:** Dividing by an overflowed norm would silently return a misleading zero.

### ErrorMetricTests.test_relative_error_retains_gradients

This test aims to verify that relative_l2_full retains prediction gradients.

- **Test ID:** MT17
- **Given:** One reference value 2 and a differentiable prediction 3.
- **When:** Backpropagate the relative L2 score.
- **Expect:** The prediction gradient is 1/2.
- **Why:** A metric used during optimization must not detach the computation.

### ErrorMetricTests.test_metrics_preserve_float64

This test aims to verify that error metrics preserve float64 precision.

- **Test ID:** MT18
- **Given:** Float64 prediction and nonzero reference trajectories.
- **When:** Compute each error metric.
- **Expect:** Every output has float64 dtype.
- **Why:** Converting to float32 would discard requested precision.

### EnergySpectrumTests.test_constant_field_is_dc_power

This test aims to verify that energy_spectrum puts constant-field power at zero frequency.

- **Test ID:** MT19
- **Given:** Two constant 4x6 fields, both equal to 3.
- **When:** Compute the spectrum.
- **Expect:** The zero-frequency bin is 9 and all other bins are zero.
- **Why:** FFT normalization must preserve mean squared field amplitude.

### EnergySpectrumTests.test_cosine_power_is_in_expected_shell

This test aims to verify that energy_spectrum places a cosine's power at its wavenumber.

- **Test ID:** MT20
- **Given:** A 6x8 field cos(2*pi*2*x/8).
- **When:** Compute its spectrum.
- **Expect:** Shell 2 has power 1/2 and every other shell is zero to float64 FFT tolerance.
- **Why:** Fourier normalization and positive/negative frequency contributions must agree.

### EnergySpectrumTests.test_corner_nyquist_is_included

This test aims to verify that energy_spectrum includes a corner Nyquist frequency.

- **Test ID:** MT21
- **Given:** A 4x4 alternating checkerboard of plus and minus one.
- **When:** Compute its spectrum.
- **Expect:** Shell 3 contains all its unit power.
- **Why:** Omitting high-frequency corner shells loses real represented signal power.

### EnergySpectrumTests.test_spectrum_obeys_parseval_for_odd_rectangular_batch

This test aims to verify that energy_spectrum retains the total power of rectangular fields.

- **Test ID:** MT22
- **Given:** Two seeded float64 fields of shape 5x8.
- **When:** Sum all spectrum shells.
- **Expect:** The sum equals the fields' mean squared amplitude to float64 FFT tolerance.
- **Why:** Parseval's identity detects omitted modes or incorrect normalization.

### EnergySpectrumTests.test_spectrum_matches_reference_bins

This test aims to verify that energy_spectrum matches the reference in its returned shells.

- **Test ID:** MT23
- **Given:** Three seeded float32 8x8 scalar fields.
- **When:** Compare bins zero through three with the reference spectrum.
- **Expect:** The shared bins agree to float32 FFT tolerance.
- **Why:** Extending the spectrum must preserve the reference's existing shell values.

### EnergySpectrumTests.test_spectrum_averages_batch_power

This test aims to verify that energy_spectrum averages power across fields.

- **Test ID:** MT24
- **Given:** Two constant fields with amplitudes one and three.
- **When:** Compute their spectrum.
- **Expect:** The zero-frequency bin contains (1 squared + 3 squared)/2 = 5.
- **Why:** Averaging the fields before squaring would lose sample variation.

### EnergySpectrumTests.test_spectrum_rejects_nonfinite_fields

This test aims to verify that energy_spectrum rejects nonfinite scalar fields.

- **Test ID:** MT25
- **Given:** A field with one NaN grid value.
- **When:** Compute its spectrum.
- **Expect:** ValueError identifies the nonfinite fields.
- **Why:** A single NaN contaminates every Fourier coefficient.

### EnergySpectrumTests.test_spectrum_retains_gradients

This test aims to verify that energy_spectrum retains gradients through shell aggregation.

- **Test ID:** MT26
- **Given:** A constant 2x2 differentiable field of ones.
- **When:** Backpropagate the sum of the spectrum.
- **Expect:** Every grid value has gradient 1/2.
- **Why:** The spectrum's power reduction should remain usable in differentiable calculations.

### EnergySpectrumTests.test_cuda_spectrum_matches_cpu

This test aims to verify that energy_spectrum produces the same result on CUDA and CPU.

- **Test ID:** MT27
- **Given:** The same seeded float32 scalar fields on CUDA and CPU.
- **When:** Compute each spectrum.
- **Expect:** The CUDA output remains on its input device and agrees with CPU within float32 tolerance.
- **Why:** Frequency masks and accumulators must work on the field's device.

## test_sno.py

### SNOTests.test_internal_mode_shape_follows_grid_size

This test aims to verify that SNO derives neuralop's mode shape from its grid.

- **Test ID:** SM00
- **Given:** An SNO configured for a 16 by 16 grid.
- **When:** Inspect its neuralop mode shape.
- **Expect:** Both dimensions are 16.
- **Why:** The required FNO placeholder must not contain an unrelated fixed mode count.

### SNOTests.test_uses_neuralop_fno_blocks

This test aims to verify that SNO uses neuralop's FNO blocks.

- **Test ID:** SM01
- **Given:** A two-layer SNO.
- **When:** Inspect its block stack.
- **Expect:** The stack is an FNOBlocks instance with two layers.
- **Why:** SNO and FNO must share the same surrounding operator blocks.

### SNOTests.test_blocks_use_shearlet_convolutions

This test aims to verify that SNO supplies shearlet convolutions to its FNO blocks.

- **Test ID:** SM02
- **Given:** A two-layer SNO.
- **When:** Inspect each block's spectral convolution.
- **Expect:** Both are ShearletConv2d instances.
- **Why:** The spectral layer is the intended distinction from the Fourier baseline.

### SNOTests.test_non_spectral_modules_match_fno

This test aims to verify that SNO and FNO have matching non-spectral modules.

- **Test ID:** SM03
- **Given:** SNO and FNO with six input channels, two outputs, width four and two layers.
- **When:** Compare all module paths and types outside the spectral convolutions.
- **Expect:** Both sets of paths and module types match.
- **Why:** Lifting, coordinates, skips, channel MLPs and projection must be shared architecture.

### SNOTests.test_non_spectral_weights_have_matching_shapes

This test aims to verify that SNO and FNO have matching non-spectral parameters.

- **Test ID:** SM04
- **Given:** SNO and FNO with the same input, output, width and depth.
- **When:** Compare non-spectral parameter names and shapes.
- **Expect:** All such names and shapes match exactly.
- **Why:** A controlled comparison must not change the surrounding learnable layers.

### SNOTests.test_zero_spectral_paths_match_fno_prediction

This test aims to verify that SNO and FNO compute the same non-spectral path.

- **Test ID:** SM05
- **Given:** Matching non-spectral weights and zeroed spectral paths in both models.
- **When:** Predict from the same six-channel input.
- **Expect:** Predictions agree within float32 tolerance.
- **Why:** Removing the spectral contributions should leave identical model computations.

### SNOTests.test_output_has_one_channel_per_field_component

This test aims to verify that SNO predicts one channel per field component.

- **Test ID:** SM06
- **Given:** Three history frames with two channels per frame on an 8x8 grid.
- **When:** Predict the next frame.
- **Expect:** The result is a tensor shaped (batch, 2, 8, 8).
- **Why:** SNO must use the same one-frame prediction contract as FNO.

### SNOTests.test_no_latest_frame_residual

This test aims to verify that SNO has no latest-frame output residual.

- **Test ID:** SM07
- **Given:** An SNO with all parameters set to zero and a nonzero history.
- **When:** Predict the next frame.
- **Expect:** The prediction is zero everywhere.
- **Why:** The baseline should not add the latest input frame to its output.

### SNOTests.test_shearlet_weights_affect_predictions

This test aims to verify that the shearlet convolution affects SNO predictions.

- **Test ID:** SM08
- **Given:** A model and a copy with both shearlet weight tensors set to zero.
- **When:** Predict from the same random input.
- **Expect:** Their predictions differ.
- **Why:** The model must actually use its learned shearlet spectral paths.

### SNOTests.test_shearlet_weights_receive_gradients

This test aims to verify that SNO backpropagates into the shearlet weights.

- **Test ID:** SM09
- **Given:** A model and a random history.
- **When:** Backpropagate the squared prediction mean.
- **Expect:** The first shearlet weight gradient is finite and nonzero.
- **Why:** The substituted spectral layer must be trainable.

### SNOTests.test_fixed_batch_loss_decreases

This test aims to verify that SNO can reduce prediction loss on a fixed batch.

- **Test ID:** SM10
- **Given:** Two fixed 8x8 histories and targets shifted by one pixel.
- **When:** Optimize the model for 20 Adam steps on that batch.
- **Expect:** Mean squared prediction error decreases.
- **Why:** The complete model needs a basic learning sanity check.

### SNOTests.test_training_grid_defaults_to_grid_size

This test aims to verify that SNO defaults train_grid_size to grid_size.

- **Test ID:** SM11
- **Given:** An 8x8 model without an explicit training grid.
- **When:** Construct the model.
- **Expect:** Its training grid is 8.
- **Why:** Training and inference on the same grid need only one grid setting.

### SNOTests.test_checkpoint_round_trip_preserves_prediction

This test aims to verify that an SNO checkpoint restores its prediction.

- **Test ID:** SM12
- **Given:** Two SNO models with identical configuration and one 8x8 input.
- **When:** Load the first model's state into the second.
- **Expect:** Their predictions match exactly on CPU.
- **Why:** Saved model weights must reproduce later evaluations.

### SNOTests.test_checkpoint_works_when_nested_in_module

This test aims to verify that a nested SNO can restore its state.

- **Test ID:** SM13
- **Given:** Two sequential modules containing identically configured SNO models.
- **When:** Load the first module's state into the second.
- **Expect:** Loading succeeds without missing or unexpected state keys.
- **Why:** Lightning and other training modules nest the model.

### SNOTests.test_weights_transfer_to_finer_grid

This test aims to verify that SNO weights can be applied to a finer grid.

- **Test ID:** SM14
- **Given:** An 8x8 trained-grid model and a 16x16 evaluation model referencing the 8x8 grid.
- **When:** Load the weights and predict on a 16x16 input.
- **Expect:** The prediction is finite with the expected 16x16 shape.
- **Why:** Resolution transfer must rebuild the shearlet basis for the evaluation grid.

### SNOTests.test_checkpoint_rejects_different_training_grid

This test aims to verify that SNO rejects weights from another training grid.

- **Test ID:** SM15
- **Given:** Two models on the same current grid but with training grids 8 and 16.
- **When:** Load one's weights into the other.
- **Expect:** RuntimeError identifies incompatible shearlet construction settings.
- **Why:** Identical learned weight shapes do not make different frequency bases interchangeable.

### SNOTests.test_grid_size_must_be_even

This test aims to verify that SNO rejects an odd current-grid size.

- **Test ID:** SM16
- **Given:** A grid size of nine.
- **When:** Construct the model.
- **Expect:** ValueError requires an even grid.
- **Why:** The SNO baseline follows the same spatial contract as FNO2d.

### SNOTests.test_grid_size_requires_integer

This test aims to verify that SNO rejects noninteger current-grid sizes.

- **Test ID:** SM17
- **Given:** A current grid size of True or 8.0.
- **When:** Construct the model with each value.
- **Expect:** TypeError identifies grid_size.
- **Why:** The current grid must have an explicit integer size.

### SNOTests.test_grid_size_has_minimum

This test aims to verify that SNO rejects a current-grid size below two.

- **Test ID:** SM18
- **Given:** A current grid size of one.
- **When:** Construct the model.
- **Expect:** ValueError identifies grid_size.
- **Why:** The frequency grid must contain at least two points per axis.

### SNOTests.test_training_grid_size_requires_integer

This test aims to verify that SNO rejects noninteger training-grid sizes.

- **Test ID:** SM19
- **Given:** A training grid size of True or 8.0.
- **When:** Construct the model with each value.
- **Expect:** TypeError identifies train_grid_size.
- **Why:** The grid defining the shearlet basis must have an explicit integer size.

### SNOTests.test_training_grid_size_has_minimum

This test aims to verify that SNO rejects a training-grid size below two.

- **Test ID:** SM20
- **Given:** A training grid size of one.
- **When:** Construct the model.
- **Expect:** ValueError identifies train_grid_size.
- **Why:** The reference frequency grid must contain at least two points per axis.

### SNOTests.test_nonpositive_history_is_rejected

This test aims to verify that SNO rejects a nonpositive history length.

- **Test ID:** SM21
- **Given:** A history length of zero.
- **When:** Construct the model.
- **Expect:** ValueError identifies history.
- **Why:** Prediction requires at least one input frame.

### SNOTests.test_history_requires_integer

This test aims to verify that SNO rejects a noninteger history length.

- **Test ID:** SM22
- **Given:** A boolean history length.
- **When:** Construct the model.
- **Expect:** TypeError identifies history.
- **Why:** A frame count must be an explicit integer.

### SNOTests.test_nonpositive_field_channels_are_rejected

This test aims to verify that SNO rejects a nonpositive field-channel count.

- **Test ID:** SM23
- **Given:** Zero channels per frame.
- **When:** Construct the model.
- **Expect:** ValueError identifies channels_per_frame.
- **Why:** Each frame must contain at least one field component.

### SNOTests.test_field_channels_require_integer

This test aims to verify that SNO rejects a noninteger field-channel count.

- **Test ID:** SM24
- **Given:** A boolean field-channel count.
- **When:** Construct the model.
- **Expect:** TypeError identifies channels_per_frame.
- **Why:** A field-channel count must be an explicit integer.

### SNOTests.test_hidden_channels_match_fno_minimum

This test aims to verify that SNO enforces the FNO baseline's minimum width.

- **Test ID:** SM25
- **Given:** A hidden width of one.
- **When:** Construct the model.
- **Expect:** ValueError identifies hidden_channels.
- **Why:** The shared channel MLP must have a nonempty hidden layer.

### SNOTests.test_layer_count_must_be_positive

This test aims to verify that SNO rejects a nonpositive layer count.

- **Test ID:** SM26
- **Given:** Zero operator layers.
- **When:** Construct the model.
- **Expect:** ValueError identifies n_layers.
- **Why:** The model requires at least one spectral block.

### SNOTests.test_wrong_channel_count_is_rejected

This test aims to verify that SNO rejects a history with the wrong number of channels.

- **Test ID:** SM27
- **Given:** A model expecting three frames with two channels and an input with five channels.
- **When:** Predict a frame.
- **Expect:** ValueError reports that six input channels are required.
- **Why:** Time and field channels must be packed consistently.

### SNOTests.test_wrong_grid_is_rejected

This test aims to verify that SNO rejects a history from the wrong spatial grid.

- **Test ID:** SM28
- **Given:** An 8x8 model and a 10x10 history.
- **When:** Predict a frame.
- **Expect:** ValueError reports the required 8x8 grid.
- **Why:** The shearlet basis is built for the model's grid.

### SNOTests.test_wrong_dtype_is_rejected

This test aims to verify that SNO rejects a history with an unsupported dtype.

- **Test ID:** SM29
- **Given:** An 8x8 model and a float64 history.
- **When:** Predict a frame.
- **Expect:** TypeError requires float32.
- **Why:** The shared FNO baseline and shearlet weights use float32.

### SNOTests.test_nontensor_history_is_rejected

This test aims to verify that SNO rejects a history that is not a tensor.

- **Test ID:** SM30
- **Given:** A Python list instead of a history tensor.
- **When:** Predict a frame.
- **Expect:** TypeError requests a torch.Tensor.
- **Why:** The model must not silently choose a tensor dtype or device.

### SNOTests.test_empty_batch_is_rejected

This test aims to verify that SNO rejects an empty history batch.

- **Test ID:** SM31
- **Given:** An 8x8 model and a tensor with zero batch elements.
- **When:** Predict a frame.
- **Expect:** ValueError states that axes must be nonempty.
- **Why:** A prediction requires at least one example.

### SNOTests.test_missing_batch_dimension_is_rejected

This test aims to verify that SNO rejects a history without a batch dimension.

- **Test ID:** SM32
- **Given:** A tensor shaped (channels, height, width).
- **When:** Predict a frame.
- **Expect:** ValueError describes the required four-dimensional shape.
- **Why:** The model must distinguish the batch from time and field channels.

### SNOTests.test_shear_schedule_cannot_be_changed_through_fourier_modes

This test aims to verify that SNO rejects changes to Fourier mode counts.

- **Test ID:** SM33
- **Given:** A model with a fixed shearlet schedule.
- **When:** Assign a new Fourier n_modes value.
- **Expect:** AttributeError identifies the shear schedule instead.
- **Why:** Fourier mode settings must not silently pretend to alter shearlet coverage.

### SNOTests.test_cuda_prediction_matches_cpu

This test aims to verify that SNO computes matching predictions on CPU and CUDA.

- **Test ID:** SM34
- **Given:** Matching SNO models and the same history on CPU and CUDA.
- **When:** Predict the next frame on each device.
- **Expect:** Predictions agree within float32 tolerance.
- **Why:** Moving shearlet buffers and parameters to a GPU must preserve model behavior.

### SNOTests.test_lightning_two_workers_synchronize_weights

This test aims to verify that Lightning synchronizes SNO weights across two workers.

- **Test ID:** SM35
- **Given:** A SNO and two CPU workers with different examples.
- **When:** Lightning runs one distributed training step.
- **Expect:** The learned shearlet weights update and agree across workers.
- **Why:** Multi-device training must synchronize the substituted spectral blocks.

## test_lsno.py

### LSNOTests.test_training_grid_defaults_to_current_grid

This test aims to verify that LSNO defaults train_grid_size to grid_size.

- **Test ID:** LM21
- **Given:** An 8x8 model with no explicit training grid.
- **When:** Construct the model.
- **Expect:** Its training grid is 8.
- **Why:** A model trained and evaluated at the same resolution needs only one grid setting.

### LSNOTests.test_grid_size_requires_integer

This test aims to verify that LSNO rejects a noninteger grid_size.

- **Test ID:** LM22
- **Given:** An inference grid size of True or 8.0.
- **When:** Construct the model.
- **Expect:** TypeError names grid_size.
- **Why:** Spatial resolution must be an explicit integer.

### LSNOTests.test_grid_size_has_minimum_size

This test aims to verify that LSNO rejects an grid_size below two.

- **Test ID:** LM23
- **Given:** An inference grid size of one.
- **When:** Construct the model.
- **Expect:** ValueError names grid_size.
- **Why:** Periodic spatial grids must contain at least two points per axis.

### LSNOTests.test_training_grid_requires_integer

This test aims to verify that LSNO rejects a noninteger train_grid_size.

- **Test ID:** LM24
- **Given:** A training grid size of True or 8.0.
- **When:** Construct the model.
- **Expect:** TypeError names train_grid_size.
- **Why:** The grid that defines learned shearlet statistics must be an explicit integer.

### LSNOTests.test_training_grid_has_minimum_size

This test aims to verify that LSNO rejects a train_grid_size below two.

- **Test ID:** LM25
- **Given:** A training grid size of one.
- **When:** Construct the model.
- **Expect:** ValueError names train_grid_size.
- **Why:** Shearlet reference frequencies require a grid of at least two points per axis.

### LSNOTests.test_channels_per_frame_keyword_controls_output_channels

This test aims to verify that LSNO uses channels_per_frame as the number of output channels.

- **Test ID:** LM20
- **Given:** Two history frames with two field components each on an 8x8 grid.
- **When:** Construct LSNO with channels_per_frame=2 and predict from four channels.
- **Expect:** The prediction contains two channels for the next frame.
- **Why:** The model must return one predicted value for each field component.

### LSNOTests.test_initial_prediction_is_latest_frame

This test aims to verify that LSNO initially predicts the latest input frame.

- **Test ID:** LM01
- **Given:** A new model with three history frames and two variables on an 8x8 grid.
- **When:** Predict from a six-channel input.
- **Expect:** The two output channels equal the last two input channels within interpolation tolerance.
- **Why:** The warp starts at identity and the final correction projection starts at zero.

### LSNOTests.test_initial_velocity_penalty_is_zero

This test aims to verify that LSNO initially returns a zero velocity penalty.

- **Test ID:** LM02
- **Given:** A new model and an 8x8 input.
- **When:** Inspect the auxiliary regularization value.
- **Expect:** The scalar is zero.
- **Why:** The initial stream functions produce zero velocities.

### LSNOTests.test_prediction_matches_reference

This test aims to verify that LSNO matches the reference one-step prediction.

- **Test ID:** LM03
- **Given:** Matching nonzero models and three history frames of two variables on a 16x16 grid.
- **When:** Predict the next frame.
- **Expect:** Predictions agree within float32 tolerance.
- **Why:** Transport, periodic features, shearlet blocks and the residual must compose correctly.

### LSNOTests.test_transported_latest_frame_matches_reference

This test aims to verify that LSNO exposes the reference transported latest frame.

- **Test ID:** LM04
- **Given:** Matching nonzero models and a six-channel history on a 16x16 grid.
- **When:** Inspect z_last in each auxiliary result.
- **Expect:** The two transported latest frames agree within float32 tolerance.
- **Why:** The training alignment term must use the same transported target variables.

### LSNOTests.test_velocity_penalty_matches_reference

This test aims to verify that LSNO computes the reference velocity penalty.

- **Test ID:** LM05
- **Given:** Matching nonzero models with velocity coefficient 0.001.
- **When:** Inspect the auxiliary reg scalar for the same 16x16 history.
- **Expect:** Both penalties agree within float32 tolerance.
- **Why:** The training objective needs the reference velocity coefficient and reduction.

### LSNOTests.test_input_gradient_matches_reference

This test aims to verify that LSNO produces the reference input gradient.

- **Test ID:** LM06
- **Given:** Matching nonzero models and separate copies of a six-channel 16x16 history.
- **When:** Backpropagate the squared prediction sum through each model.
- **Expect:** Input gradients agree within float32 tolerance.
- **Why:** Rollout training depends on gradients through the full prediction and transport path.

### LSNOTests.test_shearlet_gradient_matches_reference

This test aims to verify that LSNO produces the reference shearlet weight gradient.

- **Test ID:** LM07
- **Given:** Matching nonzero models and a six-channel 16x16 history.
- **When:** Backpropagate the squared prediction sum through each model.
- **Expect:** The first shearlet layer's weight gradients agree within float32 tolerance.
- **Why:** The correction must train its spectral channel mixers like the reference.

### LSNOTests.test_warp_gradient_matches_reference

This test aims to verify that LSNO produces the reference warp projection gradient.

- **Test ID:** LM08
- **Given:** Matching nonzero models and a six-channel 16x16 history.
- **When:** Backpropagate the squared prediction sum through each model.
- **Expect:** Gradients of the final stream projection agree within float32 tolerance.
- **Why:** Both the transported residual and correction must train the transport map correctly.

### LSNOTests.test_adam_update_matches_reference

This test aims to verify that LSNO matches a reference Adam update.

- **Test ID:** LM18
- **Given:** Matching nonzero models, one history, a target and matching Adam optimizers.
- **When:** Update each model with prediction, alignment and velocity losses.
- **Expect:** The updated shearlet and stream projection weights agree within float32 tolerance.
- **Why:** A matching forward pass must also lead to the same training update.

### LSNOTests.test_fits_small_fixed_batch

This test aims to verify that LSNO can reduce prediction loss on a fixed batch.

- **Test ID:** LM19
- **Given:** Two fixed 8x8 histories and targets shifted one pixel horizontally.
- **When:** Optimize the model for 20 Adam steps on that batch.
- **Expect:** Mean squared prediction error decreases.
- **Why:** The complete warp and shearlet model needs a basic learning sanity check.

### LSNOTests.test_warp_only_skips_core

This test aims to verify that LSNO does not evaluate its core in warp-only mode.

- **Test ID:** LM09
- **Given:** A model in warp-only mode and a core observed for calls.
- **When:** Predict from a history.
- **Expect:** The core is not called and the prediction is z_last.
- **Why:** Transport pretraining must not train or depend on the correction network.

### LSNOTests.test_warp_only_matches_reference

This test aims to verify that LSNO matches the reference during transport-only pretraining.

- **Test ID:** LM10
- **Given:** Matching nonzero models with warp_only enabled.
- **When:** Predict from the same six-channel history.
- **Expect:** Transport-only predictions agree within float32 tolerance.
- **Why:** Pretraining must optimize the same warped latest frame as joint training.

### LSNOTests.test_fine_grid_prediction_matches_reference

This test aims to verify that LSNO transfers its weights to a finer grid.

- **Test ID:** LM11
- **Given:** Weights from a 16x16 model and a 32x32 model using the 16x16 reference grid.
- **When:** Load the weights and predict on the finer grid alongside the reference.
- **Expect:** The transferred predictions agree within float32 tolerance.
- **Why:** The shearlet basis and smoothing must use the training-grid conventions after transfer.

### LSNOTests.test_incompatible_reference_grid_is_rejected_on_load

This test aims to verify that LSNO rejects a checkpoint from a different reference grid.

- **Test ID:** LM12
- **Given:** Two models with the same current grid and different training reference grids.
- **When:** Load the first model's state into the second.
- **Expect:** RuntimeError reports incompatible shearlet construction settings.
- **Why:** Identical weight shapes do not make different reference statistics interchangeable.

### LSNOTests.test_grid_mismatch_is_rejected

This test aims to verify that LSNO rejects a history from the wrong grid.

- **Test ID:** LM13
- **Given:** An 8x8 model and a 10x10 input history.
- **When:** Predict a frame.
- **Expect:** ValueError reports the expected 8x8 spatial shape.
- **Why:** The shearlet basis was constructed for a specific grid.

### LSNOTests.test_history_must_be_positive

This test aims to verify that LSNO rejects a nonpositive history length.

- **Test ID:** LM14
- **Given:** A history length of zero.
- **When:** Construct a model.
- **Expect:** ValueError requires a positive history.
- **Why:** A prediction needs at least one input frame.

### LSNOTests.test_nonfinite_velocity_weight_is_rejected

This test aims to verify that LSNO rejects a nonfinite velocity coefficient.

- **Test ID:** LM15
- **Given:** A velocity coefficient of infinity.
- **When:** Construct a model.
- **Expect:** ValueError requires a finite coefficient.
- **Why:** An infinite coefficient would make the returned regularization nonfinite.

### LSNOTests.test_negative_velocity_weight_is_rejected

This test aims to verify that LSNO rejects a negative velocity coefficient.

- **Test ID:** LM26
- **Given:** A velocity coefficient of -0.001.
- **When:** Construct a model.
- **Expect:** ValueError names w_v and requires a nonnegative coefficient.
- **Why:** A negative penalty rewards increasing velocity instead of regularizing it.

### LSNOTests.test_negative_alignment_weight_is_rejected

This test aims to verify that LSNO rejects a negative alignment coefficient.

- **Test ID:** LM27
- **Given:** An alignment coefficient of -0.2.
- **When:** Construct a model.
- **Expect:** ValueError names w_align and requires a nonnegative coefficient.
- **Why:** An invalid alignment objective must fail before launching training.

### LSNOTests.test_zero_velocity_weight_is_accepted

This test aims to verify that LSNO accepts a disabled velocity penalty.

- **Test ID:** LM28
- **Given:** A velocity coefficient of zero on an 8x8 grid with two warp modes.
- **When:** Construct a model.
- **Expect:** Its velocity coefficient remains zero.
- **Why:** Turning off regularization is a valid experiment setting.

### LSNOTests.test_zero_alignment_weight_is_accepted

This test aims to verify that LSNO accepts a disabled alignment loss.

- **Test ID:** LM29
- **Given:** An alignment coefficient of zero on an 8x8 grid with two warp modes.
- **When:** Construct a model.
- **Expect:** Its alignment coefficient remains zero.
- **Why:** Joint training can use prediction loss without an alignment term.

### LSNOTests.test_cuda_prediction_matches_cpu

This test aims to verify that LSNO produces matching predictions on CPU and CUDA.

- **Test ID:** LM16
- **Given:** A nonzero model and the same 16x16 history on CPU and CUDA.
- **When:** Predict on each device.
- **Expect:** The predictions agree within float32 tolerance.
- **Why:** Moving all warp and shearlet components to a GPU must preserve their behavior.

### LSNOTests.test_lightning_distributed_training_synchronizes_weights

This test aims to verify that Lightning can train LSNO on two workers.

- **Test ID:** LM17
- **Given:** Two CPU workers and a nonzero LSNO with both spectral components.
- **When:** Run one distributed Lightning training step.
- **Expect:** The shearlet and Fourier weights update and agree across workers.
- **Why:** Multi-device training must synchronize both model components.

## test_stream_warp.py

### PeriodicSamplingTests.test_identity_sampling_preserves_values

This test aims to verify that periodic_sample preserves a field at identity coordinates.

- **Test ID:** SW01
- **Given:** A 6x7 field with distinct pixel values.
- **When:** Sample its grid coordinates using bilinear or bicubic interpolation.
- **Expect:** The output agrees with the input within float32 tolerance.
- **Why:** The identity map must preserve the supplied field.

### PeriodicSamplingTests.test_one_pixel_translation_wraps

This test aims to verify that periodic_sample wraps a one-pixel horizontal translation.

- **Test ID:** SW02
- **Given:** A 6x7 field and coordinates shifted by 2/(7-1).
- **When:** Sample the field at the shifted coordinates.
- **Expect:** Values shift left by one pixel with the first column wrapping to the last.
- **Why:** The sampler must use the actual seven-pixel periodic length.

### PeriodicSamplingTests.test_fractional_translation_interpolates_across_seam

This test aims to verify that periodic_sample interpolates across the periodic seam.

- **Test ID:** SW03
- **Given:** Columns [0, 1, 2, 3] repeated along both rows.
- **When:** Sample halfway between the last and first columns.
- **Expect:** The interpolated value is 1.5.
- **Why:** Fractional paths crossing the boundary must use values on both sides.

### PeriodicSamplingTests.test_periodic_sampler_matches_reference_bicubic

This test aims to verify that periodic_sample matches the reference bicubic interpolation.

- **Test ID:** SW04
- **Given:** A 6x7 random field and coordinates inside and outside its domain.
- **When:** Sample both implementations in bicubic mode.
- **Expect:** Results are equal within float32 tolerance.
- **Why:** The eventual transported field must use the intended interpolation formula.

### PeriodicSamplingTests.test_bilinear_coordinates_receive_gradients

This test aims to verify that periodic_sample differentiates with respect to coordinates.

- **Test ID:** SW27
- **Given:** A field that increases by one per horizontal pixel and an interior coordinate.
- **When:** Backpropagate through a bilinear sample.
- **Expect:** The horizontal coordinate gradient is 1.5 on a four-pixel grid.
- **Why:** The transport predictor must receive gradients through sampled field values.

### PeriodicSamplingTests.test_invalid_interpolation_mode_is_rejected

This test aims to verify that periodic_sample rejects an unsupported interpolation mode.

- **Test ID:** SW05
- **Given:** A valid field and grid, and mode 'nearest'.
- **When:** Sample the field.
- **Expect:** ValueError names the supported modes.
- **Why:** An unsupported choice must not silently use a different interpolation.

### PeriodicSamplingTests.test_grid_batch_must_match_field

This test aims to verify that periodic_sample rejects a grid with a different batch size.

- **Test ID:** SW06
- **Given:** A field with two examples and a grid with one example.
- **When:** Sample the field.
- **Expect:** ValueError identifies the required batch agreement.
- **Why:** Coordinates must be supplied explicitly for every field.

### PeriodicSamplingTests.test_grid_dtype_must_match_field

This test aims to verify that periodic_sample rejects coordinates with a different dtype.

- **Test ID:** SW07
- **Given:** A float32 field and float64 grid.
- **When:** Sample the field.
- **Expect:** TypeError names the dtype mismatch.
- **Why:** Interpolation must not silently change precision.

### StreamWarpTests.test_initialized_parameters_match_reference

This test aims to verify that StreamWarp initializes parameters like the reference warp.

- **Test ID:** SW30
- **Given:** Identical settings for a single-channel warp and the same PyTorch random seed.
- **When:** Construct each warp.
- **Expect:** Every named parameter is exactly equal.
- **Why:** The Fourier weights must use the same initialization and draw order as the reference.

### StreamWarpTests.test_initial_map_is_identity

This test aims to verify that StreamWarp initially returns the identity map.

- **Test ID:** SW08
- **Given:** A newly initialized two-flow warp and two 8x10 inputs.
- **When:** Predict the map.
- **Expect:** Every map equals the grid's identity coordinates.
- **Why:** The zero-initialized stream projection starts transport without displacement.

### StreamWarpTests.test_initial_velocities_are_zero

This test aims to verify that StreamWarp initially predicts zero velocities.

- **Test ID:** SW09
- **Given:** A newly initialized two-flow warp and an 8x8 input.
- **When:** Predict its velocities.
- **Expect:** Both velocity fields are zero.
- **Why:** No initial transport should be introduced before the stream projection learns.

### StreamWarpTests.test_velocities_match_reference

This test aims to verify that StreamWarp predicts the reference velocities.

- **Test ID:** SW10
- **Given:** Matching nonzero warp parameters and two-channel 12x13 inputs.
- **When:** Predict velocities with both implementations.
- **Expect:** Corresponding velocity fields agree within float32 tolerance.
- **Why:** The Fourier blocks must reproduce the intended stream predictor.

### StreamWarpTests.test_fourier_blocks_match_reference_at_minimum_grids

This test aims to verify that StreamWarp keeps the reference Fourier blocks on small grids.

- **Test ID:** SW28
- **Given:** One mode on a 2x2 grid and two modes on a 4x3 or 5x3 grid.
- **When:** Apply matching warp and reference spectral layers.
- **Expect:** Their predictions agree within float32 tolerance.
- **Why:** The convolution must include the correct real-FFT frequencies on small grids.

### StreamWarpTests.test_map_matches_reference

This test aims to verify that StreamWarp composes the reference flow maps.

- **Test ID:** SW11
- **Given:** Matching nonzero warp parameters and a two-channel 12x13 input.
- **When:** Predict each composed coordinate map.
- **Expect:** The maps agree within float32 tolerance.
- **Why:** Scaling, squaring and flow composition must preserve the reference operation.

### StreamWarpTests.test_input_gradient_matches_reference

This test aims to verify that StreamWarp produces the reference input gradient.

- **Test ID:** SW12
- **Given:** Matching nonzero warp parameters and separate copies of a 12x13 input.
- **When:** Backpropagate the squared map sum in each implementation.
- **Expect:** Input gradients agree within float32 tolerance.
- **Why:** Training must propagate the map's loss back to preceding model components.

### StreamWarpTests.test_lifting_weight_gradient_matches_reference

This test aims to verify that StreamWarp produces the reference lifting gradient.

- **Test ID:** SW13
- **Given:** Matching nonzero warp parameters and a 12x13 input.
- **When:** Backpropagate the squared map sum in each implementation.
- **Expect:** Their lifting-layer weight gradients agree within float32 tolerance.
- **Why:** The learned stream predictor must receive the intended training signal.

### StreamWarpTests.test_fourier_weight_gradient_matches_reference

This test aims to verify that StreamWarp produces the reference Fourier weight gradient.

- **Test ID:** SW26
- **Given:** Matching nonzero warp parameters and a 12x13 input.
- **When:** Backpropagate the squared map sum in each implementation.
- **Expect:** Gradients of the positive and negative Fourier blocks match the reference.
- **Why:** Both sets of learned Fourier frequencies must receive the intended training signal.

### StreamWarpTests.test_cuda_map_matches_cpu

This test aims to verify that StreamWarp computes the same map on CPU and CUDA.

- **Test ID:** SW29
- **Given:** Matching nonzero stream warps and an identical 12x13 field on each device.
- **When:** Compute the map on CPU and on CUDA.
- **Expect:** The maps agree within float32 tolerance.
- **Why:** Moving the module to a GPU must preserve its numerical behavior.

### StreamWarpTests.test_velocity_is_discretely_divergence_free

This test aims to verify that StreamWarp constructs discretely divergence-free velocities.

- **Test ID:** SW14
- **Given:** A warp with a nonzero stream projection on a 12x13 grid.
- **When:** Apply the same periodic central differences to its velocity components.
- **Expect:** The discrete divergence is zero within float32 tolerance.
- **Why:** Taking the perpendicular gradient of a stream function should cancel divergence.

### StreamWarpTests.test_constant_velocity_integrates_to_same_displacement

This test aims to verify that StreamWarp integrates a constant velocity over unit time.

- **Test ID:** SW15
- **Given:** A constant horizontal velocity 0.3 and vertical velocity -0.2.
- **When:** Apply four scaling-and-squaring steps.
- **Expect:** The displacement equals the supplied velocity at every point.
- **Why:** Constant translation is an independently known flow solution.

### StreamWarpTests.test_constant_flows_compose_to_translation_sum

This test aims to verify that StreamWarp composes two constant flows.

- **Test ID:** SW16
- **Given:** Horizontal translation 0.2 followed by vertical translation -0.3.
- **When:** Compose their maps.
- **Expect:** The output coordinates equal the identity plus both translations.
- **Why:** Composition must retain the contribution of every predicted flow.

### StreamWarpTests.test_odd_height_matches_reference

This test aims to verify that StreamWarp matches the reference on an odd-height grid.

- **Test ID:** SW17
- **Given:** Matching nonzero warps and a 9x8 field with two input channels.
- **When:** Predict the map on each implementation.
- **Expect:** The maps agree within float32 tolerance.
- **Why:** Fourier blocks must preserve the reference behavior for odd heights.

### StreamWarpTests.test_grid_must_fit_modes

This test aims to verify that StreamWarp rejects a grid too small for its Fourier modes.

- **Test ID:** SW18
- **Given:** An 8x8 field and five modes.
- **When:** Predict velocities.
- **Expect:** ValueError identifies the grid as too small for the modes.
- **Why:** The requested positive and negative frequency blocks must fit without overlap.

### StreamWarpTests.test_grid_must_fit_smoothing_kernel

This test aims to verify that StreamWarp rejects a grid too small for Gaussian padding.

- **Test ID:** SW19
- **Given:** An 8x8 field, two modes and Gaussian sigma 4.
- **When:** Predict velocities.
- **Expect:** ValueError identifies the grid as too small for sigma.
- **Why:** Circular padding cannot wrap a kernel radius larger than the field.

### StreamWarpTests.test_wrong_input_channels_are_rejected

This test aims to verify that StreamWarp rejects the wrong number of input channels.

- **Test ID:** SW20
- **Given:** A two-channel warp and a one-channel input.
- **When:** Predict velocities.
- **Expect:** ValueError reports the expected channel count.
- **Why:** The lifting layer must receive the configured input history.

### StreamWarpTests.test_nonpositive_sigma_is_rejected

This test aims to verify that StreamWarp rejects nonpositive Gaussian sigma.

- **Test ID:** SW21
- **Given:** Sigma zero or minus one.
- **When:** Construct a warp.
- **Expect:** ValueError requires a positive sigma.
- **Why:** The Gaussian kernel divides by sigma.

### StreamWarpTests.test_nonfinite_real_settings_are_rejected

This test aims to verify that StreamWarp rejects nonfinite real settings.

- **Test ID:** SW22
- **Given:** NaN sigma or infinite scale.
- **When:** Construct a warp.
- **Expect:** ValueError identifies the nonfinite setting.
- **Why:** Such values cannot produce finite Gaussian or velocity calculations.

### StreamWarpTests.test_negative_steps_are_rejected

This test aims to verify that StreamWarp rejects a negative squaring-step count.

- **Test ID:** SW23
- **Given:** A requested step count of minus one.
- **When:** Construct a warp.
- **Expect:** ValueError requires a nonnegative count.
- **Why:** Scaling and squaring cannot perform a negative number of iterations.

### StreamWarpTests.test_noninteger_modes_are_rejected

This test aims to verify that StreamWarp rejects a noninteger mode count.

- **Test ID:** SW24
- **Given:** A mode count of 2.5 or True.
- **When:** Construct a warp.
- **Expect:** TypeError requires an integer mode count.
- **Why:** A Fourier frequency count must not depend on implicit conversion.

### StreamWarpTests.test_lightning_distributed_training_synchronizes_parameters

This test aims to verify that Lightning can train StreamWarp on two workers.

- **Test ID:** SW25
- **Given:** Two CPU workers and a warp with complex Fourier weights.
- **When:** Lightning runs one distributed training step.
- **Expect:** The Fourier weights update and agree across workers.
- **Why:** Multi-device training must support and synchronize every warp parameter.

## test_shearlet_convolution.py

### ShearletConvolutionTests.test_initial_weights_match_reference

This test aims to verify that ShearletConv2d initializes weights like the reference layer.

- **Test ID:** SC01
- **Given:** A fixed PyTorch seed, three channels and a 16x16 grid.
- **When:** Initialize each layer from the same seed.
- **Expect:** Every learned weight is identical.
- **Why:** A comparison should start from the same reference distribution and draw order.

### ShearletConvolutionTests.test_prediction_matches_reference

This test aims to verify that ShearletConv2d matches the reference prediction.

- **Test ID:** SC02
- **Given:** Matching weights and float32 inputs on a 16x16 grid.
- **When:** Apply both layers.
- **Expect:** Their output tensors agree within float32 tolerance.
- **Why:** The new layer must use the same learned frequency multiplier.

### ShearletConvolutionTests.test_input_gradients_match_reference

This test aims to verify that ShearletConv2d produces the reference input gradient.

- **Test ID:** SC03
- **Given:** Matching layers and two independent copies of the same 16x16 input.
- **When:** Backpropagate the squared output sum through each layer.
- **Expect:** Their input gradients agree within float32 tolerance.
- **Why:** Earlier model layers must receive the same training signal.

### ShearletConvolutionTests.test_weight_gradients_match_reference

This test aims to verify that ShearletConv2d produces the reference weight gradient.

- **Test ID:** SC04
- **Given:** Matching layers and a float32 input on a 16x16 grid.
- **When:** Backpropagate the squared output sum through each layer.
- **Expect:** Their learned weight gradients agree within float32 tolerance.
- **Why:** The trainable spectral weights must receive the intended update signal.

### ShearletConvolutionTests.test_lowpass_weight_maps_constant_fields

This test aims to verify that ShearletConv2d applies the lowpass weight to constant fields.

- **Test ID:** SC05
- **Given:** One channel, constant input three and all weights zero except a lowpass weight of two.
- **When:** Apply the convolution on an 8x8 grid.
- **Expect:** Every output value is six.
- **Why:** The zero-frequency multiplier has an independently known spatial result.

### ShearletConvolutionTests.test_transferred_weights_match_reference

This test aims to verify that ShearletConv2d transfers trained weights to a finer grid.

- **Test ID:** SC06
- **Given:** Weights from an 8x8 layer and a 16x16 layer using the same reference and schedule.
- **When:** Load the saved weights into the finer layer and evaluate the same input in the reference layer.
- **Expect:** The transferred predictions agree within float32 tolerance.
- **Why:** Resolution transfer must retain the learned weights and use the reference cutoff.

### ShearletConvolutionTests.test_buffers_follow_device

This test aims to verify that ShearletConv2d moves its basis with the module.

- **Test ID:** SC07
- **Given:** A shearlet convolution and an available CUDA device.
- **When:** Move the layer to CUDA.
- **Expect:** Both basis buffers and the learned weights are on CUDA.
- **Why:** Lightning moves modules to their assigned devices for multi-GPU training.

### ShearletConvolutionTests.test_basis_is_not_saved_in_state_dict

This test aims to verify that ShearletConv2d excludes the basis arrays from its state dictionary.

- **Test ID:** SC08
- **Given:** A shearlet convolution with computed basis buffers.
- **When:** Inspect its state dictionary.
- **Expect:** It contains the weight and construction settings, but no basis arrays.
- **Why:** A new grid must rebuild its own basis while loading the learned weights.

### ShearletConvolutionTests.test_rejects_state_with_different_shear_schedule

This test aims to verify that ShearletConv2d rejects weights from a different shear schedule.

- **Test ID:** SC19
- **Given:** Two layers with schedules (1, 2) and (2, 1), which have the same band count.
- **When:** Load the first layer's weights into the second.
- **Expect:** RuntimeError identifies incompatible construction settings.
- **Why:** Equal parameter shapes do not make the two band orderings interchangeable.

### ShearletConvolutionTests.test_rejects_state_with_different_reference_size

This test aims to verify that ShearletConv2d rejects weights from a different reference size.

- **Test ID:** SC20
- **Given:** Two layers with the same grid and schedule, but reference sizes 8 and 16.
- **When:** Load the first layer's weights into the second.
- **Expect:** RuntimeError identifies incompatible construction settings.
- **Why:** Different reference grids produce different basis statistics and frequency cutoffs.

### ShearletConvolutionTests.test_channels_require_positive_values

This test aims to verify that ShearletConv2d rejects nonpositive channel counts.

- **Test ID:** SC09
- **Given:** Channel counts of zero and negative one.
- **When:** Construct the layer with each count.
- **Expect:** ValueError identifies the invalid count.
- **Why:** A channel dimension must contain at least one channel.

### ShearletConvolutionTests.test_channels_require_integer

This test aims to verify that ShearletConv2d rejects noninteger channel counts.

- **Test ID:** SC15
- **Given:** Channel counts True and 1.5.
- **When:** Construct the layer with each count.
- **Expect:** TypeError identifies the invalid count.
- **Why:** A channel dimension must be an explicit integer.

### ShearletConvolutionTests.test_rejects_wrong_input_grid

This test aims to verify that ShearletConv2d rejects an input with the wrong grid.

- **Test ID:** SC10
- **Given:** A two-channel 8x8 layer and an input with an 8x9 grid.
- **When:** Apply the layer to the input.
- **Expect:** ValueError describes the required shape.
- **Why:** The fixed basis must be applied to its matching frequency grid.

### ShearletConvolutionTests.test_rejects_wrong_input_channels

This test aims to verify that ShearletConv2d rejects an input with the wrong channels.

- **Test ID:** SC16
- **Given:** A two-channel layer and a three-channel input.
- **When:** Apply the layer to the input.
- **Expect:** ValueError describes the required shape.
- **Why:** Each spectral weight mixes a fixed number of channels.

### ShearletConvolutionTests.test_rejects_wrong_input_rank

This test aims to verify that ShearletConv2d rejects an input missing the batch dimension.

- **Test ID:** SC17
- **Given:** A two-channel layer and an input shaped (2, 8, 8).
- **When:** Apply the layer to the input.
- **Expect:** ValueError describes the required shape.
- **Why:** A model must supply an explicit batch dimension.

### ShearletConvolutionTests.test_rejects_empty_batch

This test aims to verify that ShearletConv2d rejects an empty batch.

- **Test ID:** SC18
- **Given:** A two-channel layer and an input shaped (0, 2, 8, 8).
- **When:** Apply the layer to the input.
- **Expect:** ValueError reports that the batch must be nonempty.
- **Why:** The Fourier operation requires actual input examples.

### ShearletConvolutionTests.test_rejects_wrong_input_dtype

This test aims to verify that ShearletConv2d rejects unsupported input precision.

- **Test ID:** SC11
- **Given:** A float64 input to a float32 shearlet layer.
- **When:** Apply the layer.
- **Expect:** TypeError requests float32.
- **Why:** The fixed float32 basis and weights require an explicit precision contract.

### ShearletConvolutionTests.test_rejects_nontensor_input

This test aims to verify that ShearletConv2d rejects non-tensor inputs.

- **Test ID:** SC12
- **Given:** A nested Python list instead of a tensor.
- **When:** Apply the layer.
- **Expect:** TypeError requests a torch.Tensor.
- **Why:** The layer must not silently convert an input or choose its device.

### ShearletConvolutionTests.test_weights_use_float32_when_default_dtype_changes

This test aims to verify that ShearletConv2d initializes float32 weights.

- **Test ID:** SC14
- **Given:** PyTorch's default floating dtype is float64.
- **When:** Construct a shearlet convolution.
- **Expect:** Its weights still use float32.
- **Why:** A global default must not conflict with the layer's float32 basis and inputs.

### ShearletConvolutionTests.test_lightning_distributed_training_synchronizes_weights

This test aims to verify that Lightning synchronizes shearlet weights across workers.

- **Test ID:** SC13
- **Given:** Two CPU workers and different examples assigned to each worker.
- **When:** Lightning runs one distributed training step.
- **Expect:** Both workers have the same updated weights at the end.
- **Why:** Distributed training must synchronize learned spectral parameters.

## test_shearlet_plots.py

### ScalePlotTests.test_shows_selected_directional_windows

This test aims to verify that plot_shearlet_scale displays the selected directional windows.

- **Test ID:** SV01
- **Given:** A 16x16 grid and shear schedule (1, 2).
- **When:** Plot scale two.
- **Expect:** Eight panels contain bands 5 through 12 in their constructed order.
- **Why:** A scale plot should expose the actual directions without reordering them.

### ScalePlotTests.test_shows_lowpass

This test aims to verify that plot_shearlet_scale displays the lowpass at scale zero.

- **Test ID:** SV02
- **Given:** An 8x8 grid and an empty shear schedule.
- **When:** Plot scale zero.
- **Expect:** One panel contains the full-band window and identifies band zero.
- **Why:** The lowpass must be inspectable even without directional scales.

### ScalePlotTests.test_reference_grid_selects_default_schedule

This test aims to verify that plot_shearlet_scale uses the reference grid's default schedule.

- **Test ID:** SV03
- **Given:** A 130x130 evaluation grid and a 64x64 reference grid.
- **When:** Plot scale six.
- **Expect:** The 16 panels display bands 41 through 56.
- **Why:** A larger evaluation grid must not introduce new training-scale directions.

### ScalePlotTests.test_frequency_axes_match_even_grid

This test aims to verify that plot_shearlet_scale labels the even-grid frequency coordinates.

- **Test ID:** SV04
- **Given:** An 8x8 grid.
- **When:** Inspect a plotted window's image extent.
- **Expect:** Pixel centers cover kx=0..4 and ky=-4..3.
- **Why:** The rFFT stores nonnegative kx and the shifted y-axis includes its Nyquist frequency.

### ScalePlotTests.test_frequency_axes_match_odd_grid

This test aims to verify that plot_shearlet_scale labels the odd-grid frequency coordinates.

- **Test ID:** SV05
- **Given:** A 9x9 grid.
- **When:** Inspect a plotted window's image extent.
- **Expect:** Pixel centers cover kx=0..4 and ky=-4..4.
- **Why:** Odd grids have no unpaired Nyquist frequency.

### ScalePlotTests.test_invalid_scale_is_rejected

This test aims to verify that plot_shearlet_scale rejects an absent scale.

- **Test ID:** SV06
- **Given:** Two directional scales and a request for scale three or minus one.
- **When:** Plot each request.
- **Expect:** ValueError reports the allowed scale range.
- **Why:** A misspelled scale must not display a different part of the bank.

### ScalePlotTests.test_scale_requires_integer

This test aims to verify that plot_shearlet_scale rejects noninteger scale indices.

- **Test ID:** SV07
- **Given:** Scale True, 1.5 or '1'.
- **When:** Plot each request.
- **Expect:** TypeError requires an integer scale.
- **Why:** Scale selection must not rely on implicit conversion.

### ScalePlotTests.test_empty_subplot_slots_are_removed

This test aims to verify that plot_shearlet_scale removes unused plot slots.

- **Test ID:** SV08
- **Given:** The four directional windows of a scale with one shear.
- **When:** Create the figure.
- **Expect:** The figure contains four image axes and one shared colorbar axis.
- **Why:** Empty panels make the number of directions harder to read.

### ScalePlotTests.test_reference_size_is_validated_with_explicit_shears

This test aims to verify that plot_shearlet_scale validates a supplied reference size.

- **Test ID:** SV09
- **Given:** An explicit shear schedule and reference_size=1.
- **When:** Create a scale plot.
- **Expect:** ValueError identifies the invalid reference size.
- **Why:** Explicit shears must not make an invalid training grid appear valid.

### ConstructionPlotTests.test_all_window_coverage_uses_window_values

This test aims to verify that plot_shearlet_construction displays summed squared window coverage.

- **Test ID:** SV10
- **Given:** A 16x16 grid and shear schedule (1, 2).
- **When:** Inspect the first construction panel.
- **Expect:** Its pixels equal the shifted sum of all squared windows.
- **Why:** Coverage must come from the constructed windows rather than an assumed constant.

### ConstructionPlotTests.test_scale_coverage_uses_only_selected_scale

This test aims to verify that plot_shearlet_construction displays coverage for the selected scale.

- **Test ID:** SV11
- **Given:** A 16x16 grid, shear schedule (1, 2) and band six on scale two.
- **When:** Inspect the second construction panel.
- **Expect:** Its pixels equal the shifted sum of squared windows 5 through 12.
- **Why:** Scale coverage should not include the lowpass or other radial levels.

### ConstructionPlotTests.test_selected_window_is_shown

This test aims to verify that plot_shearlet_construction displays the requested window.

- **Test ID:** SV12
- **Given:** A 16x16 grid, shear schedule (1, 2) and band six.
- **When:** Inspect the third construction panel.
- **Expect:** Its pixels equal the shifted sixth window.
- **Why:** Users must see the window that feeds the displayed basis terms.

### ConstructionPlotTests.test_basis_panels_show_actual_terms

This test aims to verify that plot_shearlet_construction displays all four basis terms.

- **Test ID:** SV13
- **Given:** A 16x16 grid, shear schedule (1, 2) and band six.
- **When:** Inspect the four basis panels.
- **Expect:** They equal the shifted real first three terms and imaginary fourth term.
- **Why:** A visualization must display the actual model features and preserve their signs.

### ConstructionPlotTests.test_transfer_panels_use_reference_cutoff

This test aims to verify that plot_shearlet_construction displays the transferred basis.

- **Test ID:** SV14
- **Given:** A 16x16 grid, 8x8 reference, and band zero.
- **When:** Inspect the first basis panel.
- **Expect:** Its pixels equal the transferred basis, including the reference-frequency cutoff.
- **Why:** A resolution-transfer plot must not silently display the untruncated training basis.

### ConstructionPlotTests.test_signed_panels_use_symmetric_limits

This test aims to verify that plot_shearlet_construction uses symmetric signed color limits.

- **Test ID:** SV15
- **Given:** A 64x64 grid and band 18.
- **When:** Inspect the radial, angular and imaginary panels' color limits.
- **Expect:** Each range has equal negative and positive magnitude around zero.
- **Why:** A diverging scale must not visually favor one sign.

### ConstructionPlotTests.test_empty_band_still_plots

This test aims to verify that plot_shearlet_construction can show an empty sampled band.

- **Test ID:** SV16
- **Given:** A default 8x8 bank and a band with no sampled values.
- **When:** Plot that band.
- **Expect:** The requested window and all basis images are finite and zero.
- **Why:** Empty bands should remain inspectable rather than causing invalid color limits.

### ConstructionPlotTests.test_invalid_band_is_rejected

This test aims to verify that plot_shearlet_construction rejects absent band indices.

- **Test ID:** SV17
- **Given:** An 8x8 default bank and band -1 or 57.
- **When:** Plot each request.
- **Expect:** ValueError reports the allowed band range.
- **Why:** An invalid index must not silently select another window.

### ConstructionPlotTests.test_band_requires_integer

This test aims to verify that plot_shearlet_construction rejects noninteger band indices.

- **Test ID:** SV18
- **Given:** Band True, 1.5 or '1'.
- **When:** Plot each request.
- **Expect:** TypeError requires an integer band.
- **Why:** Band identity must not depend on implicit conversion.

### ConstructionPlotTests.test_figures_are_not_shown_implicitly

This test aims to verify that plot_shearlet_construction does not show the figure itself.

- **Test ID:** SV19
- **Given:** A plotting environment where pyplot.show is observed.
- **When:** Construct a shearlet figure.
- **Expect:** pyplot.show is not called.
- **Why:** Notebook and script callers should control when figures are displayed.

### ConstructionPlotTests.test_figure_can_be_saved

This test aims to verify that the construction figure can be saved as PNG.

- **Test ID:** SV20
- **Given:** A shearlet construction figure and an in-memory output stream.
- **When:** Save the figure as PNG.
- **Expect:** The stream begins with the PNG signature.
- **Why:** Notebook users need an exportable figure without implicit filesystem writes.

### ConstructionPlotTests.test_plot_does_not_consume_torch_rng

This test aims to verify that plot_shearlet_construction preserves the PyTorch random state.

- **Test ID:** SV21
- **Given:** A saved random state before plotting a fixed basis.
- **When:** Construct the figure.
- **Expect:** The PyTorch random state is unchanged.
- **Why:** Inspecting the construction must not alter later model initialization.

### TilingPlotTests.test_highlight_uses_actual_full_plane_band

This test aims to verify that the highlighted pixels belong to the selected dominant band.

- **Test ID:** SV22
- **Given:** An even or odd grid and band three of a two-scale shearlet bank.
- **When:** Plot the full-plane tiling with that band highlighted.
- **Expect:** Blue pixels match the band with the largest actual basis power, including reflected frequencies.
- **Why:** The full-plane image should show the constructed band rather than an imagined wedge.

### TilingPlotTests.test_cones_classify_frequency_directions

This test aims to verify that the cone panel classifies dominant lowpass and directional frequencies.

- **Test ID:** SV23
- **Given:** A 16x16 grid with two directional scales.
- **When:** Inspect the lowpass and cone panel.
- **Expect:** The origin is lowpass, horizontal frequencies are in the horizontal cone, and vertical frequencies are in the vertical cone.
- **Why:** The cone diagram must identify the frequency directions used by the window construction.

### TilingPlotTests.test_transfer_cutoff_is_visible

This test aims to verify that the tiling excludes frequencies outside the transferred basis.

- **Test ID:** SV24
- **Given:** A 16x16 grid and an 8x8 reference grid.
- **When:** Plot the transferred tiling.
- **Expect:** Pixels without any retained basis power are marked as uncovered.
- **Why:** A higher-resolution plot must not imply that discarded frequencies are used by the model.

### TilingPlotTests.test_frequency_axes_cover_full_even_and_odd_grids

This test aims to verify that the diagram labels the full frequency grid.

- **Test ID:** SV25
- **Given:** An even grid and an odd grid.
- **When:** Inspect the image extents.
- **Expect:** Pixel centers run from negative to positive FFT frequencies on both axes.
- **Why:** Full-plane geometry must place each frequency at its correct coordinate.

### TilingPlotTests.test_invalid_band_is_rejected

This test aims to verify that the diagram rejects band indices outside the bank.

- **Test ID:** SV26
- **Given:** A four-band directional scale and a band index beyond its range.
- **When:** Request a tiling with that band highlighted.
- **Expect:** ValueError identifies the valid range.
- **Why:** An invalid band must not produce a misleading highlight.

### TilingPlotTests.test_noninteger_band_is_rejected

This test aims to verify that the diagram rejects a noninteger band.

- **Test ID:** SV27
- **Given:** A band index specified as True or 1.5.
- **When:** Request a tiling with that band highlighted.
- **Expect:** TypeError requires an integer or None.
- **Why:** A band must be selected explicitly without implicit conversions.

### TilingPlotTests.test_figure_can_be_saved

This test aims to verify that the full-plane diagram can be saved as PNG.

- **Test ID:** SV28
- **Given:** A shearlet tiling figure and an in-memory output stream.
- **When:** Save the figure as PNG.
- **Expect:** The output starts with the PNG signature.
- **Why:** Users need to export the diagram from a notebook or script.

### TilingPlotTests.test_boundaries_follow_changes_in_dominant_band

This test aims to verify that the tiling draws a boundary between different dominant bands.

- **Test ID:** SV29
- **Given:** A 16x16 grid with two directional scales.
- **When:** Compare the drawn boundary segments with neighboring dominant bands.
- **Expect:** The number of segments equals the number of horizontal and vertical changes in band.
- **Why:** The figure must draw a boundary for each change in the computed tiling.

### TilingPlotTests.test_empty_band_is_identified

This test aims to verify that the tiling identifies a band without dominant frequencies.

- **Test ID:** SV30
- **Given:** A default 8x8 bank with an empty sampled band.
- **When:** Request that band in the tiling.
- **Expect:** The plot title reports that it has no dominant pixels.
- **Why:** An absent highlight must not look like a plotting error.

## test_shearlets.py

### ShearletWindowsTests.test_default_schedule_on_small_grid

This test aims to verify that default_shears selects the six-scale schedule at size 128.

- **Test ID:** SH01
- **Given:** A reference size of 128.
- **When:** Request its default shear schedule.
- **Expect:** The schedule is (1, 1, 2, 2, 4, 4).
- **Why:** The training grid must choose the intended directional bands.

### ShearletWindowsTests.test_default_schedule_on_large_grid

This test aims to verify that default_shears adds a scale above size 128.

- **Test ID:** SH02
- **Given:** A reference size of 129.
- **When:** Request its default shear schedule.
- **Expect:** The schedule is (1, 1, 2, 2, 4, 4, 8).
- **Why:** Larger training grids use the additional high-frequency directions.

### ShearletWindowsTests.test_default_shape_keeps_every_candidate_band

This test aims to verify that shearlet_windows retains all candidate bands.

- **Test ID:** SH03
- **Given:** An 8x8 grid with the default six-scale schedule.
- **When:** Construct its windows.
- **Expect:** The shape is (57, 8, 5), including bands with no sampled power.
- **Why:** Band positions must remain stable across resolutions and model weights.

### ShearletWindowsTests.test_custom_schedule_controls_band_count

This test aims to verify that shearlet_windows uses the supplied shear schedule.

- **Test ID:** SH04
- **Given:** A 16x16 grid with shear counts [1, 2].
- **When:** Construct the windows.
- **Expect:** There are 1 + 4*(1 + 2) = 13 bands.
- **Why:** Each scale must contribute the requested directions in a predictable order.

### ShearletWindowsTests.test_windows_match_reference_values

This test aims to verify that shearlet_windows matches the reference windows.

- **Test ID:** SH05
- **Given:** Size 8 with the default schedule and size 16 with shears (1, 2).
- **When:** Construct each bank in both implementations.
- **Expect:** The ordered window tensors are exactly equal in CPU float32.
- **Why:** The same frequency windows are required for reference model comparisons.

### ShearletWindowsTests.test_windows_cover_frequency_grid

This test aims to verify that shearlet_windows has unit squared coverage.

- **Test ID:** SH06
- **Given:** The default 64x64 shearlet bank.
- **When:** Sum the squared windows at each Fourier frequency.
- **Expect:** Each sum is one within float32 roundoff.
- **Why:** Frequencies should not be lost or amplified by the window normalization.

### ShearletWindowsTests.test_zero_frequency_belongs_to_lowpass

This test aims to verify that shearlet_windows assigns zero frequency to the lowpass.

- **Test ID:** SH07
- **Given:** The default 16x16 shearlet bank.
- **When:** Inspect the zero-frequency entries.
- **Expect:** The lowpass equals one and every directional band equals zero.
- **Why:** Constant fields should have an explicit low-frequency representation.

### ShearletWindowsTests.test_empty_schedule_is_full_band

This test aims to verify that shearlet_windows supports an empty shear schedule.

- **Test ID:** SH08
- **Given:** An 8x8 grid and no directional scales.
- **When:** Construct the windows.
- **Expect:** One window equals one at every Fourier frequency.
- **Why:** An explicit zero-scale schedule must remain well defined.

### ShearletWindowsTests.test_windows_do_not_consume_random_numbers

This test aims to verify that shearlet_windows leaves the PyTorch RNG unchanged.

- **Test ID:** SH09
- **Given:** A saved CPU random state before constructing a 16x16 bank.
- **When:** Construct the windows.
- **Expect:** The random state is unchanged.
- **Why:** Fixed basis construction must not alter later model initialization.

### ShearletWindowsTests.test_size_requires_python_integer

This test aims to verify that shearlet_windows rejects noninteger sizes.

- **Test ID:** SH10
- **Given:** Size True, 8.0, '8' or None.
- **When:** Construct the windows.
- **Expect:** TypeError identifies size.
- **Why:** A grid size must not rely on implicit conversion.

### ShearletWindowsTests.test_size_requires_at_least_two_points

This test aims to verify that shearlet_windows rejects grids smaller than two.

- **Test ID:** SH11
- **Given:** Size minus one, zero or one.
- **When:** Construct the windows.
- **Expect:** ValueError identifies the minimum size.
- **Why:** The supported construction needs a nontrivial square frequency grid.

### ShearletWindowsTests.test_shears_require_ordered_sequence

This test aims to verify that shearlet_windows rejects unordered or scalar shear schedules.

- **Test ID:** SH12
- **Given:** A scalar, string or set as shears.
- **When:** Construct the windows.
- **Expect:** TypeError requires a tuple or list.
- **Why:** Scale order is part of the basis and weight layout.

### ShearletWindowsTests.test_each_shear_count_is_positive_integer

This test aims to verify that shearlet_windows rejects invalid directional counts.

- **Test ID:** SH13
- **Given:** A schedule containing True, 1.5, zero or minus one.
- **When:** Construct the windows.
- **Expect:** TypeError or ValueError identifies shears.
- **Why:** Each scale needs an explicit positive number of directions.

### ShearletWindowsTests.test_shear_schedule_is_not_mutated

This test aims to verify that shearlet_windows does not modify the supplied schedule.

- **Test ID:** SH14
- **Given:** A caller-owned list [1, 2].
- **When:** Construct its 16x16 windows.
- **Expect:** The original list remains [1, 2].
- **Why:** Reusing a configuration should not depend on earlier construction calls.

### ShearletBasisTests.test_reference_grid_matches_reference_basis

This test aims to verify that shearlet_basis matches the reference on the training grid.

- **Test ID:** SH15
- **Given:** The default 64x64 training grid and its reference shearlet basis.
- **When:** Construct both bases.
- **Expect:** Every complex term matches exactly in CPU float32.
- **Why:** Learned SNO weights must act on the same reference frequency features.

### ShearletBasisTests.test_finer_grid_matches_reference_basis

This test aims to verify that shearlet_basis matches the reference when transferring to a finer grid.

- **Test ID:** SH16
- **Given:** A 64x64 reference grid and a 128x128 evaluation grid.
- **When:** Construct both transferred bases.
- **Expect:** Every complex term matches exactly in CPU float32.
- **Why:** Resolution transfer must use the training-grid statistics and frequency cutoff.

### ShearletBasisTests.test_odd_grid_matches_reference_basis

This test aims to verify that shearlet_basis matches the reference on an odd training grid.

- **Test ID:** SH17
- **Given:** A 15x15 reference grid and the default shear schedule.
- **When:** Compare bases after applying the reference model's nonfinite cleanup.
- **Expect:** Every complex term matches exactly in CPU float32.
- **Why:** The rFFT's final dimension must be interpreted correctly for odd grids.

### ShearletBasisTests.test_empty_reference_bands_are_finite_and_keep_positions

This test aims to verify that shearlet_basis handles empty sampled reference bands.

- **Test ID:** SH18
- **Given:** An 8x8 grid where the default schedule contains empty windows.
- **When:** Build the basis and inspect those windows' corresponding terms.
- **Expect:** All terms are finite, the 57 band positions remain, and empty bands have zero terms.
- **Why:** Undefined band statistics must not introduce NaNs or change weight indexing.

### ShearletBasisTests.test_first_basis_term_is_squared_window

This test aims to verify that shearlet_basis uses squared windows as its first term.

- **Test ID:** SH19
- **Given:** A 16x16 grid with shear schedule (1, 2).
- **When:** Compare each band's first term to the corresponding squared window.
- **Expect:** They are equal at every frequency.
- **Why:** The main channel mixer is weighted by the power of each shearlet window.

### ShearletBasisTests.test_first_three_terms_are_real

This test aims to verify that shearlet_basis constructs real first three terms.

- **Test ID:** SH20
- **Given:** A 16x16 default basis.
- **When:** Inspect the imaginary components of its first three terms.
- **Expect:** Every component is zero.
- **Why:** Window, radial and angular features are real spectral multipliers.

### ShearletBasisTests.test_fourth_term_is_imaginary

This test aims to verify that shearlet_basis constructs a purely imaginary fourth term.

- **Test ID:** SH21
- **Given:** A 16x16 default basis.
- **When:** Inspect the real component of its fourth term.
- **Expect:** Every component is zero.
- **Why:** The direction-sensitive term is multiplied by the imaginary unit.

### ShearletBasisTests.test_finer_grid_drops_reference_nyquist_and_above

This test aims to verify that shearlet_basis applies the strict reference-grid cutoff.

- **Test ID:** SH22
- **Given:** An 8x8 reference grid and a 16x16 evaluation grid.
- **When:** Inspect frequencies with |ky| >= 4 or kx >= 4.
- **Expect:** All basis terms at those frequencies are zero.
- **Why:** Untrained fine-grid modes and reference Nyquist lines must not enter the transferred layer.

### ShearletBasisTests.test_finer_grid_keeps_reference_schedule

This test aims to verify that shearlet_basis selects default shears from the reference grid.

- **Test ID:** SH23
- **Given:** A 64x64 reference grid and a 130x130 evaluation grid.
- **When:** Build the basis without specifying shears.
- **Expect:** It has 57 bands from the six-scale reference schedule.
- **Why:** Evaluation resolution must not change the model's band count.

### ShearletBasisTests.test_basis_does_not_consume_random_numbers

This test aims to verify that shearlet_basis leaves the PyTorch RNG unchanged.

- **Test ID:** SH24
- **Given:** A saved CPU random state before constructing a 16x16 basis.
- **When:** Construct the basis.
- **Expect:** The random state is unchanged.
- **Why:** Model initialization must not depend on fixed basis construction.

### ShearletBasisTests.test_basis_has_fixed_cpu_precision

This test aims to verify that shearlet_basis returns complex64 CPU tensors.

- **Test ID:** SH25
- **Given:** An 8x8 reference grid.
- **When:** Construct its basis.
- **Expect:** The result is a CPU complex64 tensor.
- **Why:** The supported float32 model needs a consistent fixed spectral basis.

### ShearletBasisTests.test_invalid_reference_size_is_rejected

This test aims to verify that shearlet_basis validates the reference size.

- **Test ID:** SH26
- **Given:** A reference size of True, 8.0, zero or one.
- **When:** Construct a basis on an 8x8 grid.
- **Expect:** TypeError or ValueError identifies reference_size.
- **Why:** Training-grid statistics require an explicit supported grid size.

### ShearletBasisTests.test_custom_schedule_matches_reference

This test aims to verify that shearlet_basis uses the supplied directional schedule.

- **Test ID:** SH27
- **Given:** A 16x16 training grid and the custom schedule (1, 2).
- **When:** Compare bases after the reference model's nonfinite cleanup.
- **Expect:** Every complex term matches exactly in CPU float32.
- **Why:** Explicit shear settings must produce the intended reference basis.

### ShearletBasisTests.test_coarser_grid_matches_reference

This test aims to verify that shearlet_basis matches the reference on a coarser grid.

- **Test ID:** SH28
- **Given:** A 32x32 training grid and a 16x16 evaluation grid.
- **When:** Compare the transferred bases after reference nonfinite cleanup.
- **Expect:** Every complex term matches exactly in CPU float32.
- **Why:** A different grid must use the reference cutoff and training-grid statistics.

### ShearletBasisTests.test_global_default_dtype_does_not_change_basis

This test aims to verify that shearlet_basis is independent of the default float dtype.

- **Test ID:** SH29
- **Given:** A basis constructed with the float32 default and then with the float64 default.
- **When:** Compare the two bases.
- **Expect:** The complex64 tensors are exactly equal.
- **Why:** An unrelated global default must not change the model's fixed spectral features.

### ShearletBasisTests.test_each_basis_owns_its_storage

This test aims to verify that shearlet_basis returns independent storage.

- **Test ID:** SH30
- **Given:** Two bases constructed from the same 8x8 grid.
- **When:** Change the zero-frequency value in the first basis.
- **Expect:** The corresponding value in the second basis remains one.
- **Why:** One caller must not change another model's frequency features.

## test_normalization.py

### NormalizationTests.test_fit_max_abs_uses_each_training_channel

This test aims to verify that fit_max_abs finds a maximum per channel.

- **Test ID:** N01

- **Given:** Training trajectories whose two channels reach absolute values three and eight.

- **When:** Fit the scale.

- **Expect:** The scales are three and eight in channel order.

- **Why:** Distinct physical channels can have different units and magnitudes.

### NormalizationTests.test_normalize_uses_the_supplied_training_scale

This test aims to verify that normalize divides by the supplied scales.

- **Test ID:** N02

- **Given:** Two channels with values six and minus four and scales three and eight.

- **When:** Normalize the fields.

- **Expect:** The normalized values are two and minus one half.

- **Why:** Validation data must use the training scale rather than refitting.

### NormalizationTests.test_denormalize_restores_original_values

This test aims to verify that denormalize restores the original units.

- **Test ID:** N03

- **Given:** Training fields normalized using their fitted scales.

- **When:** Multiply them by the same scales.

- **Expect:** The recovered tensor equals the original fields.

- **Why:** Evaluation and plots must be expressible in physical units.

### NormalizationTests.test_fit_rejects_zero_training_channel

This test aims to verify that fit_max_abs rejects an all-zero training channel.

- **Test ID:** N04

- **Given:** A training trajectory containing only zero in its single channel.

- **When:** Fit the channel scale.

- **Expect:** A ValueError reports that the maximum absolute value must be nonzero.

- **Why:** A zero divisor cannot define a reversible scaling.

### NormalizationTests.test_fit_rejects_nonfinite_training_values

This test aims to verify that fit_max_abs rejects nonfinite training values.

- **Test ID:** N05

- **Given:** A training trajectory containing a NaN.

- **When:** Fit the scale.

- **Expect:** A ValueError reports the nonfinite trajectories.

- **Why:** Invalid data must not produce an invalid normalization scale.

### NormalizationTests.test_normalize_rejects_wrong_channel_count

This test aims to verify that normalize requires one scale per channel.

- **Test ID:** N06

- **Given:** Two-channel fields and a scale containing one value.

- **When:** Normalize the fields.

- **Expect:** A ValueError identifies the channel count mismatch.

- **Why:** Broadcasting one channel's scale to another would change its meaning.

### NormalizationTests.test_normalize_rejects_nonpositive_scale

This test aims to verify that normalize rejects nonpositive scales.

- **Test ID:** N07

- **Given:** Scales zero or minus one for a channel.

- **When:** Normalize the fields.

- **Expect:** A ValueError reports that scales must be positive.

- **Why:** A fitted maximum absolute value must be a positive divisor.

### NormalizationTests.test_normalization_does_not_change_input

This test aims to verify that normalize does not modify its input.

- **Test ID:** N08

- **Given:** Saved training fields and their fitted scales.

- **When:** Normalize the fields.

- **Expect:** The original tensor is unchanged.

- **Why:** Shared physical data must remain available for other uses.

### NormalizationTests.test_fit_requires_trajectory_layout

This test aims to verify that fit_max_abs requires five trajectory axes.

- **Test ID:** N09

- **Given:** A tensor with four axes.

- **When:** Fit a scale.

- **Expect:** A ValueError reports the required five axes.

- **Why:** Channel-wise scales require an unambiguous layout.

### NormalizationTests.test_normalize_rejects_float_overflow

This test aims to verify that normalize reports an overflowing result.

- **Test ID:** N10

- **Given:** A finite float32 value and a very small positive float32 scale.

- **When:** Normalize the value.

- **Expect:** A ValueError reports a nonfinite normalized trajectory.

- **Why:** A valid input and scale can still produce an invalid division result.

### NormalizationTests.test_denormalize_rejects_float_overflow

This test aims to verify that denormalize reports an overflowing result.

- **Test ID:** N11

- **Given:** A finite float32 prediction and a large positive float32 scale.

- **When:** Restore physical units.

- **Expect:** A ValueError reports a nonfinite denormalized trajectory.

- **Why:** A prediction must not silently become infinite in physical units.

### NormalizationTests.test_normalize_rejects_nonfinite_scale

This test aims to verify that normalize rejects a nonfinite scale.

- **Test ID:** N12

- **Given:** Two-channel trajectories and an infinite scale for one channel.

- **When:** Normalize the fields.

- **Expect:** A ValueError reports the invalid scale.

- **Why:** An invalid fitted statistic must not silently turn data into zeros.

### NormalizationTests.test_normalize_requires_matching_dtype

This test aims to verify that normalize requires scales with the data dtype.

- **Test ID:** N13

- **Given:** Float32 trajectories and float64 scales.

- **When:** Normalize the trajectories.

- **Expect:** A ValueError reports the dtype mismatch.

- **Why:** Unexpected dtype promotion can alter model inputs and memory use.

### NormalizationTests.test_training_values_are_within_minus_one_and_one

This test aims to verify that fitted scales bound the training fields.

- **Test ID:** N14

- **Given:** Finite training trajectories with nonzero channels.

- **When:** Normalize them with scales fitted from those trajectories.

- **Expect:** The absolute value of every normalized training entry is at most one.

- **Why:** The training inputs should have the intended maximum magnitude.

## test_training_normalization.py

### TrainingNormalizationTests.test_training_uses_normalized_history

This test aims to verify that training sends normalized histories to the model.

- **Test ID:** TN01
- **Given:** A physical history with channel values two and four and scales two and four.
- **When:** Run one training step.
- **Expect:** The model receives the values one and one.
- **Why:** Field magnitude must be reduced before it reaches the model.

### TrainingNormalizationTests.test_training_loss_uses_normalized_targets

This test aims to verify that the training loss uses normalized targets.

- **Test ID:** TN02
- **Given:** A two-channel physical history of two and four and target of four and eight.
- **When:** Compute MSE with channel scales two and four.
- **Expect:** The loss is one, from a normalized prediction of one and target of two.
- **Why:** Inputs and targets must use the same units throughout the rollout.

### TrainingNormalizationTests.test_normalized_training_keeps_gradients

This test aims to verify that normalized training propagates gradients.

- **Test ID:** TN09
- **Given:** A model predicting the normalized latest frame with a learnable multiplier.
- **When:** Differentiate the normalized training MSE.
- **Expect:** The model multiplier's gradient is minus two.
- **Why:** Scaling the data must not detach the model from its training objective.

### TrainingNormalizationTests.test_lightning_updates_model_with_normalized_data

This test aims to verify that Lightning trains with normalized trajectories.

- **Test ID:** TN10
- **Given:** A model, physical training batch and two training-fitted channel scales.
- **When:** Run one Lightning training epoch.
- **Expect:** The model weight increases toward the larger normalized target.
- **Why:** Normalization must work through a real optimizer step, not only a direct call.

### TrainingNormalizationTests.test_validation_relative_error_uses_physical_units

This test aims to verify that validation relative L2 uses physical fields.

- **Test ID:** TN03
- **Given:** Physical prediction (two, zero), target (zero, eight) and scales two and four.
- **When:** Evaluate the validation batch and finish its epoch reduction.
- **Expect:** The reported relative L2 is sqrt(68)/8.
- **Why:** Separate channel scales otherwise change the combined relative error.

### TrainingNormalizationTests.test_test_relative_error_uses_physical_units

This test aims to verify that test relative L2 uses physical fields.

- **Test ID:** TN04
- **Given:** Physical prediction (two, zero), target (zero, eight) and scales two and four.
- **When:** Evaluate the test batch and finish its epoch reduction.
- **Expect:** The reported relative L2 is sqrt(68)/8.
- **Why:** Test metrics must remain comparable to the physical numerical solution.

### TrainingNormalizationTests.test_scale_is_saved_in_checkpoint_state

This test aims to verify that the scale is saved in Lightning module state.

- **Test ID:** TN05
- **Given:** A training module with scales two and four.
- **When:** Save and restore its state into a module with the same channel count.
- **Expect:** The restored scale is two and four.
- **Why:** Later model evaluation needs the scale used during training.

### TrainingNormalizationTests.test_constructor_owns_scale

This test aims to verify that the training module owns its supplied scale.

- **Test ID:** TN06
- **Given:** A scale tensor supplied to a training module.
- **When:** Change the caller's scale tensor afterwards.
- **Expect:** The module retains its original values.
- **Why:** External mutation must not silently change a run's normalization.

### TrainingNormalizationTests.test_rejects_nonpositive_scale

This test aims to verify that training rejects a nonpositive normalization scale.

- **Test ID:** TN07
- **Given:** One positive channel scale and one zero channel scale.
- **When:** Construct the training module.
- **Expect:** A ValueError identifies the invalid scale.
- **Why:** Normalization requires a positive divisor for every channel.

### TrainingNormalizationTests.test_validation_does_not_refit_scale

This test aims to verify that validation never changes the training scale.

- **Test ID:** TN08
- **Given:** Training scales two and four and a validation target with magnitude one hundred.
- **When:** Evaluate that validation target.
- **Expect:** The saved scale remains two and four.
- **Why:** Validation values must not influence training-fitted statistics.

## test_normalization_workflow.py: normalization workflow

### NormalizationWorkflowTests.test_test_values_do_not_change_fitted_scale

- **Test ID:** NW12
- **Given:** Identical training fields and changed test fields.
- **When:** Fit each training scale.
- **Expect:** The scales are equal.
- **Why:** Test data must not influence preprocessing statistics.

### NormalizationWorkflowTests.test_saved_scale_is_fitted_on_training_trajectories

This test aims to verify that the saved scale uses the training fold.

- **Test ID:** NW01

- **Given:** A completed normalized experiment and its saved training trajectories.

- **When:** Read its normalization statistics.

- **Expect:** Each saved scale is the maximum absolute training value for its channel.

- **Why:** Normalization must use the actual training data without refitting held-out roles.

### NormalizationWorkflowTests.test_saved_statistics_identify_training_records

This test aims to verify that normalization records its training membership.

- **Test ID:** NW02

- **Given:** A completed normalized experiment.

- **When:** Read normalization.json.

- **Expect:** The recorded fold and record IDs match its saved training role.

- **Why:** The source of the fitted statistics must be auditable.

### NormalizationWorkflowTests.test_held_out_values_do_not_change_fitted_scale

This test aims to verify that held-out values cannot affect the fitted scale.

- **Test ID:** NW03

- **Given:** The same training role and validation fields increased by one thousand.

- **When:** Fit statistics for both cases.

- **Expect:** The fitted scales are equal.

- **Why:** Validation must not influence preprocessing statistics.

### NormalizationWorkflowTests.test_pretraining_checkpoint_contains_saved_scale

This test aims to verify that transport pretraining saves its input scale.

- **Test ID:** NW04

- **Given:** A completed transport pretraining stage with normalized inputs.

- **When:** Read its last checkpoint.

- **Expect:** Its scale matches normalization.json.

- **Why:** Joint training must restore transport weights fitted in the same units.

### NormalizationWorkflowTests.test_joint_checkpoint_contains_saved_scale

This test aims to verify that joint training saves its input scale.

- **Test ID:** NW05

- **Given:** A completed normalized joint-training stage.

- **When:** Read the validation-selected checkpoint.

- **Expect:** Its scale matches normalization.json.

- **Why:** Resume and later evaluation must recover the training units.

### NormalizationWorkflowTests.test_changed_statistics_are_rejected

This test aims to verify that a run rejects modified normalization statistics.

- **Test ID:** NW06

- **Given:** A copy of a completed run whose saved scale has been changed.

- **When:** Verify the run.

- **Expect:** A ValueError reports the changed normalization file.

- **Why:** Resume and plotting must not silently use different units.

### NormalizationWorkflowTests.test_checkpoint_with_different_scale_is_rejected

This test aims to verify that checkpoints cannot use another normalization scale.

- **Test ID:** NW07

- **Given:** A checkpoint with scale two and a run with scale four.

- **When:** Verify the checkpoint against the run's scale.

- **Expect:** A ValueError reports the mismatch.

- **Why:** Model weights and their input units must stay together.

### NormalizationWorkflowTests.test_scale_for_different_training_membership_is_rejected

This test aims to verify that saved scales belong to the selected training records.

- **Test ID:** NW10

- **Given:** A saved scale and a case whose first training record ID differs.

- **When:** Load the saved normalization for that case.

- **Expect:** A ValueError reports that the training fold does not match.

- **Why:** Statistics must not be reused for a different training population.

### NormalizationWorkflowTests.test_unknown_normalization_method_is_rejected

This test aims to verify that the experiment rejects unknown normalization methods.

- **Test ID:** NW11

- **Given:** An experiment configured with a normalization method named mystery.

- **When:** Read the experiment settings.

- **Expect:** A ValueError names the allowed normalization methods.

- **Why:** An unrecognized setting must never silently disable normalization.

### NormalizationWorkflowTests.test_forecast_is_returned_in_physical_units

This test aims to verify that saved-run forecasts are restored to physical units.

- **Test ID:** NW08

- **Given:** A model adding one normalized unit to each channel, scales two and four,
  and a physical initial frame (two, four).

- **When:** Predict one frame using the saved scales.

- **Expect:** The physical prediction is (four, eight).

- **Why:** Inspection and comparison figures must use the original field units.

### NormalizationWorkflowTests.test_pretraining_loss_uses_normalized_fields

This test aims to verify that transport pretraining uses normalized inputs and targets.

- **Test ID:** NW09

- **Given:** An identity-initialized LSNO, history two, target four and scale two.

- **When:** Compute one pretraining MSE.

- **Expect:** The loss is one in normalized units.

- **Why:** Transport pretraining and joint training must use the same field scale.

## test_normalization.py: normalization workflow

### NormalizationTests.test_fit_max_abs_checks_every_training_trajectory

This test aims to verify that fit_max_abs uses all training trajectories.

- **Test ID:** N15

- **Given:** Two training trajectories whose largest channel values are in different records.

- **When:** Fit the scales.

- **Expect:** Each channel scale is the largest value across both records.

- **Why:** Fitting one trajectory at a time must not omit later training samples.

## test_runner.py: normalization workflow

### RunnerTests.test_normalized_resume_reuses_saved_statistics

This test aims to verify that normalized resume reuses its saved statistics.

- **Test ID:** RU53

- **Given:** A normalized run interrupted after its training checkpoint was saved.

- **When:** Resume the run with fitting replaced by an error if called.

- **Expect:** The run completes and normalization.json is unchanged.

- **Why:** Resuming must use the original training units instead of refitting them.

### RunnerTests.test_two_cpu_workers_use_saved_normalization_in_both_stages

This test aims to verify that distributed stages use the saved training scale.

- **Test ID:** RU52

- **Given:** LSNO with max-absolute scaling and two CPU workers.

- **When:** Run transport pretraining, joint training and test evaluation.

- **Expect:** Both checkpoints contain the scale saved in normalization.json.

- **Why:** All distributed workers and stages must use the same fitted units.

## test_comparison_runner.py: normalization workflow

### ComparisonRunnerTests.test_comparison_records_each_models_normalization

This test aims to verify that a model comparison records each model's scales.

- **Test ID:** CR35

- **Given:** Three normalized models trained on the same fold.

- **When:** Read the saved multi-model comparison provenance.

- **Expect:** Each model points to its own saved normalization statistics.

- **Why:** The physical-unit predictions must be traceable to each checkpoint's scale.

### ComparisonRunnerTests.test_saved_inspection_reports_scaling

- **Test ID:** CR36
- **Given:** A saved normalized LSNO run.
- **When:** Regenerate its training and validation inspection plots.
- **Expect:** The saved scales appear in the input and prediction messages.
- **Why:** Users can see how predictions are restored to physical units.

### ComparisonRunnerTests.test_saved_comparison_reports_each_models_scaling

- **Test ID:** CR37
- **Given:** Three saved normalized model runs.
- **When:** Regenerate the multi-model comparison.
- **Expect:** Input and prediction messages identify each model and its saved scales.
- **Why:** Each model's predictions must use its own recorded scale.

## test_case_data.py

### CaseDataTests.test_generated_prepares_and_preserves_saved_membership

This test aims to verify that load_source_case preserves generated saved roles.

- **Test ID:** SCD01
- **Given:** Six diffusion records and three requested generated folds.
- **When:** Load the missing preparation's second fold.
- **Expect:** Role references exactly equal Datum's saved fold and tensors stay eager.
- **Why:** Existing generated experiments need reproducible complete trajectories.

### CaseDataTests.test_generated_replay_never_regenerates

This test aims to verify that load_source_case reuses generated preparation on replay.

- **Test ID:** SCD02
- **Given:** A complete generated case and its JSON-round-tripped snapshot.
- **When:** Replay with generation replaced by a deliberately failing dependency.
- **Expect:** The same snapshot and tensors return without generation.
- **Why:** Resuming must reuse authoritative saved data and membership.

### CaseDataTests.test_missing_preparation_is_not_recreated_on_resume

This test aims to verify that load_source_case refuses missing resumed preparations.

- **Test ID:** SCD03
- **Given:** A generated snapshot and a different empty output directory.
- **When:** Replay using that snapshot while generation would fail if called.
- **Expect:** FileNotFoundError occurs and the new output directory remains absent.
- **Why:** Missing saved numerical data must not be silently regenerated.

### CaseDataTests.test_require_prepared_prevents_fresh_generation

This test aims to verify that require_prepared prevents initial generation.

- **Test ID:** SCD04
- **Given:** A missing generated preparation with no expected snapshot.
- **When:** Load with require_prepared=True.
- **Expect:** FileNotFoundError occurs without creating its output directory.
- **Why:** Worker stages must only consume coordinator-prepared data.

### CaseDataTests.test_existing_generated_source_mismatch_precedes_array_loading

This test aims to verify that source mismatch fails before generated array loading.

- **Test ID:** SCD05
- **Given:** A saved diffusion preparation and a changed generation seed.
- **When:** Load while numerical loading is deliberately forbidden.
- **Expect:** A source mismatch is reported without calling load_prepared.
- **Why:** Contradictory scientific declarations must fail before costly array I/O.

### CaseDataTests.test_existing_generated_split_mismatch_precedes_array_loading

This test aims to verify that split mismatch fails before generated array loading.

- **Test ID:** SCD06
- **Given:** A saved generated preparation and a different requested split seed.
- **When:** Load while numerical loading is deliberately forbidden.
- **Expect:** A split mismatch is reported before load_prepared.
- **Why:** Loading must not silently change fold construction settings.

### CaseDataTests.test_generated_membership_mismatch_precedes_array_loading

This test aims to verify that saved role changes fail before generated array loading.

- **Test ID:** SCD07
- **Given:** A valid generated snapshot whose training order was reversed.
- **When:** Replay while numerical loading is deliberately forbidden.
- **Expect:** An exact membership mismatch is reported.
- **Why:** Ordered saved identities are authoritative, even with unchanged sets.

### CaseDataTests.test_generated_repeated_holdout_remains_supported

This test aims to verify that generated repeated holdout remains loadable.

- **Test ID:** SCD08
- **Given:** Six generated records with two fixed-test holdout repeats.
- **When:** Load both repeats through the source-neutral loader.
- **Expect:** Four training records and the same single test identity in each.
- **Why:** New external data support must preserve existing experimental policies.

### CaseDataTests.test_well_probes_only_one_training_trajectory

This test aims to verify that a fresh Well case probes one training record.

- **Test ID:** SCD09
- **Given:** Native train/valid/test HDF5 files with two trajectories per role.
- **When:** Assemble the case while observing actual collection reads.
- **Expect:** Exactly the first training identity is read and all roles stay lazy.
- **Why:** Setup must not load a large external collection into memory.

### CaseDataTests.test_well_replay_reads_no_trajectory_arrays

This test aims to verify that Well replay restores layout without probing values.

- **Test ID:** SCD10
- **Given:** An indexed Well collection and a saved case snapshot.
- **When:** Replay while all trajectory reads deliberately fail.
- **Expect:** The same snapshot and layout return without any trajectory read.
- **Why:** Every training worker should not repeat layout discovery or normalization.

### CaseDataTests.test_well_extra_native_file_rejects_saved_membership

This test aims to verify that Well replay rejects newly added official members.

- **Test ID:** SCD11
- **Given:** A snapshot followed by an additional validation HDF5 file.
- **When:** Replay while trajectory reads deliberately fail.
- **Expect:** Membership mismatch is reported before reading values.
- **Why:** Changed directory contents must not silently alter an existing experiment.

### CaseDataTests.test_well_trajectory_access_reads_one_and_preserves_values

This test aims to verify that SourceCase.trajectory reads one selected Well sample.

- **Test ID:** SCD12
- **Given:** A validation fixture with values arange(36)+100 across two samples.
- **When:** Request validation sample one while observing actual reads.
- **Expect:** One read returns CPU float32 values 118 through 135 in native order.
- **Why:** On-demand inspection and batching must preserve sample/frame alignment.

### CaseDataTests.test_identity_and_count_require_no_value_reads

This test aims to verify that SourceCase identity and counts use membership only.

- **Test ID:** SCD13
- **Given:** A replayed Well case whose reader deliberately rejects array access.
- **When:** Query test count and identity index one.
- **Expect:** Two records and the declared RecordRef/source alias are returned.
- **Why:** Progress and provenance should not cause unnecessary source reads.

### CaseDataTests.test_later_well_layout_mismatch_is_rejected_at_access

This test aims to verify that lazy access enforces the saved layout.

- **Test ID:** SCD14
- **Given:** A valid Well source and a snapshot declaring a different scalar unit.
- **When:** Replay without probing values and read a validation record.
- **Expect:** Access reports a trajectory layout mismatch.
- **Why:** Deferred loading still must enforce saved channel meaning.

### CaseDataTests.test_snapshot_task_change_rejected_before_source_index

This test aims to verify that snapshot task changes fail before source discovery.

- **Test ID:** SCD15
- **Given:** A valid Well snapshot and a changed requested history.
- **When:** Replay with index_well deliberately forbidden.
- **Expect:** A saved task mismatch occurs before indexing files.
- **Why:** Resuming a different forecasting task must not reuse fitted statistics.

### CaseDataTests.test_snapshot_source_change_rejected_before_source_index

This test aims to verify that snapshot source revision changes fail before indexing.

- **Test ID:** SCD16
- **Given:** A valid Well snapshot and a changed declared source revision.
- **When:** Replay with source indexing deliberately forbidden.
- **Expect:** A saved source mismatch occurs before indexing files.
- **Why:** Source provenance must remain explicit across resumed stages.

### CaseDataTests.test_snapshot_is_json_ready_without_mappingproxy_copy

This test aims to verify that generated source metadata serializes without deepcopy.

- **Test ID:** SCD17
- **Given:** A GeneratedSourceConfig whose parameters are immutable mappings.
- **When:** Build and JSON-round-trip the case snapshot.
- **Expect:** Plain JSON metadata retains all requested parameters and channel names.
- **Why:** Frozen source declarations must persist without copying unsupported proxies.

### CaseDataTests.test_snapshot_rejects_cross_role_group_overlap

This test aims to verify that validate_snapshot rejects overlapping scientific groups.

- **Test ID:** SCD18
- **Given:** A valid snapshot with one validation group replaced by a training group.
- **When:** Validate the supplied snapshot without reading source arrays.
- **Expect:** FoldMembership rejects the group overlap.
- **Why:** Persisted role declarations must obey the same scientific separation contract.

### CaseDataTests.test_snapshot_rejects_layout_field_task_mismatch

This test aims to verify that validate_snapshot checks selected field meaning.

- **Test ID:** SCD19
- **Given:** A state task whose saved channel describes another field.
- **When:** Validate the snapshot.
- **Expect:** A saved layout/task mismatch is reported.
- **Why:** Matching channel counts alone cannot establish physical channel identity.

### CaseDataTests.test_snapshot_rejects_boolean_schema

This test aims to verify that validate_snapshot distinguishes bool from schema two.

- **Test ID:** SCD20
- **Given:** An otherwise valid snapshot with schema=True.
- **When:** Validate the snapshot.
- **Expect:** A schema mismatch is reported.
- **Why:** Python bool/integer equality must not weaken the persisted format contract.

### CaseDataTests.test_output_below_raw_is_rejected_before_writes

This test aims to verify that raw Well descendants cannot receive artifacts.

- **Test ID:** SCD21
- **Given:** An output path below the raw collection that does not yet exist.
- **When:** Load the case with source indexing deliberately forbidden.
- **Expect:** Path overlap is rejected and no output folder is created.
- **Why:** Experiment setup must never write into downloaded raw data.

### CaseDataTests.test_output_ancestor_of_raw_is_rejected

This test aims to verify that output ancestors of raw Well data are rejected.

- **Test ID:** SCD22
- **Given:** The artifact location is the parent of the raw collection.
- **When:** Check actual case paths.
- **Expect:** Path overlap is reported.
- **Why:** Experiment directories and raw inputs must remain separate in both directions.

### CaseDataTests.test_output_symlink_into_raw_is_rejected

This test aims to verify that symlink aliases cannot bypass raw path separation.

- **Test ID:** SCD23
- **Given:** An output parent symlink points to the raw Well directory.
- **When:** Check an uncreated artifact child below that symlink.
- **Expect:** Actual path overlap is rejected without creating the child.
- **Why:** Lexically different paths can still refer to the same raw input tree.

### CaseDataTests.test_disjoint_paths_resolve_without_creating_artifacts

This test aims to verify that valid path checks resolve output without writes.

- **Test ID:** SCD24
- **Given:** Disjoint raw and output paths containing a lexical parent segment.
- **When:** Check the case paths.
- **Expect:** The canonical output Path returns and remains absent.
- **Why:** Coordinators need a safe lock/output location before preparation.

### CaseDataTests.test_unselected_fold_rejected_before_io

This test aims to verify that loading requires an explicitly selected fold.

- **Test ID:** SCD25
- **Given:** A Well case selecting only official assignment zero.
- **When:** Request fold one.
- **Expect:** A selected-fold error occurs before source files are accessed.
- **Why:** Runtime selection must respect the declared experiment campaign.

### CaseDataTests.test_trajectory_index_validation_precedes_reads

This test aims to verify that SourceCase rejects invalid trajectory index types.

- **Test ID:** SCD26
- **Given:** A Well case and boolean, slice and NumPy-integer indices.
- **When:** Request trajectories with these indices.
- **Expect:** A Python integer TypeError occurs before any source read.
- **Why:** Inspection must not interpret booleans or slices as sample identities.

### CaseDataTests.test_generated_trajectory_returns_eager_storage_view

This test aims to verify that generated trajectory access avoids a tensor copy.

- **Test ID:** SCD27
- **Given:** An eager generated SourceCase.
- **When:** Request its first training trajectory.
- **Expect:** Its storage pointer matches the backing role tensor.
- **Why:** Plotting or inspection should not duplicate complete eager trajectories.

### CaseDataTests.test_generated_multiple_fields_preserve_components

This test aims to verify that generated assembly uses selected field/component order.

- **Test ID:** SCD28
- **Given:** Saved generated identities whose records contain scalar state and vector fields.
- **When:** Load the task selecting vector first and state second.
- **Expect:** Three channels contain vector second=7, vector first=9, then native state.
- **Why:** Generated and external cases must share the same complete-field adapter contract.

### CaseDataTests.test_snapshot_rejects_unknown_top_level_keys

This test aims to verify that validate_snapshot rejects unknown format keys.

- **Test ID:** SCD29
- **Given:** A valid Well snapshot with an extra undeclared top-level key.
- **When:** Validate the snapshot.
- **Expect:** A case snapshot key error occurs.
- **Why:** Resume must not silently discard unsupported provenance declarations.

### CaseDataTests.test_worker_count_validation_precedes_preparation

This test aims to verify that load_source_case requires a positive worker count.

- **Test ID:** SCD30
- **Given:** A missing generated preparation and invalid boolean, zero, float or negative workers.
- **When:** Attempt loading each request.
- **Expect:** A worker-count error occurs and preparation remains absent.
- **Why:** Invalid execution settings must fail before generating or writing data.

### CaseDataTests.test_saved_layout_frame_count_matches_task

This test aims to verify that validate_snapshot checks selected frame count.

- **Test ID:** SCD31
- **Given:** A three-frame task whose saved layout claims four time frames.
- **When:** Validate the snapshot.
- **Expect:** A saved layout/task mismatch is reported.
- **Why:** Shape metadata must not change the saved forecasting horizon.

## test_experiment_source_files.py

### ExperimentSourceFilesTests.test_generated_snapshot_is_saved_and_hashed_exactly

This test aims to verify that create_run saves the exact generated data snapshot.

- **Test ID:** ESF01
- **Given:** A real prepared generated case with explicit role identities and layout.
- **When:** Create its experiment run and read data.json and run.json.
- **Expect:** The snapshot equals the supplied object and its saved bytes match data_sha256.
- **Why:** Resume requires the exact source, task and membership used for training.

### ExperimentSourceFilesTests.test_generated_snapshot_retains_preparation_hashes

This test aims to verify that create_run retains generated preparation checksums.

- **Test ID:** ESF02
- **Given:** A generated preparation with its four saved manifest and split files.
- **When:** Create a run and inspect preparation_sha256.
- **Expect:** Every saved checksum matches its corresponding real preparation file.
- **Why:** The new shared snapshot must retain existing generated replay protection.

### ExperimentSourceFilesTests.test_well_run_uses_outputs_without_touching_raw_files

This test aims to verify that create_run separates Well outputs from its raw collection.

- **Test ID:** ESF03
- **Given:** Real official Well files and an independent artifact directory.
- **When:** Create and verify the Well experiment run.
- **Expect:** The run is under artifacts/runs, has no generated hashes, and raw bytes are unchanged.
- **Why:** External collections must remain usable without fabricated generated preparations.

### ExperimentSourceFilesTests.test_changed_snapshot_is_rejected_on_resume

This test aims to verify that verify_run rejects changed data.json bytes.

- **Test ID:** ESF04
- **Given:** A run whose data.json is modified after its checksum was saved.
- **When:** Verify the run for resume.
- **Expect:** A ValueError identifies changed data.json.
- **Why:** Training must not silently resume with different declared membership.

### ExperimentSourceFilesTests.test_snapshot_symlink_is_rejected_on_resume

This test aims to verify that verify_run rejects a symbolic-link data.json.

- **Test ID:** ESF05
- **Given:** An unchanged snapshot moved outside the run and replaced with a symlink.
- **When:** Verify the run for resume.
- **Expect:** A ValueError requires data.json to be a local file.
- **Why:** Matching bytes do not authorize redirecting a run's metadata through a link.

### ExperimentSourceFilesTests.test_snapshot_task_must_match_selected_case

This test aims to verify that create_run rejects a mismatched snapshot task.

- **Test ID:** ESF06
- **Given:** A valid case and a snapshot declaring a different context length.
- **When:** Attempt to create the run.
- **Expect:** A ValueError occurs before its runs directory is created.
- **Why:** Saved forecasting semantics must describe the selected experiment.

### ExperimentSourceFilesTests.test_snapshot_source_must_match_selected_case

This test aims to verify that create_run rejects a mismatched snapshot source.

- **Test ID:** ESF07
- **Given:** A generated case and a snapshot declaring another generation seed.
- **When:** Attempt to create the run.
- **Expect:** A ValueError occurs before its runs directory is created.
- **Why:** Source identity must not be changed while retaining the current settings.

### ExperimentSourceFilesTests.test_snapshot_fold_must_match_run_selection

This test aims to verify that create_run rejects a mismatched snapshot fold.

- **Test ID:** ESF08
- **Given:** Run fold zero and a snapshot declaring fold one.
- **When:** Attempt to create the run.
- **Expect:** A ValueError occurs before publication.
- **Why:** The saved membership must belong to the assignment selected by the run.

### ExperimentSourceFilesTests.test_external_run_can_own_a_pretraining_stage

This test aims to verify that create_pretraining recognizes any snapshot-backed run.

- **Test ID:** ESF09
- **Given:** A running Well experiment with data_sha256 and no generated preparation hashes.
- **When:** Create its pretraining stage metadata.
- **Expect:** A separate pretraining/run.json is created in status created.
- **Why:** Run-stage identity must not depend on which source provider supplied records.

### ExperimentSourceFilesTests.test_output_symlink_cannot_redirect_writes_into_raw_collection

This test aims to verify that create_run rejects aliased raw/output overlap.

- **Test ID:** ESF10
- **Given:** An artifact child path under a symlink pointing into the raw Well directory.
- **When:** Create a run directly with that output declaration and a valid source snapshot.
- **Expect:** A ValueError reports overlap and no child directory is created in raw data.
- **Why:** Direct callers must not be able to write experiment artifacts into the collection.

## test_training_sources.py

### TrainingSourceTests.test_direct_eager_case_keeps_validation_values

This test aims to verify that TrajectoryData still accepts eager CaseData.

- **Test ID:** TS01
- **Given:** Six real generated diffusion trajectories in three fixed roles.
- **When:** Set up Lightning data using the eager CaseData directly.
- **Expect:** Validation context and targets equal the original ordered tensors.
- **Why:** Generated experiments must retain their existing eager batching path.

### TrainingSourceTests.test_generated_source_case_uses_eager_roles

This test aims to verify that TrajectoryData unwraps generated SourceCase data.

- **Test ID:** TS02
- **Given:** A generated SourceCase containing saved diffusion trajectories.
- **When:** Set up and iterate its test loader.
- **Expect:** Test tensors equal the SourceCase eager test role in order.
- **Why:** Source-independent orchestration must preserve generated values and membership.

### TrainingSourceTests.test_well_source_case_preserves_native_validation_values

This test aims to verify that TrajectoryData batches official Well validation data.

- **Test ID:** TS03
- **Given:** Two rectangular native valid trajectories with sample and time offsets.
- **When:** Iterate the validation loader for a Well SourceCase.
- **Expect:** Shape is batch,time,x,y,channel and values retain sample and time order.
- **Why:** Lazy integration must not transpose spatial axes or resplit native validation.

### TrainingSourceTests.test_lazy_setup_does_not_read_trajectories

This test aims to verify that TrajectoryData setup does not read lazy records.

- **Test ID:** TS04
- **Given:** A Well SourceCase whose layout and membership are already declared.
- **When:** Set up loaders while trajectory access deliberately raises AssertionError.
- **Expect:** Setup succeeds and creates loaders without invoking trajectory access.
- **Why:** Loader construction must not scan or eagerly materialize the collection.

### TrainingSourceTests.test_execution_controls_reach_eager_batch_builder

This test aims to verify that TrajectoryData forwards eager loader controls.

- **Test ID:** TS05
- **Given:** Explicit loader execution settings, one-step rollouts and stride two.
- **When:** Set up a generated SourceCase with a captured batch-builder call.
- **Expect:** Execution controls, window policy and Lightning rank reach make_loaders unchanged.
- **Why:** Data-module defaults must not override requested execution or sharding settings.

### TrainingSourceTests.test_execution_controls_reach_lazy_batch_builder

This test aims to verify that TrajectoryData forwards lazy loader controls.

- **Test ID:** TS06
- **Given:** A Well SourceCase, explicit loader controls, one-step rollouts and stride two.
- **When:** Set up the data module with a captured lazy batch-builder call.
- **Expect:** Its exact role objects, layout and controls reach make_trajectory_loaders.
- **Why:** Lazy loading must preserve both declared membership and execution choices.

### TrainingSourceTests.test_joint_worker_receives_training_window_policy

This test aims to verify that joint worker setup retains configured windows.

- **Test ID:** TS07
- **Given:** A generated source and resolved rollout length one with stride two.
- **When:** Build its joint data module through the experiment worker helper.
- **Expect:** TrajectoryData retains both window controls unchanged.
- **Why:** Configured windows must reach worker batching instead of reverting to full rollouts.

### TrainingSourceTests.test_pretraining_does_not_receive_joint_window_policy

This test aims to verify that transport pretraining keeps its separate pairing policy.

- **Test ID:** TS08
- **Given:** A generated source and settings containing joint rollout controls.
- **When:** Build the pretraining data module through the experiment worker helper.
- **Expect:** Its constructor receives the source case and all execution controls, without joint windows.
- **Why:** One-step pretraining must share source loading while retaining its own pairing policy.

### TrainingSourceTests.test_eager_preflight_receives_training_window_policy

This test aims to verify that eager preflight uses the worker training windows.

- **Test ID:** TS09
- **Given:** A generated source and one-step windows with stride two.
- **When:** Check batching before starting a worker with a captured eager builder.
- **Expect:** The builder receives rollout_steps one and window_stride two.
- **Why:** Preflight coverage checks must describe the batches actually used by training.

### TrainingSourceTests.test_lazy_preflight_receives_training_window_policy

This test aims to verify that lazy preflight uses the worker training windows.

- **Test ID:** TS10
- **Given:** An official Well source and one-step windows with stride two.
- **When:** Check batching before starting a worker with a captured lazy builder.
- **Expect:** The builder receives rollout_steps one and window_stride two.
- **Why:** Lazy source coverage must be validated with the requested training horizon.

### TrainingSourceTests.test_pretraining_preflight_accepts_padding_with_its_one_step_windows

This test aims to verify that preflight uses the padded one-step transport loader.

- **Test ID:** TS11
- **Given:** One four-frame training trajectory, history one, two devices and joint horizon two.
- **When:** Preflight a case with two validation/test trajectories and pretraining enabled.
- **Expect:** Joint settings build first, followed by the accepted one-step, stride-one loader.
- **Why:** An uneven transport window count must use padding and its own forecast policy.

### TrainingSourceTests.test_well_pretraining_dispatch_retains_lazy_source_and_loading_controls

This test aims to verify that pretraining workers receive their lazy Well source.

- **Test ID:** TS12
- **Given:** A native source and enabled pin-memory loading with zero workers.
- **When:** Build its transport pretraining data module.
- **Expect:** The source case and pin-memory setting are retained with one-step, stride-one windows.
- **Why:** Well data must use the same pretraining entry point without eager collection loading.

## test_well_runner.py

### WellCompletedRunnerTests.test_actual_fit_and_test_save_checkpoint_and_finite_result

This test aims to verify that run_experiment completes real Well FNO training.

- **Test ID:** WR01
- **Given:** Two trajectories per official role on a rectangular 2-by-3 grid.
- **When:** Run one CPU FNO epoch and its separate checkpoint test worker.
- **Expect:** A checkpoint, finite test relative error and completed status are saved.
- **Why:** Reader integration must reach real optimization and evaluation beyond mocked orchestration.

### WellCompletedRunnerTests.test_maxabs_uses_only_selected_training_frames

This test aims to verify that the Well runner fits max-absolute scales on training only.

- **Test ID:** WR02
- **Given:** Training prefix maximum 1212 and validation/test values above 10000.
- **When:** Inspect the statistics from the completed run.
- **Expect:** Scale is exactly 1212 and provenance contains the exact saved train membership.
- **Why:** Held-out values and unselected later frames must not influence normalization.

### WellCompletedRunnerTests.test_complete_pipeline_does_not_write_raw_collection

This test aims to verify that Well training leaves its raw collection untouched.

- **Test ID:** WR03
- **Given:** Exact raw file names and bytes captured before launching the run.
- **When:** Compare the collection after real fit and test workers complete.
- **Expect:** Every raw file and byte is unchanged and output is under the separate artifact root.
- **Why:** Normalization, checkpoints and experiment metadata must not alter external data.

### WellResumeRunnerTests.test_resume_uses_saved_normalization_without_refitting

This test aims to verify that Well resume reuses saved normalization and membership.

- **Test ID:** WR04
- **Given:** A real FNO checkpoint from a run deliberately interrupted before test evaluation.
- **When:** Resume while normalization fitting deliberately raises if invoked.
- **Expect:** Evaluation completes and data.json and normalization.json remain byte-identical.
- **Why:** Resumed workers must use the original training scale and official assignment.

### WellResumeRunnerTests.test_changed_official_membership_fails_before_worker_launch

This test aims to verify that Well resume rejects a changed official collection.

- **Test ID:** WR05
- **Given:** A saved run followed by an additional train HDF5 shard.
- **When:** Resume with worker launch replaced by a captured mock.
- **Expect:** A membership mismatch raises and no training or evaluation worker launches.
- **Why:** Resuming must not silently incorporate newly downloaded trajectories.

### WellResumeRunnerTests.test_plot_prediction_rejects_another_forecast_task_without_normalization

This test aims to verify that plotting rejects data from another forecast task.

- **Test ID:** WR06
- **Given:** A saved Well run without normalization and a case using a different history length.
- **When:** Request its plotting model while model construction and weight loading deliberately fail if called.
- **Expect:** The saved-data mismatch is reported before either model or checkpoint access.
- **Why:** Comparisons must enforce the complete saved declaration even when no scale provenance exists.

### WellComparisonRunnerTests.test_lazy_campaign_plots_preserve_official_record_identities

This test aims to verify that a real Well comparison plots its official role records.

- **Test ID:** WR07
- **Given:** A tiny rectangular Well collection and a one-epoch CPU FNO campaign.
- **When:** Complete training, lazy train/validation inspection and test comparison plotting.
- **Expect:** Fold zero stays official and every saved image identifies the expected native record.
- **Why:** Campaign orchestration must connect lazy source access to images without changing membership.

### WellComparisonRunnerTests.test_completed_lazy_campaign_resume_reuses_model_and_scales

This test aims to verify that completed Well comparisons resume without fitting.

- **Test ID:** WR08
- **Given:** A completed Well FNO campaign with saved scales, membership and model checkpoint.
- **When:** Resume while worker launch and normalization fitting deliberately raise if invoked.
- **Expect:** Saved model plots are reused or regenerated and snapshot/statistic bytes stay unchanged.
- **Why:** Completed campaigns must retain their original normalization and official assignment.

## test_normalization_workflow.py

### NormalizationWorkflowTests.test_saved_scale_is_fitted_on_training_trajectories

This test aims to verify that the saved scale uses the training fold.

- **Test ID:** NW01
- **Given:** A completed normalized experiment and its saved training trajectories.
- **When:** Read its normalization statistics.
- **Expect:** Each saved scale is the maximum absolute training value for its channel.
- **Why:** Normalization must use the actual training data without refitting held-out roles.

### NormalizationWorkflowTests.test_saved_statistics_identify_training_records

This test aims to verify that normalization records its training membership.

- **Test ID:** NW02
- **Given:** A completed normalized experiment.
- **When:** Read normalization.json.
- **Expect:** The recorded fold and record IDs match its saved training role.
- **Why:** The source of the fitted statistics must be auditable.

### NormalizationWorkflowTests.test_held_out_values_do_not_change_fitted_scale

This test aims to verify that held-out values cannot affect the fitted scale.

- **Test ID:** NW03
- **Given:** The same training role and validation fields increased by one thousand.
- **When:** Fit statistics for both cases.
- **Expect:** The fitted scales are equal.
- **Why:** Validation must not influence preprocessing statistics.

### NormalizationWorkflowTests.test_pretraining_checkpoint_contains_saved_scale

This test aims to verify that transport pretraining saves its input scale.

- **Test ID:** NW04
- **Given:** A completed transport pretraining stage with normalized inputs.
- **When:** Read its last checkpoint.
- **Expect:** Its scale matches normalization.json.
- **Why:** Joint training must restore transport weights fitted in the same units.

### NormalizationWorkflowTests.test_test_values_do_not_change_fitted_scale

This test aims to verify that test values cannot affect the fitted scale.

- **Test ID:** NW12
- **Given:** The same training role and test fields increased by one thousand.
- **When:** Fit statistics for both cases.
- **Expect:** The fitted scales are equal.
- **Why:** Test data must not influence preprocessing statistics.

### NormalizationWorkflowTests.test_joint_checkpoint_contains_saved_scale

This test aims to verify that joint training saves its input scale.

- **Test ID:** NW05
- **Given:** A completed normalized joint-training stage.
- **When:** Read the validation-selected checkpoint.
- **Expect:** Its scale matches normalization.json.
- **Why:** Resume and later evaluation must recover the training units.

### NormalizationWorkflowTests.test_changed_statistics_are_rejected

This test aims to verify that a run rejects modified normalization statistics.

- **Test ID:** NW06
- **Given:** A copy of a completed run whose saved scale has been changed.
- **When:** Verify the run.
- **Expect:** A ValueError reports the changed normalization file.
- **Why:** Resume and plotting must not silently use different units.

### NormalizationWorkflowTests.test_checkpoint_with_different_scale_is_rejected

This test aims to verify that checkpoints cannot use another normalization scale.

- **Test ID:** NW07
- **Given:** A checkpoint with scale two and a run with scale four.
- **When:** Verify the checkpoint against the run's scale.
- **Expect:** A ValueError reports the mismatch.
- **Why:** Model weights and their input units must stay together.

### NormalizationWorkflowTests.test_scale_for_different_training_membership_is_rejected

This test aims to verify that saved scales belong to the selected training records.

- **Test ID:** NW10
- **Given:** A saved scale and a case whose first training record ID differs.
- **When:** Load the saved normalization for that case.
- **Expect:** A ValueError reports that the training fold does not match.
- **Why:** Statistics must not be reused for a different training population.

### NormalizationWorkflowTests.test_unknown_normalization_method_is_rejected

This test aims to verify that the experiment rejects unknown normalization methods.

- **Test ID:** NW11
- **Given:** An experiment configured with a normalization method named mystery.
- **When:** Read the experiment settings.
- **Expect:** A ValueError names the allowed normalization methods.
- **Why:** An unrecognized setting must never silently disable normalization.

### NormalizationWorkflowTests.test_forecast_is_returned_in_physical_units

This test aims to verify that saved-run forecasts are restored to physical units.

- **Test ID:** NW08
- **Given:** A model adding one normalized unit to each channel, scales two and four, and a physical initial frame (two, four).
- **When:** Predict one frame using the saved scales.
- **Expect:** The physical prediction is (four, eight).
- **Why:** Inspection and comparison figures must use the original field units.

### NormalizationWorkflowTests.test_pretraining_loss_uses_normalized_fields

This test aims to verify that transport pretraining uses normalized inputs and targets.

- **Test ID:** NW09
- **Given:** An identity-initialized LSNO, history two, target four and scale two.
- **When:** Compute one pretraining MSE.
- **Expect:** The loss is one in normalized units.
- **Why:** Transport pretraining and joint training must use the same field scale.

## test_runner_source_paths.py

### RunnerSourcePathTests.test_missing_resume_campaign_fails_before_loading_or_creating_artifacts

This test aims to verify that comparison resume cannot create a missing campaign.

- **Test ID:** RP01
- **Given:** A valid generated campaign whose artifact and comparison directories do not exist.
- **When:** Resume with source loading deliberately raising if reached.
- **Expect:** FileNotFoundError identifies the missing comparison and no artifact directory appears.
- **Why:** A resume command must not generate data or create lock files before discovering there is no saved campaign.

### RunnerSourcePathTests.test_fresh_campaign_rejects_linked_comparisons_before_source_loading

This test aims to verify that a fresh comparison rejects an aliased output parent.

- **Test ID:** RP02
- **Given:** artifact/comparisons links to a raw-data directory containing one marker file.
- **When:** Start the campaign with source loading deliberately raising if reached.
- **Expect:** A symbolic-link error occurs before loading and the raw directory gains no files.
- **Why:** Comparison setup must not create plans or locks inside an external collection.

### RunnerSourcePathTests.test_saved_plot_comparisons_reject_output_parent_symlink_before_writes

This test aims to verify that saved comparison plotting rejects an aliased output parent.

- **Test ID:** RP03
- **Given:** A completed run and a comparisons directory linked to a raw-data directory.
- **When:** Request saved comparison plots with rendering captured by a mock.
- **Expect:** A symbolic-link error occurs, rendering is not called and raw data remain unchanged.
- **Why:** Plot-only commands must honor the same output boundary as training campaigns.

### RunnerSourcePathTests.test_named_comparison_symlink_is_rejected

This test aims to verify that the comparison path guard rejects a linked named output.

- **Test ID:** RP04
- **Given:** A normal comparisons parent whose campaign child links to another directory.
- **When:** Resolve the campaign output path.
- **Expect:** A symbolic-link error occurs and the linked target stays empty.
- **Why:** Checking only the parent would still allow a campaign name to redirect writes.

## test_windows.py

### WindowTests.test_hundred_frames_produce_eighty_one_ten_step_windows

This test aims to verify that sliding forecasts include every complete start.

- **Test ID:** SW01
- **Given:** One trajectory stores frames 0 through 99 with history 10 and rollout 10.
- **When:** Iterate its training windows.
- **Expect:** Exactly 81 starts, each context s..s+9 followed by targets s+10..s+19.
- **Why:** Both history and targets consume frames and the last complete start is 80.

### WindowTests.test_stride_selects_only_its_declared_start_positions

This test aims to verify that window_stride spaces complete forecast starts.

- **Test ID:** SW02
- **Given:** One hundred frames, ten history and target frames, and stride 30.
- **When:** Iterate the training role.
- **Expect:** Starts are exactly 0, 30 and 60; off-stride start 80 is not added.
- **Why:** Stride defines exposure without inventing a special final window.

### WindowTests.test_last_partial_model_batch_is_retained

This test aims to verify that batch_size counts forecast windows.

- **Test ID:** SW03
- **Given:** Eighty-one windows and batch size seven.
- **When:** Inspect loader length and consume an epoch.
- **Expect:** Twelve model batches contain eleven groups of seven and a final four.
- **Why:** Training step counts must reflect the real samples without dropping a remainder.

### WindowTests.test_validation_and_test_keep_their_full_fixed_forecast

This test aims to verify that sliding windows affect training membership only.

- **Test ID:** SW04
- **Given:** Three separate hundred-frame trajectories and ten-step training forecasts.
- **When:** Consume validation and test roles.
- **Expect:** Each has one sample, history 0..9 and all ninety remaining targets.
- **Why:** Evaluation coverage and scientific split assignments must stay fixed.

### WindowTests.test_omitting_horizon_keeps_one_full_forecast

This test aims to verify that rollout_steps=None preserves full-trajectory training.

- **Test ID:** SW05
- **Given:** A hundred selected frames and ten history frames.
- **When:** Build training with no explicit rollout horizon.
- **Expect:** One sample has ninety forecast targets.
- **Why:** Existing experiment configurations must retain their training interval.

### WindowTests.test_windows_are_views_of_eager_trajectory_storage

This test aims to verify that indexing eager windows avoids dataset expansion.

- **Test ID:** SW06
- **Given:** A caller-owned hundred-frame training tensor.
- **When:** Access the final training window before batch collation.
- **Expect:** Context storage starts at source frame 80 and targets at frame 90.
- **Why:** Overlapping windows must not multiply retained source-array memory.

### WindowTests.test_static_inputs_follow_each_eager_window_without_time_repetition

This test aims to verify that every window keeps its trajectory's static input.

- **Test ID:** SW07
- **Given:** Two source trajectories have distinct constant conditioning values.
- **When:** Iterate all their training windows.
- **Expect:** Each Bx1x1x1 static tensor identifies the source of its context.
- **Why:** Conditioning must neither shift with time nor become a forecast target.

### WindowTests.test_nonpositive_and_noninteger_horizons_are_rejected

This test aims to verify that training horizons require positive Python integers.

- **Test ID:** SW08
- **Given:** Zero, negative, boolean, fractional and NumPy-integer horizons.
- **When:** Construct loaders with each horizon.
- **Expect:** TypeError or ValueError names rollout_steps.
- **Why:** Forecast lengths need exact nonempty frame counts.

### WindowTests.test_horizon_must_fit_after_history

This test aims to verify that every declared horizon fits its selected observations.

- **Test ID:** SW09
- **Given:** A hundred frames, ten history frames and 91 forecast steps.
- **When:** Construct loaders.
- **Expect:** ValueError explains that rollout_steps must fit after history.
- **Why:** A partial target must never silently shorten the requested training task.

### WindowTests.test_stride_requires_a_positive_python_integer

This test aims to verify that sliding stride requires a positive exact frame count.

- **Test ID:** SW10
- **Given:** Zero, negative, boolean, fractional and NumPy-integer strides.
- **When:** Construct loaders with each stride.
- **Expect:** TypeError or ValueError names window_stride.
- **Why:** Invalid strides cannot define an unambiguous ordered set of starts.

### LazyWindowTests.test_window_setup_performs_no_source_reads

This test aims to verify that lazy window indexing uses declared metadata only.

- **Test ID:** SW11
- **Given:** A lazy trajectory reader and known hundred-frame layout.
- **When:** Build loaders and inspect training dataset and batch counts.
- **Expect:** Eighty-one windows, twelve batches and no reader calls.
- **Why:** Dataset construction must not scan large external collections.

### LazyWindowTests.test_one_batch_reads_each_source_once

This test aims to verify that lazy batched window fetching groups source reads.

- **Test ID:** SW12
- **Given:** Two hundred-frame sources provide 162 training windows in one batch.
- **When:** Consume that model batch.
- **Expect:** Each source is read once and all encoded source/start pairs appear.
- **Why:** Reading HDF5 once per overlapping window would dominate training cost.

### LazyWindowTests.test_consecutive_window_batches_reuse_one_recent_source

This test aims to verify that lazy windows reuse a source between model batches.

- **Test ID:** SW13
- **Given:** One source has 81 windows spread across twelve batches with workers zero.
- **When:** Consume a whole epoch.
- **Expect:** All windows are emitted with exactly one source read.
- **Why:** A bounded recent-trajectory cache avoids repeating expensive HDF5 reads.

### LazyWindowTests.test_cache_moves_forward_when_a_batch_crosses_sources

This test aims to verify that mixed-source batches retain locality across batches.

- **Test ID:** SW14
- **Given:** Two sources each have 81 windows and model batches contain sixty windows.
- **When:** Consume three model batches, including one source transition.
- **Expect:** Both sources are read exactly once and 162 windows are retained.
- **Why:** Batch boundaries must not defeat reuse of the last trajectory tensor.

### LazyWindowTests.test_lazy_static_mask_is_reused_for_every_window

This test aims to verify that batched lazy windows preserve static geometry.

- **Test ID:** SW15
- **Given:** One three-frame source declares a fixed two-by-three mask.
- **When:** Batch its two history-one and target-one windows.
- **Expect:** One source read supplies both unchanged masks and both target starts.
- **Why:** Static inputs belong to the trajectory and do not vary with window position.

### LazyWindowTests.test_spawn_worker_reuses_one_source_across_window_batches

This test aims to verify that window caching remains local to a real worker.

- **Test ID:** SW23
- **Given:** A picklable reader logs calls from one spawned loader worker.
- **When:** Consume 81 windows across twelve model batches and release the worker.
- **Expect:** Every start is covered and the worker logs exactly one source read.
- **Why:** Multiprocessing must retain efficient source reuse and return tensor batches.

### WindowSamplerTests.test_epoch_order_is_reproducible_and_changes_between_epochs

This test aims to verify that window permutations are seeded independently per epoch.

- **Test ID:** SW16
- **Given:** Two loaders share seed 17 and contain two trajectories with 81 starts each.
- **When:** Compare sampler orders at epochs zero and one.
- **Expect:** Orders agree within each epoch, change across epochs and cover all 162 IDs.
- **Why:** Reproducible training needs fresh ordering without omissions or duplicates.

### WindowSamplerTests.test_shuffling_does_not_consume_global_torch_rng

This test aims to verify that window sampling uses only local random generators.

- **Test ID:** SW17
- **Given:** A saved global Torch random state before loader construction.
- **When:** Construct and consume a windowed training epoch.
- **Expect:** The global random state remains unchanged.
- **Why:** Data order must not perturb model initialization or unrelated stochastic work.

### WindowSamplerTests.test_sampler_keeps_each_trajectorys_windows_in_one_block

This test aims to verify that shuffled windows retain source locality.

- **Test ID:** SW18
- **Given:** Three trajectories each contribute 81 windows.
- **When:** Inspect the seeded training permutation.
- **Expect:** The source index changes only twice, with every source covered once.
- **Why:** Grouping starts allows source reads to be reused between model batches.

### WindowSamplerTests.test_distributed_ranks_partition_windows_with_equal_step_counts

This test aims to verify that distributed window training has exact equal coverage.

- **Test ID:** SW19
- **Given:** Three four-frame training sources each supply two windows and two ranks.
- **When:** Iterate both ranks with batch size two.
- **Expect:** Rank ID sets are disjoint, cover all six windows and each has two steps.
- **Why:** Training may divide by window count even when trajectory count does not divide.

### WindowSamplerTests.test_distributed_training_pads_nondivisible_window_count

This test aims to verify that distributed windows fill equal rank populations.

- **Test ID:** SW20
- **Given:** One source contributes 81 training windows and evaluation roles divide by two.
- **When:** Build loaders for two ranks.
- **Expect:** Both ranks receive 41 windows, covering all 81 with one repeated prefix ID.
- **Why:** Padding allows equal distributed steps without discarding a training window.

### WindowSamplerTests.test_evaluation_marks_padding_without_changing_unique_membership

This test aims to verify that uneven evaluation marks repeated trajectories.

- **Test ID:** SW21
- **Given:** Six training windows divide by two ranks but validation has three trajectories.
- **When:** Build loaders for two ranks.
- **Expect:** Four validation samples contain three valid members and one padding repeat.
- **Why:** Metrics must count official members once while ranks retain equal step counts.

### WindowSamplerTests.test_lazy_distributed_shards_cover_windows_before_any_reads

This test aims to verify that lazy rank setup partitions starts using metadata.

- **Test ID:** SW22
- **Given:** Three four-frame training sources contribute six windows over two ranks.
- **When:** Construct each rank and inspect its training sampler.
- **Expect:** The ranks cover all six window IDs once without reading any source.
- **Why:** Distributed preparation must remain inexpensive for external collections.

### WindowSamplerTests.test_padding_repeats_seeded_prefix_reproducibly_across_epochs

This test aims to verify that window padding follows each seeded common order.

- **Test ID:** SW24
- **Given:** Two sources with three starts each and four distributed ranks.
- **When:** Reconstruct the rank-interleaved orders at epochs zero and one twice.
- **Expect:** Each epoch equals its six unique IDs followed by its first two IDs.
- **Why:** Repeated windows must be deterministic and follow the current shuffled epoch.

### WindowSamplerTests.test_more_ranks_than_windows_cycles_the_complete_prefix

This test aims to verify that tiny window populations pad every rank.

- **Test ID:** SW25
- **Given:** Two training windows and eight ranks without shuffling.
- **When:** Inspect every rank's sampler indices and reported sample count.
- **Expect:** Each rank has one sample, alternating window IDs zero and one.
- **Why:** Padding must work when its repeated prefix is longer than the population.

### WindowSamplerTests.test_explicit_drop_last_omits_only_the_incomplete_rank_group

This test aims to verify that explicit sampler truncation keeps equal rank counts.

- **Test ID:** SW26
- **Given:** Six ordered windows and four ranks with drop_last=True.
- **When:** Inspect each rank's sampler indices.
- **Expect:** Each rank receives one ID and only the final two IDs are omitted.
- **Why:** The inherited drop_last argument must not produce unequal distributed steps.

### WindowSamplerTests.test_explicit_drop_last_returns_no_samples_when_population_is_too_small

This test aims to verify that sampler truncation handles an empty rank group.

- **Test ID:** SW27
- **Given:** Two windows and eight ranks with drop_last=True.
- **When:** Inspect every rank's iteration and reported size.
- **Expect:** Every rank reports and yields zero samples.
- **Why:** Truncation must not emit indices after the inherited sampler length is zero.

### WindowSamplerTests.test_padded_sampling_preserves_global_torch_rng

This test aims to verify that padding leaves the global Torch RNG unchanged.

- **Test ID:** SW28
- **Given:** A saved global RNG state and an uneven six-window population on four ranks.
- **When:** Shuffle and pad every rank using seed 37 and epoch two.
- **Expect:** The global Torch random state remains byte-for-byte unchanged.
- **Why:** Distributed data shuffling must not perturb model or augmentation randomness.

### WindowSamplerTests.test_single_start_matches_ordinary_distributed_sampler_padding

This test aims to verify that a single start keeps ordinary sampler ordering.

- **Test ID:** SW29
- **Given:** Three whole-trajectory training windows and eight ranks at epoch four.
- **When:** Compare each window sampler with Torch's DistributedSampler.
- **Expect:** Both emit identical seeded, padded indices and report the same length.
- **Why:** Whole-trajectory training must preserve its established sampling behavior.

## test_window_workflow.py

### WindowWorkflowTests.test_fno_optimizer_sees_all_training_windows

This test aims to verify that the FNO worker optimizes every training window.

- **Test ID:** WW01
- **Given:** Two five-frame native trajectories, history two, rollout one and batch four.
- **When:** Run one real CPU FNO training epoch and its separate test worker.
- **Expect:** Six windows produce two optimizer steps and a finite saved test metric.
- **Why:** Passing a short horizon through configuration must change actual training batches.

### WindowWorkflowTests.test_saved_test_score_uses_full_fixed_physical_forecast

This test aims to verify that windowed training retains full physical test forecasts.

- **Test ID:** WW02
- **Given:** A real one-step-trained checkpoint with scales [38,76] and three held-out targets.
- **When:** Restore its FNO and calculate full-trajectory relative errors independently in NumPy.
- **Expect:** The mean of both three-step physical errors equals the saved worker test metric.
- **Why:** Training horizon must not shorten evaluation or move reported errors to scaled units.

### WindowWorkflowTests.test_windowed_training_scale_includes_late_training_frames

This test aims to verify that short training windows preserve full train-only scales.

- **Test ID:** WW03
- **Given:** Training extrema [38,76] occur in the last frame, beyond the first training window.
- **When:** Inspect the statistics fitted before the actual windowed FNO run.
- **Expect:** Both complete-training extrema are saved and membership excludes held-out records.
- **Why:** Window length must not truncate normalization fitting or include validation/test values.

### WindowWorkflowTests.test_saved_configuration_records_training_window_policy

This test aims to verify that saved experiments declare the training window policy.

- **Test ID:** WW04
- **Given:** Explicit training rollout one, stride one and an available five-frame task prefix.
- **When:** Inspect the actual run's saved resolved configuration and source snapshot.
- **Expect:** Horizon and stride remain training controls while the task retains all five frames.
- **Why:** Replaying a run needs both available observations and the distinct optimization horizon.

### WindowWorkflowTests.test_completed_resume_preserves_windows_without_refitting

This test aims to verify that completed windowed runs resume their saved policy.

- **Test ID:** WW05
- **Given:** A completed FNO experiment with its exact configuration and normalization bytes.
- **When:** Resume while worker launches and normalization fitting deliberately fail if called.
- **Expect:** Resume succeeds without launching or refitting and both saved files remain unchanged.
- **Why:** Completed resume must replay scientific controls without changing data interpretation.

### WindowWorkflowTests.test_resume_rejects_changed_window_horizon

This test aims to verify that resume rejects a changed training forecast horizon.

- **Test ID:** WW06
- **Given:** A completed rollout-one experiment and a new declaration requesting rollout two.
- **When:** Resume using that changed configuration while source loading deliberately fails if called.
- **Expect:** Configuration verification rejects the change before reading source values.
- **Why:** A resumed optimizer must not silently change which training windows it fits.

### WindowWorkflowTests.test_native_window_batch_reads_once_per_trajectory_and_keeps_final_start

This test aims to verify that native window batching reuses complete source reads.

- **Test ID:** WW07
- **Given:** Six pressure windows from two native trajectories and one geometry mask per trajectory.
- **When:** Assemble all six windows in one actual source-backed training batch while counting reads.
- **Expect:** Exactly two reads supply starts 0,1,2 for each identity and the unchanged float masks.
- **Why:** The last legal start must be trained without rereading HDF5 for every overlapping window.

### WindowWorkflowTests.test_native_heldout_roles_keep_initial_history_and_full_targets

This test aims to verify that native validation and test roles do not become windows.

- **Test ID:** WW08
- **Given:** A rollout-one training declaration and two native trajectories in each held-out role.
- **When:** Assemble validation and test loaders through the experiment data-module factory.
- **Expect:** Each role has two samples with original two-frame histories and all three targets.
- **Why:** Overlapping optimization windows must not change official held-out forecast definitions.

### WindowWorkflowTests.test_windowed_campaign_preserves_native_files

This test aims to verify that windowed optimization leaves the raw collection unchanged.

- **Test ID:** WW09
- **Given:** Exact native file bytes captured before actual sliding-window FNO training.
- **When:** Compare the HDF5 collection after fitting, test evaluation and source-backed batching.
- **Expect:** Every raw file remains byte-identical.
- **Why:** Window creation must select views rather than rewrite or preprocess native files in place.

### GeneratedWindowWorkflowTests.test_generated_source_module_uses_windows_and_keeps_fixed_holdouts

This test aims to verify that generated experiments share the sliding-window strategy.

- **Test ID:** WW10
- **Given:** Two generated training trajectories with three frames, history one and rollout one.
- **When:** Build and iterate the eager SourceCase Lightning data module.
- **Expect:** Four training windows preserve every consecutive frame pair and test stays two samples.
- **Why:** Native-source integration must not leave generated experiments on a different training policy.

### DistributedWindowWorkflowTests.test_two_rank_training_consumes_every_window_and_advances_sampler_epochs

This test aims to verify that two Lightning ranks train exact epoch-aware window shards.

- **Test ID:** WW11
- **Given:** Three five-frame trajectories, history one, rollout one, two CPU ranks and batch four.
- **When:** Train a scalar model for two epochs while recording actual consumed windows on both ranks.
- **Expect:** Each epoch consumes all twelve windows once, sampler epochs advance and both ranks take four updates.
- **Why:** Window sharding must use sample counts, preserve partial batches and follow Lightning's epoch control.

## test_audit_execution.py

### CompletedResumeArtifactTests.test_completed_resume_requires_its_selected_checkpoint

This test aims to verify that completed resume rejects a missing checkpoint.

- **Test ID:** RA01
- **Given:** A completed run has a saved test result but its selected checkpoint is absent.
- **When:** Resume with either last or best checkpoint selection after successful data verification.
- **Expect:** An error identifies the missing checkpoint before the run is reported reusable.
- **Why:** A completed result must not hide deletion of the model artifact it identifies.

## test_training_output_paths.py

### TrainingOutputPathTests.test_lock_rejects_existing_symbolic_link

This test aims to verify that a lock never opens an existing raw-file alias.

- **Test ID:** TOP01
- **Given:** A runner lock symlink to a raw sentinel with known bytes.
- **When:** Acquire the lock.
- **Expect:** ValueError rejects the link and the sentinel bytes stay unchanged.
- **Why:** Lock ownership must not depend on a file outside the designated output tree.

### TrainingOutputPathTests.test_lock_rejects_dangling_symbolic_link

This test aims to verify that a dangling lock link cannot create a raw file.

- **Test ID:** TOP02
- **Given:** A lock symlink whose raw target does not exist.
- **When:** Acquire the lock.
- **Expect:** ValueError occurs and the target remains absent.
- **Why:** Opening a lock in append mode would otherwise create its external target.

### TrainingOutputPathTests.test_lock_rejects_hard_link

This test aims to verify that a lock rejects an inode shared with raw data.

- **Test ID:** TOP03
- **Given:** A local-looking lock hardlinked to a raw sentinel.
- **When:** Acquire the lock.
- **Expect:** ValueError names hard links and preserves the raw bytes.
- **Why:** Resolving a path alone cannot detect a second name for the same inode.

### TrainingOutputPathTests.test_run_lock_rejects_unsafe_tree_before_creating_lock

This test aims to verify that run locking validates existing nested artifacts first.

- **Test ID:** TOP04
- **Given:** A run whose nested metric folder links to the raw directory.
- **When:** Enter the run lock.
- **Expect:** ValueError occurs before the runner lock is created.
- **Why:** A coordinator must reject an unsafe run before later status or artifact writes.

### TrainingOutputPathTests.test_logger_rejects_directory_alias_before_construction

This test aims to verify that managed CSV logging rejects an external metric directory.

- **Test ID:** TOP05
- **Given:** The run metrics directory links to the raw collection.
- **When:** Configure the worker logger.
- **Expect:** ValueError occurs before constructing CSVLogger and no raw version folder appears.
- **Why:** Lightning chooses version filenames internally, so the complete existing subtree needs checking.

### TrainingOutputPathTests.test_logger_rejects_nested_hard_link

This test aims to verify that managed logging rejects shared nested metric files.

- **Test ID:** TOP06
- **Given:** An existing version CSV shares the inode of a raw sentinel.
- **When:** Configure the worker logger.
- **Expect:** ValueError occurs before logger construction and preserves the sentinel.
- **Why:** Existing logger trees must not retain writable aliases outside the run.

### TrainingOutputPathTests.test_best_checkpoint_rejects_directory_alias

This test aims to verify that best-checkpoint setup rejects an external save directory.

- **Test ID:** TOP07
- **Given:** The checkpoints directory links to raw data and contains no last checkpoint.
- **When:** Configure validation-based checkpoint selection.
- **Expect:** ValueError occurs before ModelCheckpoint construction.
- **Why:** Missing last.ckpt must not make an unsafe checkpoint directory look harmless.

### TrainingOutputPathTests.test_best_checkpoint_rejects_hard_link

This test aims to verify that best-checkpoint setup rejects shared checkpoint inodes.

- **Test ID:** TOP08
- **Given:** The local last.ckpt is hardlinked to a raw sentinel.
- **When:** Configure the checkpoint callback.
- **Expect:** ValueError occurs before callback construction and preserves the sentinel.
- **Why:** A local checkpoint name must not permit overwriting another source file.

### TrainingOutputPathTests.test_native_trainer_rejects_log_directory_alias

This test aims to verify that the standalone trainer confines its native CSV logger.

- **Test ID:** TOP09
- **Given:** The requested output folder contains a logs symlink to raw data.
- **When:** Build the ordinary trainer.
- **Expect:** ValueError occurs before constructing Lightning's Trainer.
- **Why:** The low-level training API must protect its own output layout without source metadata.

### TrainingOutputPathTests.test_native_trainer_rejects_checkpoint_hard_link

This test aims to verify that standalone checkpoint setup rejects shared files.

- **Test ID:** TOP10
- **Given:** The output checkpoint folder contains a hardlink to a raw sentinel.
- **When:** Build the ordinary trainer.
- **Expect:** ValueError occurs before Lightning initialization and leaves raw bytes unchanged.
- **Why:** Future checkpoint filenames are third-party choices inside a validated tree.

### TrainingOutputPathTests.test_native_training_preserves_regular_output_flow

This test aims to verify that confinement allows real training in an ordinary output tree.

- **Test ID:** TOP11
- **Given:** A tiny generated-style eager case and a fresh local model output folder.
- **When:** Fit one actual CPU epoch through the shared trainer.
- **Expect:** A last checkpoint and training CSV appear beneath the output while raw bytes stay unchanged.
- **Why:** Output validation must preserve normal optimizer, logging and checkpoint behavior.

### TrainingOutputPathTests.test_worker_rejects_result_outside_configured_artifact

This test aims to verify that test workers reject result overrides outside their artifact root.

- **Test ID:** TOP12
- **Given:** A configured run and a requested test result in its sibling raw folder.
- **When:** Dispatch the test worker.
- **Expect:** ValueError occurs before run verification or source loading and creates no raw result.
- **Why:** A worker command must not bypass the coordinator's output confinement.

### TrainingOutputPathTests.test_worker_rejects_unrelated_stage_directory

This test aims to verify that worker stage directories must match the saved run.

- **Test ID:** TOP13
- **Given:** Valid settings for one run but an unrelated raw directory argument.
- **When:** Dispatch the fit worker.
- **Expect:** ValueError identifies the configured directory before run verification or data access.
- **Why:** Stage selection must not grant an output override to another directory.

### TrainingOutputPathTests.test_worker_accepts_result_inside_configured_artifact

This test aims to verify that test worker results retain their valid configured destination.

- **Test ID:** TOP14
- **Given:** A result path inside the run and captured worker-stage dependencies.
- **When:** Dispatch the test worker.
- **Expect:** The test stage receives that exact absolute path.
- **Why:** Confinement must preserve the coordinator's ordinary result handoff.

### TrainingOutputPathTests.test_worker_rejects_shared_result_inode_inside_artifact

This test aims to verify that an artifact-local worker result cannot alias raw bytes.

- **Test ID:** TOP20
- **Given:** A result inside the artifact root, outside the run, hardlinked to a raw sentinel.
- **When:** Dispatch the test worker with that result override.
- **Expect:** ValueError occurs before data loading and preserves the sentinel.
- **Why:** Staying inside the root by pathname does not establish ownership of an existing inode.

### TrainingOutputPathTests.test_run_rejects_unsafe_tree_before_status_or_data_writes

This test aims to verify that run entry rejects unsafe saved subtrees before mutation.

- **Test ID:** TOP15
- **Given:** A resumed run whose nested checkpoint shares a raw sentinel inode.
- **When:** Start the experiment with preparation and status writes captured.
- **Expect:** ValueError occurs before locking preparation, loading data or changing status.
- **Why:** A late artifact check would allow earlier stage mutations in an unsafe run.

### TrainingOutputPathTests.test_pretraining_rejects_stage_alias_before_status_write

This test aims to verify that pretraining cannot redirect stage status writes.

- **Test ID:** TOP16
- **Given:** The run pretraining directory links to an external raw stage folder.
- **When:** Begin or resume pretraining.
- **Expect:** ValueError occurs before reading stage status or writing a transition.
- **Why:** Transport checkpoints and stage metadata must belong to the selected run.

### TrainingOutputPathTests.test_coordinator_test_handoff_uses_run_local_temporary_directory

This test aims to verify that coordinator test handoff stays inside the run.

- **Test ID:** TOP17
- **Given:** A completed fit and a captured test worker writing a small result.
- **When:** Execute the remaining experiment stages.
- **Expect:** The result temporary directory is inside the run and removed after reading.
- **Why:** Workers need no system-temporary output escape to return scalar metrics.

### TrainingOutputPathTests.test_preparation_lock_rejects_directory_alias

This test aims to verify that preparation locking rejects an aliased output directory.

- **Test ID:** TOP18
- **Given:** A preparation path symlink to raw data.
- **When:** Enter the preparation lock.
- **Expect:** ValueError occurs before creating a sibling lock file.
- **Why:** Resolving away the alias would conceal an output escape before data preparation.

### TrainingOutputPathTests.test_preparation_lock_does_not_open_unrelated_shared_lock_file

This test aims to verify that directory locking never opens a sibling lock file.

- **Test ID:** TOP19
- **Given:** A sibling file named after the preparation shares a raw sentinel inode.
- **When:** Acquire that preparation lock.
- **Expect:** Directory locking succeeds without changing the sibling file or raw bytes.
- **Why:** A parent-directory descriptor avoids creating or opening artifacts outside the destination.

### TrainingOutputPathTests.test_preparation_lock_creates_no_sibling_artifact

This test aims to verify that preparation locking does not create output files or its destination.

- **Test ID:** TOP24
- **Given:** An absent preparation beneath an existing parent directory.
- **When:** Acquire and release its preparation lock.
- **Expect:** Parent entries remain identical and the preparation stays absent.
- **Why:** Coordination must preserve exclusive-new-destination creation without sibling lock artifacts.

### TrainingOutputPathTests.test_sibling_preparations_serialize_across_processes

This test aims to verify that sibling preparation locks coordinate separate processes.

- **Test ID:** TOP25
- **Given:** The parent process holds one preparation lock and a child requests its sibling's lock.
- **When:** Wait for the child's request, then release the parent lock.
- **Expect:** The child enters only after release and exits successfully.
- **Why:** Parent-directory locking must provide real process exclusion for shared preparation work.

### TrainingOutputPathTests.test_preparation_lock_releases_after_exception

This test aims to verify that exceptional preparation exits release the directory lock.

- **Test ID:** TOP26
- **Given:** A preparation body that raises a deliberate RuntimeError.
- **When:** Exit it and attempt an independent nonblocking lock on the same parent directory.
- **Expect:** The exception propagates and the new descriptor acquires the lock immediately.
- **Why:** Failed generation must not retain coordination locks after cleanup.

### TrainingOutputPathTests.test_comparison_directory_rejects_nested_output_alias

This test aims to verify that named comparison setup checks nested renderer directories.

- **Test ID:** TOP21
- **Given:** A normal campaign containing a fold GIF directory symlink to raw data.
- **When:** Resolve the campaign's managed comparison directory.
- **Expect:** ValueError rejects the nested alias and raw contents remain unchanged.
- **Why:** Checking only the named campaign folder misses later renderer destinations.

### TrainingOutputPathTests.test_comparison_directory_rejects_shared_nested_metric

This test aims to verify that comparison setup rejects hardlinked report files.

- **Test ID:** TOP22
- **Given:** A campaign evaluation CSV shares a raw sentinel inode.
- **When:** Resolve its managed comparison directory.
- **Expect:** ValueError identifies the hard link and preserves the raw bytes.
- **Why:** Existing report files need inode ownership checks before any report is replaced.

### TrainingOutputPathTests.test_comparison_directory_rejects_explicit_preparation_alias

This test aims to verify that comparison setup retains the declared path for alias checks.

- **Test ID:** TOP23
- **Given:** An explicit preparation path symlink to another ordinary directory.
- **When:** Resolve a new comparison beneath the supplied alias.
- **Expect:** ValueError rejects the alias before creating comparison directories.
- **Why:** Resolving the preparation first would erase the evidence of an output redirect.

## test_report_output_paths.py

### OutputPathContractTests.test_path_rejects_live_and_dangling_symlink_components

This test aims to verify that checked_output_path rejects every symlink component.

- **Test ID:** ROUT01
- **Given:** Live and dangling output-directory aliases leading to external paths.
- **When:** Validate an uncreated report below either linked component.
- **Expect:** ValueError and unchanged raw and external directory membership.
- **Why:** Resolving a destination first can conceal an alias that redirects later writes.

### OutputPathContractTests.test_path_rejects_hardlinked_output_file

This test aims to verify that checked_output_path rejects multiply linked output files.

- **Test ID:** ROUT02
- **Given:** A report filename hardlinked to an original source file.
- **When:** Validate that output leaf under its otherwise ordinary output directory.
- **Expect:** ValueError before either hardlink's bytes change.
- **Why:** A hardlink has no symlink target but ordinary writes can still overwrite raw data.

### OutputPathContractTests.test_path_rejects_destination_outside_declared_root

This test aims to verify that checked_output_path enforces its explicit output root.

- **Test ID:** ROUT03
- **Given:** An ordinary new filename in a sibling directory, without aliases.
- **When:** Validate it against the designated output root.
- **Expect:** ValueError and no sibling output directory is created.
- **Why:** Protecting source aliases alone does not confine artifacts to the requested output folder.

### OutputPathContractTests.test_path_rejects_overlap_with_explicit_raw_collection

This test aims to verify that checked_output_path excludes declared raw collections.

- **Test ID:** ROUT04
- **Given:** An otherwise contained output path below a forbidden native collection.
- **When:** Validate it with the common ancestor as root and the raw directory forbidden.
- **Expect:** ValueError before the raw directory gains any entry.
- **Why:** Output-root containment must not authorize writes to data nested within that root.

### OutputPathContractTests.test_recursive_preflight_rejects_deep_linked_leaf

This test aims to verify that check_output_tree inspects existing nested report leaves.

- **Test ID:** ROUT05
- **Given:** A normal output tree with a linked image several directories below it.
- **When:** Validate the whole tree before any report writer runs.
- **Expect:** ValueError despite the root and intermediate directories being ordinary.
- **Why:** Checking only the output directory misses aliases in later generated filenames.

### OutputPathContractTests.test_recursive_preflight_rejects_nonregular_output_entry

This test aims to verify that check_output_tree rejects a FIFO rather than opening it.

- **Test ID:** ROUT06
- **Given:** A named pipe among otherwise ordinary report entries.
- **When:** Preflight the output tree.
- **Expect:** ValueError without reading the pipe or changing any entry.
- **Why:** Nonregular paths can block publication or redirect effects beyond an ordinary artifact file.

### OutputPathContractTests.test_failed_atomic_writer_preserves_previous_artifact_and_removes_temporary

This test aims to verify that atomic_output preserves its destination on writer failure.

- **Test ID:** ROUT20
- **Given:** An existing ordinary report and a writer that fails after writing partial temporary bytes.
- **When:** Exit atomic publication through that deliberately raised RuntimeError.
- **Expect:** The original report and every other entry stay identical, with no temporary file remaining.
- **Why:** A failed renderer or array serializer must not leave a truncated artifact or stray output.

### OutputPathContractTests.test_failed_atomic_replacement_preserves_previous_artifact_and_cleans_temporary

This test aims to verify that atomic_output cleans up a failed publication operation.

- **Test ID:** ROUT21
- **Given:** An existing report and a complete new temporary file, but os.replace deliberately fails.
- **When:** Publish through atomic_output while the replacement raises OSError.
- **Expect:** The error propagates, the prior report stays intact and no temporary entry survives.
- **Why:** Filesystem publication failures must not destroy the last complete artifact.

### OutputPathContractTests.test_successful_atomic_publication_keeps_temporary_and_artifact_inside_output

This test aims to verify that atomic_output publishes complete bytes within its output root.

- **Test ID:** ROUT22
- **Given:** An existing ordinary report and a complete replacement payload.
- **When:** Successfully finish its atomic publication context.
- **Expect:** Only the destination changes, with all temporary storage inside its output parent.
- **Why:** Failure protection must retain normal replacement behavior without external temporary artifacts.

### NativeReportOutputTests.test_plotting_raw_collection_without_run_config_does_not_create_a_lock

This test aims to verify that plot_saved_run rejects raw collections before locking.

- **Test ID:** ROUT24
- **Given:** Each native collection with official role files but no saved-run config.json.
- **When:** Supply its raw directory to the saved-run plotting entry point.
- **Expect:** FileNotFoundError and identical source bytes and directory membership, without .runner.lock.
- **Why:** A mistaken plotting path must not create an experiment lock among downloaded data.

### NativeReportOutputTests.test_loading_config_rejects_declared_artifact_directory_alias

This test aims to verify that load_experiment checks the declared artifact path for aliases.

- **Test ID:** ROUT25
- **Given:** A valid native experiment whose artifact_path links to an unrelated ordinary directory.
- **When:** Parse the configuration through the public experiment loader.
- **Expect:** ValueError with every source, configuration and destination entry unchanged.
- **Why:** Resolving configuration paths first must not conceal a redirected output root.

### NativeReportOutputTests.test_loading_config_rejects_artifact_alias_hidden_before_parent_traversal

This test aims to verify that load_experiment rejects an alias preceding a parent traversal.

- **Test ID:** ROUT26
- **Given:** A native configuration declaring artifacts/alias/../escaped-output, with alias targeting elsewhere.
- **When:** Parse the configuration before any case preparation or output publication.
- **Expect:** ValueError and unchanged raw, artifact and external directory contents.
- **Why:** Lexically collapsing parent components can hide the alias that changes the actual output location.

### NativeReportOutputTests.test_prediction_file_symlink_cannot_overwrite_native_hdf5

This test aims to verify that evaluate_test refuses aliased prediction filenames.

- **Test ID:** ROUT07
- **Given:** Each native problem and a saved prediction filename linked to its raw HDF5 shard.
- **When:** Request complete-test evaluation with prediction persistence enabled.
- **Expect:** Rejection before inference, with exact source bytes and all entry names unchanged.
- **Why:** np.save follows file aliases and can replace a downloaded trajectory with forecast bytes.

### NativeReportOutputTests.test_prediction_directory_alias_cannot_publish_into_raw_or_external_folder

This test aims to verify that evaluate_test refuses redirected prediction directories.

- **Test ID:** ROUT08
- **Given:** Native cases whose prediction directory links to raw data or an external folder.
- **When:** Request prediction persistence for every official test trajectory.
- **Expect:** Rejection before inference and no new files or directories at either linked destination.
- **Why:** A safe prediction basename does not protect a directory alias above it.

### NativeReportOutputTests.test_hardlinked_metric_leaves_cannot_overwrite_native_hdf5

This test aims to verify that evaluate_test refuses hardlinked JSON, CSV and error arrays.

- **Test ID:** ROUT09
- **Given:** Both native problems with one report leaf hardlinked to a raw HDF5 shard.
- **When:** Evaluate with metrics.json, metrics.csv or per_trajectory_step_errors.npy aliased.
- **Expect:** Each case fails before inference, preserving exact raw and output directory contents.
- **Why:** Directory and symlink checks do not detect ordinary filenames sharing a raw file's inode.

### NativeReportOutputTests.test_field_plot_and_gif_directory_alias_is_rejected_before_inference

This test aims to verify that evaluate_test rejects aliased field-image output directories.

- **Test ID:** ROUT10
- **Given:** Plot/GIF output directories linked to raw or external folders for both native problems.
- **When:** Request one genuine field example per model.
- **Expect:** Preflight rejects every alias without forecasting or adding any image or animation.
- **Why:** All visualization formats must remain under the declared output boundary.

### NativeReportOutputTests.test_plot_cache_outside_artifact_root_is_rejected_before_inference

This test aims to verify that evaluate_test confines optional prediction caches.

- **Test ID:** ROUT11
- **Given:** Native cases with a caller-supplied plot_cache outside their artifact roots.
- **When:** Request a field example using that otherwise ordinary cache path.
- **Expect:** Rejection before prediction and no cache or report directory publication.
- **Why:** Temporary comparison storage is still an artifact and must respect the output boundary.

### NativeReportOutputTests.test_normal_report_rerun_keeps_real_metrics_plots_gifs_and_caches_inside_output

This test aims to verify that safe native report reruns still publish all requested artifacts.

- **Test ID:** ROUT12
- **Given:** Ordinary artifact directories for both native datasets and deterministic physical forecasts.
- **When:** Evaluate twice with real metric writers, field plots, GIFs, predictions and an in-root cache.
- **Expect:** Valid images/arrays inside artifacts, complete test coverage and byte-identical raw trees.
- **Why:** Alias protection must preserve supported reruns instead of disabling normal experiment outputs.

### AggregateOutputProtectionTests.test_seed_aggregation_rejects_symlinked_report_leaf_without_partial_publication

This test aims to verify that seed aggregation rejects aliased report files before writes.

- **Test ID:** ROUT13
- **Given:** Real saved two-seed reports and aggregate metrics.json linked to a native source shard.
- **When:** Aggregate the selected model reports without training or inference.
- **Expect:** ValueError and every input, raw file and output entry remains unchanged.
- **Why:** Protecting per-model evaluation does not automatically protect the final campaign artifacts.

### AggregateOutputProtectionTests.test_seed_aggregation_rejects_hardlinked_rollout_array_without_partial_publication

This test aims to verify that seed aggregation rejects a hardlinked numerical output.

- **Test ID:** ROUT14
- **Given:** Real seed reports and an aggregate FNO error-array filename sharing a raw shard's inode.
- **When:** Request the complete seed comparison.
- **Expect:** ValueError before scalar tables, curves or arrays can mutate source bytes or add files.
- **Why:** Aggregate NumPy output needs the same hardlink protection as JSON and visualization output.

### DirectWriterProtectionTests.test_png_writer_rejects_symlinked_filename

This test aims to verify that save_figure rejects an existing linked PNG leaf.

- **Test ID:** ROUT15
- **Given:** A PNG filename linked to an original source file.
- **When:** Call the actual figure publisher directly, without the experiment driver.
- **Expect:** ValueError while both the link and every original byte remain unchanged.
- **Why:** Shared visualization APIs must uphold output protection independently of caller preflight.

### DirectWriterProtectionTests.test_png_writer_rejects_linked_parent_directory

This test aims to verify that save_figure rejects a directory alias above its PNG.

- **Test ID:** ROUT16
- **Given:** An output subdirectory linked to the raw collection.
- **When:** Publish a new PNG through that directory using the real writer.
- **Expect:** ValueError before creating the PNG or a temporary image under raw data.
- **Why:** Atomic leaf replacement alone does not prevent writes through an aliased parent.

### DirectWriterProtectionTests.test_gif_writer_rejects_symlinked_filename

This test aims to verify that save_evaluation_gif rejects an existing linked GIF leaf.

- **Test ID:** ROUT17
- **Given:** A GIF filename linked to an original source file.
- **When:** Invoke the actual animation publisher with two valid forecast frames.
- **Expect:** ValueError with the source tree and link unchanged.
- **Why:** Animation publication must honor the same file-ownership boundary as static figures.

### DirectWriterProtectionTests.test_gif_writer_rejects_linked_parent_directory

This test aims to verify that save_evaluation_gif rejects an aliased animation directory.

- **Test ID:** ROUT18
- **Given:** A GIF output directory linked to the raw collection.
- **When:** Invoke the real animation writer through that directory.
- **Expect:** ValueError before either an animation or a temporary GIF is written in raw data.
- **Why:** Safe animation basenames cannot compensate for an unsafe output parent.

### DirectWriterProtectionTests.test_physical_array_writer_rejects_hardlinked_npz

This test aims to verify that write_physics_arrays rejects a hardlinked archive leaf.

- **Test ID:** ROUT19
- **Given:** The physical_metrics.npz destination shares an original source file's inode.
- **When:** Publish a valid float64 prediction/reference/error archive directly.
- **Expect:** ValueError before changing source bytes or replacing the aliased output entry.
- **Why:** Dedicated physical diagnostics must protect inputs independently of the main report path.

### DirectWriterProtectionTests.test_image_writers_reject_hardlinked_png_and_gif_leaves

This test aims to verify that direct image writers reject multiply linked destinations.

- **Test ID:** ROUT23
- **Given:** PNG and GIF output leaves hardlinked to an original source file.
- **When:** Invoke each real publisher directly with valid figures or forecast fields.
- **Expect:** ValueError while source bytes, aliases and directory membership remain unchanged.
- **Why:** A direct renderer must enforce file ownership even without any symlink or driver preflight.

## test_zero_channel_reports.py

### ZeroChannelReportTests.test_exact_native_forecast_with_zero_channel_finishes_tables_and_field_plots

This test aims to verify that evaluate_test completes exact zero-channel native forecasts.

- **Test ID:** ZCR01
- **Given:** Official Helmholtz test pressure with nonzero real and identically zero imaginary channels.
- **When:** Evaluate exact physical forecasts using real native reads, metrics, tables and image writers.
- **Expect:** All forecast errors are zero, peak ratio is one, and both channels have PNG/GIF artifacts.
- **Why:** A defined whole-field error must not fail because an optional channel peak ratio is undefined.

### ZeroChannelReportTests.test_forecast_error_in_zero_reference_channel_remains_in_full_and_step_metrics

This test aims to verify that evaluate_test counts forecast error in zero reference channels.

- **Test ID:** ZCR02
- **Given:** Exact real pressure and a false constant imaginary prediction of one against zero.
- **When:** Compute native report metrics while peak ratios use only nonzero reference channels.
- **Expect:** Full and per-step relative L2 match independent positive norms while peak ratio stays one.
- **Why:** Making an optional diagnostic defined must not hide errors in an excluded peak channel.

### ZeroChannelReportTests.test_zero_channel_native_reports_remain_finite_through_seed_aggregation

This test aims to verify that aggregate_seed_reports accepts real zero-channel native reports.

- **Test ID:** ZCR03
- **Given:** Exact native forecasts for all three declared models and seeds 17 and 29.
- **When:** Replace the fixture's scalar reports with actual evaluation outputs and aggregate both seeds.
- **Expect:** Finite comparison tables and plots, zero forecast errors, and peak mean one with zero seed SD.
- **Why:** A local diagnostic fix must retain the saved scalar schema consumed by repeated experiments.
