# Test catalog

Each test checks one behavior; see the test file for its executable assertions.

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

### AllExperimentsTests.test_campaign_has_one_model_section_and_data_folds

This test aims to verify that the campaign declares models and folds once.

- **Test ID:** AE24
- **Given:** The all-experiments JSON configuration.
- **When:** Inspect its top-level sections and data settings.
- **Expect:** Models are in models, folds are in data.folds, and model and comparison are absent.
- **Why:** The configuration should have one clear place for each choice.

### AllExperimentsTests.test_resume_accepts_equivalent_older_plan

This test aims to verify that an equivalent older plan can resume.

- **Test ID:** AE25
- **Given:** A saved plan with the earlier base-model section and equivalent resolved models.
- **When:** Compare it with the current campaign plan for a 64-point case.
- **Expect:** The plans match after resolving all model settings.
- **Why:** Reorganizing the configuration must not prevent an unchanged run from resuming.

### AllExperimentsTests.test_resume_rejects_a_changed_model_architecture

This test aims to verify that resume rejects a changed model architecture.

- **Test ID:** AE26
- **Given:** A saved plan with a different LSNO core width.
- **When:** Compare it with the current campaign plan for a 64-point case.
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

### AllExperimentsTests.test_campaign_schedules_all_sixteen_cases

This test aims to verify that the complete campaign schedules every problem.

- **Test ID:** AE15
- **Given:** The all-experiments configuration with CPU execution for the scheduling check.
- **When:** Start the campaign without a case index.
- **Expect:** Each of the sixteen case indices is passed to the comparison runner.
- **Why:** No problem should be omitted from the configured campaign.

### AllExperimentsTests.test_all_generated_problem_variants_are_present

This test aims to verify that the configuration includes every planned generated variant.

- **Test ID:** AE01
- **Given:** The requested diffusion, wave, advection, Burgers, Navier-Stokes and Euler variants.
- **When:** Read the complete configuration.
- **Expect:** All sixteen named cases appear once with distinct preparation paths.
- **Why:** Each requested problem must be addressable as a separate array job.

### AllExperimentsTests.test_each_case_uses_requested_trajectory_count_and_observations

This test aims to verify that every case requests the same trajectory and time settings.

- **Test ID:** AE02
- **Given:** The complete generated-data configuration.
- **When:** Read the source settings of each case.
- **Expect:** Each requests 1,280 trajectories and 50 frames.
- **Why:** All comparisons must use the requested sample count and frame count.

### AllExperimentsTests.test_forced_flow_uses_reference_generation_settings

This test aims to verify that the forced-flow case specifies its numerical recipe.

- **Test ID:** AE16
- **Given:** The appended forced_navier_stokes campaign case.
- **When:** Inspect the source parameters.
- **Expect:** It uses a 256-point solve grid, 64-point output, unit observations and 1e-4 integration steps.
- **Why:** A data comparison needs the intended grid and time scales to be explicit.

### AllExperimentsTests.test_forced_flow_observations_begin_at_one

This test aims to verify that the forced-flow case starts observations at time one.

- **Test ID:** AE18
- **Given:** The forced-flow case with a small grid and a shorter integration run.
- **When:** Generate two observations at the configured interval of one.
- **Expect:** Their physical times are one and two.
- **Why:** This recipe starts after one observation interval, not at time zero.

### AllExperimentsTests.test_forced_flow_case_prepares_disjoint_trajectories

This test aims to verify that load_case prepares the configured forced-flow source.

- **Test ID:** AE17
- **Given:** The forced-flow case reduced to ten trajectories on an eight-point grid.
- **When:** Prepare it through the training data API using five folds.
- **Expect:** Train, validation and test contain six, two and two disjoint groups.
- **Why:** Training must consume generated trajectories without leaking their groups.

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
- **Expect:** Its observation times are zero and 0.01.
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

### AllExperimentsTests.test_all_case_directories_use_the_shared_root

This test aims to verify that every case directory is named under one shared root.

- **Test ID:** AE13
- **Given:** The all-experiments configuration and its shared data root.
- **When:** Load the comparison settings.
- **Expect:** Each preparation path is the resolved root followed by its case name.
- **Why:** Data, model runs and comparison artifacts should be organized by problem.

### AllExperimentsTests.test_campaign_uses_the_requested_training_duration

This test aims to verify that each model uses the requested training duration.

- **Test ID:** AE11
- **Given:** The complete experiment configuration.
- **When:** Read its training and pretraining settings.
- **Expect:** Joint training uses 500 epochs and LSNO pretraining uses 50 epochs.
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

### RunnerProgressTests.test_fresh_training_reports_starting_from_scratch

- **Test ID:** RPR09
- **Given:** A fresh run without transport pretraining.
- **When:** Start joint training.
- **Expect:** The log reports that no joint checkpoint is loaded and training starts from scratch.
- **Why:** A new run's initialization must be clear.

### RunnerProgressTests.test_resume_without_joint_checkpoint_reports_starting_from_scratch

- **Test ID:** RPR10
- **Given:** A resumed run without a joint checkpoint or transport pretraining.
- **When:** Start joint training.
- **Expect:** The log reports that the checkpoint is absent and training starts from scratch.
- **Why:** A resumed experiment does not always restore model weights.

### RunnerProgressTests.test_fresh_joint_training_reports_pretrained_initialization

- **Test ID:** RPR11
- **Given:** A fresh joint run with transport pretraining enabled.
- **When:** Start joint training.
- **Expect:** The log identifies pretrained initialization and says no joint checkpoint is loaded.
- **Why:** Pretrained weights must not be described as starting from scratch.

### RunnerProgressTests.test_fresh_pretraining_reports_starting_from_scratch

- **Test ID:** RPR12
- **Given:** Fresh transport pretraining.
- **When:** Start its training stage.
- **Expect:** The log says no checkpoint is loaded and pretraining starts from scratch.
- **Why:** Users should know that pretraining uses new weights.

### RunnerProgressTests.test_resume_without_pretraining_checkpoint_reports_starting_from_scratch

- **Test ID:** RPR13
- **Given:** A resumed run with no local pretraining checkpoint.
- **When:** Start transport pretraining.
- **Expect:** The log says the checkpoint is absent and pretraining starts from scratch.
- **Why:** Resuming an experiment does not guarantee pretraining has a checkpoint.

### RunnerProgressTests.test_joint_resume_reports_checkpoint_overrides_pretraining

- **Test ID:** RPR14
- **Given:** A joint-training checkpoint and enabled pretraining.
- **When:** Resume joint training.
- **Expect:** The log says the joint checkpoint replaces pretrained initialization.
- **Why:** The last restored model weights are the ones used for training.

### RunnerProgressTests.test_resume_without_joint_checkpoint_reports_pretrained_initialization

- **Test ID:** RPR15
- **Given:** A resumed run with pretraining enabled and no joint checkpoint.
- **When:** Start joint training.
- **Expect:** The log reports the absent joint checkpoint and pretrained weights.
- **Why:** A restarted joint stage can still use completed pretraining.

### RunnerProgressTests.test_workers_report_normalization_scales

- **Test ID:** RPR16
- **Given:** Pretraining, training and test workers with scales 2 and 4.
- **When:** Start each worker with the training operation stubbed.
- **Expect:** The stage reports its inputs, scales and run context.
- **Why:** Users can see which fields are normalized and by how much.

### RunnerProgressTests.test_evaluation_workers_report_prediction_denormalization

- **Test ID:** RPR17
- **Given:** Training and test workers with scales 2 and 4.
- **When:** Start each worker with the training operation stubbed.
- **Expect:** The stage reports restoration of validation or test predictions.
- **Why:** Users can identify the units used for relative L2.

### RunnerProgressTests.test_disabled_normalization_does_not_report_scaling

- **Test ID:** RPR18
- **Given:** Workers with no normalization scale.
- **When:** Start pretraining, training and test stages.
- **Expect:** No scaling or restoration message appears.
- **Why:** Logs must not claim that disabled scaling is applied.

### RunnerProgressTests.test_missing_preparation_reports_generation

- **Test ID:** RPR01
- **Given:** A missing data preparation and four generation workers.
- **When:** Load the selected case.
- **Expect:** The message names the problem, fold, destination and worker count.
- **Why:** Data generation can take a long time and should be visible.

### RunnerProgressTests.test_existing_preparation_reports_loading

- **Test ID:** RPR02
- **Given:** An existing preparation directory.
- **When:** Load the selected case.
- **Expect:** The message reports the saved preparation path.
- **Why:** Loading existing data should be distinguishable from generation.

### RunnerProgressTests.test_nonzero_distributed_rank_does_not_repeat_message

- **Test ID:** RPR03
- **Given:** A distributed worker with local rank three.
- **When:** Report a stage.
- **Expect:** No progress message is printed.
- **Why:** Workers should not duplicate the same event on every GPU.

### RunnerProgressTests.test_resume_reports_selected_training_checkpoint

- **Test ID:** RPR04
- **Given:** A local joint-training checkpoint.
- **When:** Resume the selected run.
- **Expect:** The log names its problem, fold, model and checkpoint.
- **Why:** The user can verify which weights are restored.

### RunnerProgressTests.test_loss_plot_reports_output_path

- **Test ID:** RPR05
- **Given:** A selected model run and training metrics.
- **When:** Generate the loss figure.
- **Expect:** The log includes the model context and image path.
- **Why:** Users need to know when and where curves are saved.

### RunnerProgressTests.test_training_and_test_stages_are_announced

- **Test ID:** RPR06
- **Given:** A joint run without transport pretraining.
- **When:** Execute training and testing.
- **Expect:** Messages announce training and evaluation in order and identify the test checkpoint.
- **Why:** Evaluation must be distinguishable from training.

### RunnerProgressTests.test_pretrained_weights_report_their_checkpoint

- **Test ID:** RPR07
- **Given:** A pretrained LSNO checkpoint.
- **When:** Load it for joint training.
- **Expect:** The log names the problem, fold, model and checkpoint.
- **Why:** Users can identify the initialization used for the model.

### RunnerProgressTests.test_plotting_reports_the_loaded_model_checkpoint

- **Test ID:** RPR08
- **Given:** A selected checkpoint and a model for plotting.
- **When:** Restore the weights for a prediction figure.
- **Expect:** The log identifies the problem, fold, model and checkpoint path.
- **Why:** A plotted prediction should be traceable to its weights.

## test_comparison_runner.py

### ComparisonRunnerTests.test_each_fold_is_compared_after_all_its_models_finish

- **Test ID:** CR34
- **Given:** Two folds and three configured models.
- **When:** Record training and comparison events for one problem.
- **Expect:** Each fold trains all three models, then saves its own comparison before the next fold begins.
- **Why:** Comparisons need every configured model and the correct fold's test data.

### ComparisonRunnerTests.test_saved_model_comparison_includes_signed_error_panels

- **Test ID:** CR33
- **Given:** Completed models and the same numerical test trajectory.
- **When:** Create a saved-model comparison.
- **Expect:** Each model's error panel shows prediction minus numerical data.
- **Why:** Model errors must be visible in comparisons with their sign preserved.

### LossSeriesTests.test_plot_saved_run_rejects_an_alias_to_another_fold

- **Test ID:** CR32
- **Given:** A fold-zero path links to a fold-one model run.
- **When:** Request saved-run plots through that alias.
- **Expect:** A ValueError occurs before data or checkpoints are loaded.
- **Why:** Plotting must use the selected fold's model.

### LossSeriesTests.test_saved_comparisons_reject_run_link_to_another_problem

- **Test ID:** CR31
- **Given:** A problem's runs directory links to another problem's completed run.
- **When:** Discover saved models for the first problem.
- **Expect:** A ValueError reports the mismatched data path.
- **Why:** A comparison must not use an unrelated problem's checkpoint.

### ComparisonRunnerTests.test_each_model_saves_train_and_validation_gifs

- **Test ID:** CR25
- **Given:** Two predicted frames for a train and validation record for each model.
- **When:** Finish the model comparison.
- **Expect:** Each record has a two-frame GIF.
- **Why:** Predictions must be inspectable over the complete rollout.

### ComparisonRunnerTests.test_saved_comparison_discovers_completed_models

- **Test ID:** CR26
- **Given:** Completed LSNO, SNO and FNO runs for one problem and fold.
- **When:** Compare saved models.
- **Expect:** All three best checkpoints appear in one test comparison.
- **Why:** Models can be compared without training them again.

### LossSeriesTests.test_gif_animates_prediction_and_signed_error

- **Test ID:** CR27
- **Given:** Two distinct numerical frames and model predictions.
- **When:** Render the forecast animation.
- **Expect:** Every frame shows its reference, prediction and signed difference.
- **Why:** An animation must show the correct fields at each forecast step.

### LossSeriesTests.test_saved_comparisons_separate_folds_and_histories

- **Test ID:** CR28
- **Given:** Completed runs with different folds and history lengths, plus an active run.
- **When:** Compare saved models.
- **Expect:** Compatible runs are grouped, while the active run is omitted.
- **Why:** Each comparison must use a common test trajectory and forecast origin.

### LossSeriesTests.test_plot_comparison_command_uses_problem_directory

- **Test ID:** CR29
- **Given:** A problem directory and a CPU plotting option.
- **When:** Invoke the saved-model comparison command.
- **Expect:** The plotting function receives the selected path and device.
- **Why:** The command must compare the requested problem without training.

### LossSeriesTests.test_failed_gif_save_preserves_existing_file

- **Test ID:** CR30
- **Given:** An existing GIF and a writer that fails during rendering.
- **When:** Attempt to save a replacement.
- **Expect:** The error propagates and the original file remains unchanged.
- **Why:** Failed rendering must not damage a previous result.

### LossSeriesTests.test_plot_saved_run_checks_preparation_before_loading_data

- **Test ID:** CR24
- **Given:** A run whose saved preparation cannot be verified.
- **When:** Request its saved plots.
- **Expect:** Verification fails before loading or generating data.
- **Why:** Plotting must not silently recreate a missing dataset.

### ComparisonRunnerTests.test_each_model_saves_a_loss_plot

- **Test ID:** CR17
- **Given:** Completed LSNO, SNO and FNO runs with epoch metrics.
- **When:** Finish the comparison.
- **Expect:** Each model saves `plots/loss.png`.
- **Why:** The learning curves must be available for every model.

### ComparisonRunnerTests.test_saved_run_plots_without_training

- **Test ID:** CR18
- **Given:** A completed LSNO run with metrics and a best checkpoint.
- **When:** Regenerate its plots on CPU.
- **Expect:** Loss and validation PNGs exist without launching training.
- **Why:** Saved models must remain inspectable without retraining.

### ComparisonRunnerTests.test_inspection_images_include_prediction_errors

- **Test ID:** CR19
- **Given:** An LSNO checkpoint and train and validation trajectories.
- **When:** Create inspection plots.
- **Expect:** Every figure requests prediction error panels.
- **Why:** Prediction differences must be visible alongside the fields.

### LossSeriesTests.test_resumed_epoch_replaces_previous_metrics

- **Test ID:** CR20
- **Given:** A resumed log repeats an epoch from an earlier log.
- **When:** Read the metric series.
- **Expect:** The repeated epoch uses the resumed values.
- **Why:** Curves must not show stale measurements for a restarted epoch.

### LossSeriesTests.test_plots_are_created_before_test_evaluation

- **Test ID:** CR21
- **Given:** Training has finished and inspection plots are requested.
- **When:** Run the model stages.
- **Expect:** Both plots are created before test evaluation.
- **Why:** Plots remain available if later evaluation fails.

### LossSeriesTests.test_plot_saved_run_rejects_a_locked_run

- **Test ID:** CR22
- **Given:** Another coordinator holds a model run's lock.
- **When:** Request its saved plots.
- **Expect:** A RuntimeError identifies the active coordinator.
- **Why:** Concurrent processes must not publish conflicting figures and metadata.

### LossSeriesTests.test_plot_command_uses_requested_run_and_device

- **Test ID:** CR23
- **Given:** A run path, two trajectories per role and CPU plotting.
- **When:** Invoke the plot command.
- **Expect:** The plotting function receives those values.
- **Why:** The command must honor the selected run and resources.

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

### ComparisonRunnerTests.test_comparison_uses_each_models_best_validation_checkpoint

This test aims to verify that the final image uses each model's best validation checkpoint.

- **Test ID:** CR02
- **Given:** Completed LSNO, SNO and FNO runs with best and last checkpoints.
- **When:** Read the saved fold comparison provenance.
- **Expect:** Every model's recorded checkpoint is its best-epoch file.
- **Why:** Test results must not select checkpoints using test data or the final epoch.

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

### ComparisonRunnerTests.test_resume_accepts_equivalent_older_plan_without_retraining

This test aims to verify that resume accepts an equivalent older plan.

- **Test ID:** CR16
- **Given:** Completed model checkpoints and a saved plan with the earlier model section.
- **When:** Resume the unchanged campaign with the new configuration layout.
- **Expect:** The existing checkpoints are reused without starting training.
- **Why:** Reorganizing settings should not discard completed work.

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

## test_comparison_config.py

### ComparisonConfigTests.test_no_case_needs_to_be_selected

This test aims to verify that a comparison configuration can omit a selected case.

- **Test ID:** CC28
- **Given:** Valid cases and run settings with no case field.
- **When:** Load the comparison settings.
- **Expect:** The resolved run has no selected case.
- **Why:** The runner can compare every configured problem without a default problem.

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
- **Given:** An experiment selecting fold three in data.folds.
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
- **Expect:** A TypeError identifies data.folds.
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
- **Expect:** A ValueError identifies data.folds.
- **Why:** A comparison needs a saved train, validation and test split.

### ComparisonConfigTests.test_root_derives_case_path_from_case_name

This test aims to verify that a shared root defines each preparation directory.

- **Test ID:** CC21
- **Given:** A data root named results and a case named diffusion without a path.
- **When:** Load the comparison configuration.
- **Expect:** The preparation path resolves to results/diffusion beside the JSON file.
- **Why:** Users should specify one root instead of repeating a path for every case.

### ComparisonConfigTests.test_root_cannot_be_combined_with_case_path

This test aims to verify that shared and individual paths cannot conflict.

- **Test ID:** CC22
- **Given:** A data root and an explicit path on a case.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the conflicting path settings.
- **Why:** The preparation location must have one clear source.

### ComparisonConfigTests.test_root_rejects_case_names_that_escape_the_root

This test aims to verify that case names cannot escape a shared root.

- **Test ID:** CC23
- **Given:** A root named results and a case named ../escape.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies case.name.
- **Why:** A case must not write its data outside the requested root.

### ComparisonConfigTests.test_resolved_root_settings_can_be_loaded_as_a_single_run

This test aims to verify that resolved case paths remain usable by model workers.

- **Test ID:** CC24
- **Given:** An experiment whose case path is derived from a shared root.
- **When:** Save the resolved experiment and load it as a single model run.
- **Expect:** The saved and reloaded preparation paths are equal.
- **Why:** Training workers must use the same directory as the comparison coordinator.

### ComparisonConfigTests.test_loading_shared_root_does_not_create_directories

This test aims to verify that resolving the shared root does not create it.

- **Test ID:** CC25
- **Given:** A shared root whose directory does not exist.
- **When:** Load the comparison configuration.
- **Expect:** The directory is still absent.
- **Why:** Inspecting settings should not start preparing an experiment.

### ComparisonConfigTests.test_root_rejects_a_case_symlink_leading_outside_it

This test aims to verify that a case directory cannot resolve outside the shared root.

- **Test ID:** CC26
- **Given:** A case directory symlink that points outside the configured root.
- **When:** Load the comparison configuration.
- **Expect:** A ValueError identifies the case as outside data.root.
- **Why:** A shared root must contain the actual preparation directories.

### ComparisonConfigTests.test_shared_root_must_be_a_nonblank_string

This test aims to verify that the shared root names a directory explicitly.

- **Test ID:** CC27
- **Given:** Empty, whitespace, null and numeric root values.
- **When:** Load each comparison configuration.
- **Expect:** A ValueError identifies data.root for each value.
- **Why:** An invalid root must not silently select the working directory.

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

### CheckpointScopeTests.test_saved_run_alias_must_match_configured_run_name

- **Test ID:** RU51
- **Given:** A run directory is an alias to another fold's directory.
- **When:** Check it against the linked run's configuration.
- **Expect:** A ValueError reports the directory mismatch.
- **Why:** Links must not hide a checkpoint's model and fold identity.

### CheckpointScopeTests.test_fresh_training_does_not_load_local_checkpoint

- **Test ID:** RU40
- **Given:** The selected run has a joint checkpoint.
- **When:** Start a fresh fit.
- **Expect:** Lightning receives no checkpoint path.
- **Why:** A fresh run must not silently reuse weights.

### CheckpointScopeTests.test_resume_does_not_search_other_problem_for_checkpoint

- **Test ID:** RU41
- **Given:** Only a different problem has a checkpoint.
- **When:** Resume the selected run.
- **Expect:** Lightning receives no checkpoint path.
- **Why:** A missing local checkpoint must not trigger a search elsewhere.

### CheckpointScopeTests.test_resume_loads_only_current_run_checkpoint

- **Test ID:** RU42
- **Given:** Both the selected run and another problem have checkpoints.
- **When:** Resume the selected run.
- **Expect:** Lightning receives the selected run's checkpoint.
- **Why:** Checkpoints belong to their problem, model and fold.

### CheckpointScopeTests.test_resume_rejects_checkpoint_linked_to_another_run

- **Test ID:** RU43
- **Given:** The selected run's last checkpoint links to another problem.
- **When:** Resume joint training.
- **Expect:** A ValueError stops the load.
- **Why:** A local-looking link must not select another run's weights.

### CheckpointScopeTests.test_resume_accepts_checkpoint_link_within_current_stage

- **Test ID:** RU44
- **Given:** The last checkpoint links to a file in the same checkpoint directory.
- **When:** Resume joint training.
- **Expect:** Lightning receives the local link.
- **Why:** Local links can identify the selected run's own weights.

### CheckpointScopeTests.test_best_checkpoint_rejects_link_to_another_run

- **Test ID:** RU45
- **Given:** A best checkpoint links to a different problem's checkpoint.
- **When:** Select it for evaluation.
- **Expect:** A ValueError stops the load.
- **Why:** Evaluation must use the selected run's weights.

### CheckpointScopeTests.test_pretraining_rejects_link_to_another_run

- **Test ID:** RU46
- **Given:** A transport checkpoint links to a different problem.
- **When:** Load it for joint training.
- **Expect:** A ValueError occurs before reading weights.
- **Why:** Pretraining weights must come from the same run.

### CheckpointScopeTests.test_saved_run_directory_must_match_configuration

- **Test ID:** RU47
- **Given:** A problem A configuration and a problem B run directory.
- **When:** Check the saved run directory.
- **Expect:** A ValueError identifies the configured directory.
- **Why:** A copied configuration must not redirect a worker to another run.

### CheckpointScopeTests.test_pretraining_resume_does_not_load_joint_checkpoint

- **Test ID:** RU48
- **Given:** A joint checkpoint exists but a pretraining checkpoint does not.
- **When:** Resume transport pretraining.
- **Expect:** Lightning receives no checkpoint path.
- **Why:** The two stages have different weights and optimizer states.

### CheckpointScopeTests.test_prediction_rejects_checkpoint_from_another_run

- **Test ID:** RU49
- **Given:** A problem A run and a checkpoint path from problem B.
- **When:** Load a prediction model.
- **Expect:** A ValueError occurs before reading weights.
- **Why:** Prediction plots must use the selected model's checkpoint.

### CheckpointScopeTests.test_pretraining_rejects_linked_stage_from_another_run

- **Test ID:** RU50
- **Given:** The pretraining directory links to another problem's stage.
- **When:** Load the pretrained transport.
- **Expect:** A ValueError occurs before reading weights.
- **Why:** The stage itself must stay in the selected run directory.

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
- **Expect:** Epoch, optimizer, scheduler, batch and clipping settings are present.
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

### ExperimentConfigTests.test_resolved_data_loads_through_existing_loader

This test aims to verify that resolved data settings load a saved fold.

- **Test ID:** EC25
- **Given:** Six small generated trajectories and three disjoint folds.
- **When:** Write the resolved data and rollout sections and load diffusion.
- **Expect:** The training role contains two trajectories with 50 frames.
- **Why:** The future runner must be able to pass these settings to the data API.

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

## test_pretraining.py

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

### WindowTests.test_nondivisible_windows_are_rejected

This test aims to verify that distributed pretraining rejects a nondivisible window count.

- **Test ID:** PT06
- **Given:** Six train windows and four ranks.
- **When:** Set up the pretraining data module.
- **Expect:** A ValueError identifies six windows and world size four.
- **Why:** Padding the sampler would repeat a training pair.

### WindowTests.test_overlapping_groups_are_rejected

This test aims to verify that pretraining rejects a train group shared with validation.

- **Test ID:** PT07
- **Given:** A validation record declared in a training scientific group.
- **When:** Set up pretraining data.
- **Expect:** A ValueError identifies the overlapping groups.
- **Why:** A held-out fragment of a training trajectory is data leakage.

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
- **Given:** Identical LSNO models and all training windows in the same seeded order.
- **When:** Run one teacher-forced pretraining epoch in each implementation.
- **Expect:** Corresponding warp parameters agree within float32 tolerance.
- **Why:** The reference defines the transport-stage objective and Adam update.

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

### BatchTests.test_nondivisible_role_is_rejected_for_distributed_training

This test aims to verify that make_loaders rejects a role not divisible by its rank count.

- **Test ID:** BT12
- **Given:** Eight train, four validation and five test trajectories on two ranks.
- **When:** Build the distributed loaders.
- **Expect:** A ValueError identifies the test count and world size.
- **Why:** The distributed sampler would otherwise repeat a held-out trajectory.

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
- **Given:** 1,280 independent groups and the example's group-fold configuration.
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

This test aims to verify that load_case saves a missing generated preparation.

- **Test ID:** DT01
- **Given:** A diffusion case pointing to a missing relative directory.
- **When:** Load the case.
- **Expect:** Datum's preparation manifest, split and fold CSVs exist at that path.
- **Why:** Later experiments must replay the saved data and assignments.

### DataTests.test_configured_workers_reach_datum

This test aims to verify that load_case passes the generation worker count to Datum.

- **Test ID:** DT02
- **Given:** A missing six-trajectory case configured with two generation workers.
- **When:** Load it while observing calls to Datum preparation.
- **Expect:** Preparation receives workers=2 and saves the case.
- **Why:** Users need direct control of generation parallelism.

### DataTests.test_existing_case_is_reused

This test aims to verify that load_case reuses a matching saved preparation.

- **Test ID:** DT03
- **Given:** A completed case and a configuration changing only worker count.
- **When:** Load it again with generation replaced by a deliberately failing dependency.
- **Expect:** Loading succeeds without invoking generation.
- **Why:** Execution worker counts must not cause scientific data to be regenerated.

### DataTests.test_saved_roles_are_disjoint

This test aims to verify that load_case returns disjoint saved scientific groups.

- **Test ID:** DT04
- **Given:** Six independent trajectories split into three group folds.
- **When:** Load fold zero.
- **Expect:** Train, validation and test group sets are pairwise disjoint and each contains two groups.
- **Why:** No trajectory group may leak between training and evaluation roles.

### DataTests.test_returned_ids_match_saved_fold

This test aims to verify that load_case returns the authoritative saved memberships.

- **Test ID:** DT05
- **Given:** A prepared three-fold case and requested fold one.
- **When:** Compare each returned role to Datum's loaded split CSV.
- **Expect:** Each role's record and group IDs match the saved order exactly.
- **Why:** Loading must not reshuffle or recreate saved assignments.

### DataTests.test_trajectories_match_datum_values_and_channel_layout

This test aims to verify that load_case converts each trajectory into time-x-y-channel order.

- **Test ID:** DT06
- **Given:** Independently generated Datum diffusion records keyed by record ID.
- **When:** Compare each role's trajectory to its original record.
- **Expect:** Every returned float32 tensor equals its matching field after moving channel last.
- **Why:** Temporal or channel transposition errors would train on incorrect physical values.

### DataTests.test_times_match_datum

This test aims to verify that load_case returns the physical observation times.

- **Test ID:** DT07
- **Given:** Three diffusion frames saved at 0.1 time-unit intervals.
- **When:** Load the case.
- **Expect:** The returned times are [0, 0.1, 0.2] as float64.
- **Why:** A frame index alone is not a physical time.

### DataTests.test_reuse_rejects_changed_source

This test aims to verify that load_case rejects a saved case requested with a different source.

- **Test ID:** DT08
- **Given:** A saved case generated with seed 31 and a new request with seed 32.
- **When:** Load the same destination.
- **Expect:** ValueError identifies the differing source configuration.
- **Why:** A reused path must not silently serve trajectories from another experiment.

### DataTests.test_reuse_rejects_changed_split

This test aims to verify that load_case rejects a saved case requested with a different split.

- **Test ID:** DT09
- **Given:** A saved case split with seed 43 and a new request with seed 44.
- **When:** Load the same destination.
- **Expect:** ValueError identifies the differing split configuration.
- **Why:** A request must not silently select an older fold assignment.

### DataTests.test_invalid_fold_fails_before_generation

This test aims to verify that load_case rejects a fold outside the configured range.

- **Test ID:** DT10
- **Given:** Three configured folds and requested fold three.
- **When:** Load the missing case with generation replaced by a deliberately failing dependency.
- **Expect:** ValueError identifies the fold count and generation is not invoked.
- **Why:** Invalid fold settings should not trigger expensive simulations.

### DataTests.test_invalid_generation_worker_count_is_rejected

This test aims to verify that load_case requires positive integer generation workers.

- **Test ID:** DT11
- **Given:** Generation worker counts zero, negative, True or 1.5.
- **When:** Load the case.
- **Expect:** Each invalid worker count raises an error identifying workers.
- **Why:** Generation process counts must not be inferred or silently coerced.

### DataTests.test_selects_named_case

This test aims to verify that load_case selects only the requested case.

- **Test ID:** DT12
- **Given:** Two cases with different names, paths and generation seeds.
- **When:** Load the second case.
- **Expect:** The second preparation is created and the first path remains absent.
- **Why:** Selecting one problem must not generate unrelated problems.

### DataTests.test_duplicate_cases_are_rejected

This test aims to verify that load_case rejects duplicate case names.

- **Test ID:** DT13
- **Given:** Two case entries both named diffusion.
- **When:** Load diffusion.
- **Expect:** ValueError requires unique case names.
- **Why:** Case selection must have only one meaning.

### DataTests.test_duplicate_json_keys_are_rejected

This test aims to verify that load_case rejects duplicate keys in JSON.

- **Test ID:** DT14
- **Given:** A JSON object declaring workers twice with different values.
- **When:** Load a case.
- **Expect:** ValueError names the duplicate workers key.
- **Why:** Silently choosing a value would make the experiment configuration ambiguous.

### DataTests.test_missing_field_is_rejected

This test aims to verify that load_case rejects a field absent from the saved records.

- **Test ID:** DT15
- **Given:** A generated diffusion case requesting the nonexistent field pressure.
- **When:** Load the case.
- **Expect:** ValueError identifies the missing field and record.
- **Why:** The adapter must not silently select a different physical variable.

### DataTests.test_repeated_holdout_uses_saved_roles

This test aims to verify that load_case supports saved repeated holdout folds.

- **Test ID:** DT16
- **Given:** Six trajectories with one validation group, one test group and two repeats.
- **When:** Load repeat one.
- **Expect:** The saved roles contain four train, one validation and one test trajectory.
- **Why:** Both Datum split policies must preserve their whole-group assignments.

### DataTests.test_source_identity_is_preserved

This test aims to verify that load_case retains each trajectory's source ID.

- **Test ID:** DT17
- **Given:** Six generated records with source_id diffusion-test.
- **When:** Load the saved roles.
- **Expect:** Every returned trajectory has source ID diffusion-test.
- **Why:** Source provenance must remain associated with its trajectory.

### DataTests.test_related_records_remain_in_one_role

This test aims to verify that load_case keeps records with shared groups together.

- **Test ID:** DT18
- **Given:** Six generated records arranged as three groups of two related records.
- **When:** Save and load a three-fold case.
- **Expect:** Each group's two records appear in the same role.
- **Why:** Related trajectory fragments must not leak between training and evaluation.

### DataTests.test_multiple_channels_keep_their_order

This test aims to verify that load_case retains multiple physical channels in order.

- **Test ID:** DT19
- **Given:** Wave records with displacement followed by velocity.
- **When:** Compare the returned train tensors with independently generated fields.
- **Expect:** Each time-x-y-channel tensor matches the two original channels in order.
- **Why:** Swapping displacement and velocity would change the training problem.

### DataTests.test_same_seed_creates_same_saved_roles

This test aims to verify that load_case creates the same split from the same seed.

- **Test ID:** DT20
- **Given:** Two new destinations with identical source and split configurations.
- **When:** Generate and load both cases.
- **Expect:** Each role contains the same record IDs in the same order.
- **Why:** Repeating a seeded setup must not change its initial fold assignment.

### DataTests.test_rollout_keeps_selected_initial_frames

This test aims to verify that load_case selects the first configured frames.

- **Test ID:** DT22
- **Given:** Five generated diffusion frames and a four-frame rollout interval.
- **When:** Compare the saved train trajectories with their original records.
- **Expect:** Each train trajectory contains exactly its first four frames in order.
- **Why:** Full-protocol training starts at the beginning of each trajectory.

### DataTests.test_rollout_context_and_targets_use_consecutive_frames

This test aims to verify that load_case exposes the configured forecast boundary.

- **Test ID:** DT23
- **Given:** Four selected frames and a two-frame history.
- **When:** Slice train trajectories using the returned history length.
- **Expect:** Context holds frames zero and one, and targets hold frames two and three.
- **Why:** Full rollout must forecast immediately after its context without skipping frames.

### DataTests.test_rollout_truncates_times

This test aims to verify that load_case returns times for the selected frames.

- **Test ID:** DT24
- **Given:** Five frames at 0.1 time-unit intervals and a three-frame interval.
- **When:** Load the case.
- **Expect:** Its times are 0, 0.1 and 0.2.
- **Why:** Frame coordinates must describe exactly the returned trajectory values.

### DataTests.test_full_fifty_frame_rollout_uses_ten_frame_context

This test aims to verify that load_case prepares a fifty-frame full rollout.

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

This test aims to verify that load_case rejects a forecast interval longer than its data.

- **Test ID:** DT25
- **Given:** Three generated frames and a request for four selected frames.
- **When:** Load the case.
- **Expect:** A ValueError identifies the requested and available frame counts.
- **Why:** Silently shortening a forecast changes the experiment.

### DataTests.test_rollout_rejects_history_without_targets_before_generation

This test aims to verify that load_case rejects a history occupying the full interval.

- **Test ID:** DT26
- **Given:** A three-frame interval with three context frames.
- **When:** Load a case while generation is replaced by a deliberately failing dependency.
- **Expect:** A ValueError identifies rollout.history before generation is called.
- **Why:** A forecast needs at least one target and invalid settings should not run simulations.

### DataTests.test_rollout_rejects_invalid_history

This test aims to verify that load_case requires a positive integer history.

- **Test ID:** DT27
- **Given:** History settings zero, negative, a boolean and a fractional value.
- **When:** Load the case with each setting.
- **Expect:** Each raises an error identifying rollout.history.
- **Why:** Context length cannot be fractional, negative or empty.

### DataTests.test_rollout_rejects_invalid_frame_count

This test aims to verify that load_case requires at least two integer frames.

- **Test ID:** DT28
- **Given:** Frame counts zero, one, a boolean and a fractional value.
- **When:** Load the case with each setting.
- **Expect:** Each raises an error identifying rollout.frames.
- **Why:** A forecast needs at least one context frame and one target frame.

### DataTests.test_different_frame_times_are_rejected

This test aims to verify that load_case rejects trajectories with different times.

- **Test ID:** DT21
- **Given:** One generated record whose frame times differ from the other records.
- **When:** Save and load those records as a case.
- **Expect:** ValueError identifies the mismatched time coordinates.
- **Why:** A common time index must represent the same physical time in a batch.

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

- **When:** Evaluate the validation batch.

- **Expect:** The reported relative L2 is sqrt(68)/8.

- **Why:** Separate channel scales otherwise change the combined relative error.

### TrainingNormalizationTests.test_test_relative_error_uses_physical_units

This test aims to verify that test relative L2 uses physical fields.

- **Test ID:** TN04

- **Given:** Physical prediction (two, zero), target (zero, eight) and scales two and four.

- **When:** Evaluate the test batch.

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
