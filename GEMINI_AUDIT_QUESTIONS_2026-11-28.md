# Gemini audit questions and evidence checklist

Prepared November 28, 2026, Eastern time. This consolidates all seven open-question groups in Gemini's audit at private source commit `03700be7c4a53c92bd29ec73b506b22d9aa6c744`, with corrections from the source review.

Answer from the actual saved runs, configs, source, and predictions. For each item, record the answer, supporting file or log, code version when available, and any remaining uncertainty. The 2,500-file model's reported settings are starting points to verify. This checklist gathers evidence for deciding which corrections, rescoring, or downstream refits are needed.

## 1. Exact current features, preprocessing, and transaction tokens — Gemini OQ-01

Primary evidence owner — work-laptop or pod Copilot.

- [ ] What are the exact 64 predictor names, in their actual model order?
- [ ] Which are numeric, categorical, calendar, missingness, and engineered inputs? What source fields and formulas produce them?
- [ ] Which fields remain individual transaction-stage tokens, and how are the others grouped? Verify the reported three summary tokens plus seven field representations. Identify the actual priority fields and group indices.
- [ ] What is the complete path from the raw fields through tokenization, transaction attention, summary concatenation, history attention, re-read, and fraud head? Record the tensor widths and the exported embedding width.
- [ ] Which preprocessing artifacts, categorical vocabularies, numeric bins/scalers, and missing-value rules does this checkpoint use? On which files and dates were those artifacts fitted?
- [ ] Is month among the current inputs? Was it active, held constant, removed, or remapped in each reported training/scoring run?
- [ ] Are target-row fields such as `processor_reason_xcd`, `predecline`, `falcondecline`, `transaction_advice_xcd`, or `card_inactv_dt` present? For each field actually used, establish when its value becomes available relative to the prediction.
- [ ] Are the corresponding historical-row fields treated differently from target-row fields? What exact masks or exclusions apply?
- [ ] What are the native account key, transaction key, label mapping, timestamp dtype, units, precision, timezone, and unknown-category handling?

Source clarification — `processor_reason_xcd` is absent from the original 23-predictor CSV. Its inclusion in the current native model needs the actual 64-field list.

## 2. Actual training recipe and re-read adapter — Gemini OQ-02

Primary evidence owner — pod Copilot.

- [ ] Locate the exact checkpoint, resolved config, model source, predictor definition, training log, and run record for the frozen 2,500-file model.
- [ ] Verify the files actually consumed, number of rows and supervised targets when recorded, completed passes, optimizer updates, and resume events. The owner reported three complete passes, all accounts, and no downsampling.
- [ ] Record the actual history parameter and its meaning. Does it count earlier rows, distinct earlier seconds, or another unit? What row cap and padding rules apply?
- [ ] Record optimizer, initial/peak/final learning rate, scheduler, warmup, cooldown, early stopping, validation cadence, checkpoint-selection rule, dropout, weight decay, precision, clipping, and any EMA.
- [ ] Record physical batch size, accumulation, and the unit the batch counts, such as chunks, windows, rows, or targets. Establish the effective optimizer update size.
- [ ] What exact formula applies amount power 0.15? Does it weight every target or fraud targets only? What clipping and normalization are used?
- [ ] What class weights, target-loss masks, decline/advice handling, and account/transaction sampling were actually applied?
- [ ] Identify the separate re-read/memory run and its starting checkpoint. Which layers were frozen, which were trainable, and which parameters actually received updates?
- [ ] Which adapter design ran, after which history blocks, with what memory depth, time units, and tie policy? Verify the actual value rather than inferring it from a library default.
- [ ] Record the re-read run's optimizer, learning-rate trace, data, steps, validation, selected checkpoint, and scoring outputs.

Evidence clarification — a constant final learning rate and a benefit from cooldown remain hypotheses until the actual learning-rate trace and comparison are available.

## 3. Exact scores and the roughly 947,000 versus 952,905-row benchmark — Gemini OQ-03

Primary evidence owner — pod Copilot, with comparator metadata from the relevant model owner when needed.

- [ ] Locate the saved predictions and metrics for actual model 15298, PFM/TFM, the frozen FT model, the FT model with the re-read adapter, and the downstream runs already completed.
- [ ] Link every prediction file to its checkpoint, model version, scoring script, resolved options, input files, scoring date, and recorded device.
- [ ] What does the reported roughly 947,000-row population contain? How does it overlap the older Test 2 benchmark reported as 952,905 unique transactions and 1,418 frauds?
- [ ] For each score file and the benchmark, record total rows, unique transaction identities, accounts, frauds, fraud amount, date range, target eligibility, and missing or non-finite scores.
- [ ] Count duplicate keys separately for equal scores and conflicting scores. Record any conflicts in labels, account identity, or amount before resolving the join.
- [ ] Report per-model coverage, the exact common eligible population, and which rows each comparison excludes.
- [ ] Using the existing predictions, calculate UDR, VDR, false alerts per caught fraud, AP, and AUROC for every model on the same eligible population.
- [ ] What alert budget, floor/ceil rounding, and boundary-tie policy produced the original reported numbers? Report the exact alert and caught-fraud counts. If policies differ, show their effect.
- [ ] Report paired differences with uncertainty that respects account dependencies. Record the method, interval level, number of draws, and number of usable draws.
- [ ] Which dates and populations produced the reported re-read lift and the lead over 15298? Identify whether those were the same checkpoint and cohort.
- [ ] Establish historical scoring device and runtime from the run logs or receipts. A present-day GPU status check describes the current session.

Evaluation clarification — deterministic tie ordering and proportional expected tie credit are different evaluation conventions. Establish the applicable operating rule and its sensitivity before consolidating tables.

## 4. The roughly 12-million-target out-of-time result — Gemini OQ-04

Primary evidence owner — pod Copilot.

- [ ] Locate the exact model/checkpoint, scorer, command, benchmark definition, input target files, and available history files for that run.
- [ ] What metric was the reported score of roughly 40, at which alert budget, on which eligible targets?
- [ ] What were the benchmark's date range, account count, fraud count, label maturity, and comparator coverage?
- [ ] Where did the target rows and earlier same-account history live? Were they co-located within the files the scorer consumed, or supplied through a separate history source?
- [ ] Trace which rows the actual builder supplied to each target. Report history-depth distributions for real targets, including the fraction with zero history and relevant quantiles.
- [ ] Distinguish available raw history, history admitted by the eligibility/time rule, and history remaining after the model's cap.
- [ ] How were rows from the same second handled? How did the builder preserve the actual H120 semantics and prevent cross-account or future-row access?
- [ ] How many targets failed identity joins, timestamp parsing, feature construction, or vocabulary mapping? Report unknown-code rates by field where available.
- [ ] Did eligibility, decline/advice filters, currency conventions, label definition, or score scale differ from the smaller benchmark?
- [ ] If history was omitted, identify the smallest scoring correction and the saved checkpoint that can be rescored. Estimate the affected population from evidence.

Diagnosis clarification — the research builder's per-file grouping is verified. Whether it caused this native score drop remains unresolved. A file containing only June rows can still provide earlier June history. A proposal to prepend 120 rows must be reconciled with a builder that counts distinct earlier seconds.

## 5. The downstream offset and comparator training overlap — Gemini OQ-05

Primary evidence owner — pod Copilot, with Xinyu or the comparator model owner supplying unavailable model metadata.

- [ ] Which exact downstream script, config, arm, package revision, and command produced the reported degradation?
- [ ] Which checkpoint supplied FT scores and vectors? Which exact 15298 and PFM/STE versions supplied comparator inputs?
- [ ] Which files, dates, accounts, and targets fitted the downstream model, selected its hyperparameters, and evaluated its final performance?
- [ ] Did downstream fitting overlap the encoder's training, the comparator's training, or downstream evaluation? Check actual selections for each model separately.
- [ ] Establish whether files 4001–4010 were unseen by each participating model. Treat files 8278–8300 as a proposed allocation until their availability, time role, prior use, and overlap are verified.
- [ ] What score representation was passed for each model, such as probability, raw log-odds margin, or a scaled score? Obtain the producer's definition and summary values.
- [ ] What exactly supplied XGBoost's starting margin on both fitting and evaluation rows? Was the incumbent score also included among the tree input columns?
- [ ] Record every input column by arm, including incumbent features, FT score, FT vector, and any PFM columns.
- [ ] Did feature selection, score-scale inference, categorical transforms, dimensionality reduction, or any other fitted preprocessing use evaluation labels or evaluation distributions?
- [ ] Did any feature or embedding join multiply transactions? Record join cardinality, missing rows, duplicates, and the handling of conflicting records.
- [ ] Record tree parameters, training weights, validation split, early stopping, and chosen iteration.
- [ ] For arms already run, report standalone scores and combinations on matched eligible targets with the same metric policy.
- [ ] Is the claimed embedding gain measured against a matched score-only control using the same raw/model-ready features and fitting procedure?
- [ ] Does the export reproduce the correct target's fraud score through the saved head, with the actual embedding width and padding layout?

Diagnosis clarification — Gemini's offset probe used a simplified tree loop. It illustrates a possible failure mechanism. Establish the native cause from the actual XGBoost run. The published Program source already includes `two_weights`, `flipped`, `joined`, and `offset_open`.

## 6. Evaluation eligibility and the status of FINAL — Gemini OQ-06

Primary evidence owners — Copilot for existing implementation and run evidence, Waqas or the responsible stakeholder for any genuinely unresolved business decision.

- [ ] What population does the business comparison intend to score, and at what decision time?
- [ ] Which target rules apply to predeclines, advice rows, segment exclusions, and other eligibility flags? Which of those rows remain available as history?
- [ ] Are those rules already specified in an authoritative benchmark or prior owner decision? Apply that definition when it exists.
- [ ] If the business population remains unresolved, should the primary result use benchmark-eligible targets, all June targets, or a specified primary and secondary view?
- [ ] How does the target definition change the alert budget, fraud denominator, fraud amount denominator, and available history?
- [ ] What is the current role of files 8260–8277? Have they been scored, inspected, used for model selection, or otherwise queried in the native environment?
- [ ] Are any accounts or target identities shared with other selection or benchmark populations?
- [ ] If FINAL has already influenced decisions, identify an appropriate confirmation population and its role before describing a result as a fresh final evaluation.

Status clarification — a historical plan calling a split untouched cannot establish that it remains untouched today.

## 7. Current code, folders, and unpushed changes — Gemini OQ-07

Primary evidence owners — work-laptop/pod Copilot for native copies, Claude for its own uncommitted work, Gemini for its local audit workspace.

- [ ] Where are the current active project root, code, configs, fitted artifacts, models, predictions, and logs?
- [ ] Which files are active implementation, original handoff references, historical packages, archived results, and generated caches?
- [ ] What are the Git branch, commit, tracked modifications, and untracked source/config changes in each relevant working copy?
- [ ] Which pod or work-laptop changes were made after the transferred packages? Supply the relevant source or diff and explain its effect.
- [ ] Does `tab_fraud_reorg` still exist, where is it, and what role does it currently serve? Its earlier absence on the personal Mac does not establish its status on the work laptop.
- [ ] Which uncommitted eighth-round changes remain in Claude's worktree? What files and behavior do they affect, and what was actually tested?
- [ ] Which public packages are installed in the native environment? Check the actual installed files and any adaptations.
- [ ] How are PR #42's Program source and PR #43's Additions source combined in the working installation? Record the dependency and import paths.
- [ ] If a new integration or release is needed, identify the exact files and integration base, including the three-file difference between the full Additions ZIP and the newer flat kit.

Version clarification — different branch ancestry or package revisions require an integration map. Their existence alone does not establish a failure in an installed model.

## 8. Follow-ups for Gemini to reconcile in its audit

These are report and source questions raised by the review. Gemini can resolve most of them from its own scripts and the committed code.

- [ ] Reconcile Probe 7's report with its JSON. FT UDR/VDR are 0.1710/0.2387, while the two-weight combination is 0.1606/0.2328. The saved intercept is +0.2645. Explain the differences from the narrative and identify which implementation each result measured.
- [ ] Reconcile Probe 6's report with the actual 1,001-row fixture, UDR 0.30 versus 0.20, and expected tied capture 0.25.
- [ ] Establish the scope of Probe 5. It tests a small window/model construction. Verify native grouped-scoring equivalence through the actual scorer and adapter before claiming a native speedup.
- [ ] Check the supported CLI before supplying runnable commands. The cited scorer does not accept the suggested `--device cuda` argument.
- [ ] Establish whether all-row receipt metrics were used incorrectly. The cited scorer explicitly describes those metrics as including every scored row, while target-window decision metrics are calculated separately.
- [ ] Reconcile the memory behavior with its documented row-budget and tie policies. Pooling each second creates a different memory definition whose benefit needs an experiment.
- [ ] Reassess the distributed-training claim. A zero gradient tensor alone does not establish an unused-parameter failure. Tie any asserted blocker to a reproduction of the actual distributed path.
- [ ] Verify normal padding values and timestamp precision before assigning the adversarial NaN/subsecond cases to a native run.
- [ ] Justify any loss-normalization change against the intended weighted objective. Row-normalized and weight-normalized losses have different scaling.
- [ ] Replace fixed significance/noise thresholds with the actual paired comparison and account dependence. Distinguish evaluation uncertainty, seed variation, and repeated model selection.
- [ ] Treat amount-weighted log loss as a proposed objective. Establish its effect on UDR and VDR separately.
- [ ] Verify the proposed split allocations against each model's actual training and prior evaluation use.
- [ ] Separate dependency-related test failures from application defects, and record the tests actually executed versus skipped or excluded.
- [ ] Correct the communication attribution. The data-path email is from Sumegha. Jie Chen's recorded contribution is the account/customer sampling recommendation.
- [ ] Identify the source of any claimed label-maturity curve, operational latency requirement, and current schema equivalence. Distinguish a code assumption, proposal, historical observation, and verified business requirement.
- [ ] Reconcile audit coverage counts and issue-comment pagination. The report says it read 128 issue #7 comments, while the connector returned 415 comments during this review.

## 9. Copilot handoff

Give this file to GitHub Copilot in the actual work-laptop or pod workspace and paste the following.

> Work through Sections 1–7 using the existing source, saved configs, checkpoints, logs, and predictions. Produce one file named `POD_AUDIT_ANSWERS.md`, preserving the numbered question groups. For each item provide the answer, exact evidence path, and version or run identity. Mark missing evidence explicitly. Use existing saved predictions to calculate comparable aggregate results where practical. Trace the actual code and options rather than substituting proposed package defaults. Record which findings affect a saved result and what action the evidence supports. Section 8 is Gemini's report-reconciliation work. Return the answers, aggregate tables, and relevant source/config differences for the assistants to review.

## Source versions

- Gemini audit and open questions — private `AliKashy/tabular_fraud` commit `03700be7c4a53c92bd29ec73b506b22d9aa6c744`, files `gemini/GEMINI_PROJECT_MAP.md`, `gemini/GEMINI_OPEN_QUESTIONS.md`, and `gemini/evidence/functional_audit_probes_results.json`.
- Program source reviewed — `d1a6382135a420677205d2556919433f82f4a5c0`.
- Additions source reviewed — `d74afc3a00174acb4739b9a50faadcc421d9f417`.
- Public package state reviewed — `9f010b20c1747e593a487b33eb73af8ab07b892f`.

The source references above identify the reviewed versions. Use newer evidence when available and record which finding or question it supersedes.
