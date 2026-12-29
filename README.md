# TEEM: Task-Aware EEG–EMG Model for fatigue assessment in construction

Code for the paper *TEEM: Task-Aware Fusion of Brain and Muscle Signals for Fatigue Assessment in Construction* (Jeniya Sultana and Jaeyoon (Jason) Kim, University of Texas at El Paso).

TEEM fuses 14-channel EEG and 10-muscle surface EMG to rank a new person's trials by mental fatigue (visual analog scale, VAS) and physical fatigue (perceived exertion, Borg CR10), without using that person's ratings. It was evaluated on 26 university students who performed seven construction activities with and without a passive upper-body exoskeleton (985 trials), with leave-one-participant-out validation.

| Within-participant pairwise concordance | Mental fatigue | Physical fatigue |
|---|---|---|
| TEEM | 0.730 | 0.753 |
| TEEM, physiological signals only | 0.668 | 0.725 |
| Best of the seven baselines (late fusion) | 0.627 | 0.689 |

The repository covers every step from the raw recordings to the reported results: ingest, preprocessing, features, TEEM, baselines, ablations and statistics.

**Data.** Participant data are not included. De-identified features and trial-level scores are available from the corresponding author upon reasonable request.

---

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -e .                # installs the requirements and the `teem` command
python tests/test_smoke.py      # optional: checks the installation on random input, no data needed
```

Python 3.10 or newer. Everything runs on CPU and uses all cores but one by default (`--jobs N` to change).
`pip install -r requirements.txt` installs the requirements only; the runner then works as `python teem.py ...` from the project root.

## 2. Raw data

The raw data are not in the repository. Put them in a folder named `Raw Dataset` in the project root, or pass its location with `--raw-root`:

```
Raw Dataset/
└── P01 ... P26/
    ├── EEG_dataset/*.csv               Emotiv exports, one file per trial
    ├── EMG_dataset/*.csv               Delsys Trigno exports, one file per trial
    ├── merged_survey_responses.csv     VAS (vas_value) and Borg CR10 (borg_cr10) per trial
    └── MVIC/MVIC_<muscle>_Trial<k>.csv MVIC tests (Delsys exports)
```

Activity, exoskeleton condition and trial number are read from the EEG/EMG file names.

## 3. Running the pipeline (`teem`)

| Command | What it does |
|---|---|
| `teem check` | Checks the Python version, the packages and the raw-data folders (reports missing files per participant) |
| `teem list` | Lists the stages and shows which have finished |
| `teem run all` | Runs every stage in order; finished stages are skipped |
| `teem run 5` or `teem run train` | Runs one stage (by number or name) |
| `teem run 2 3` / `teem run --from 4` | Runs chosen stages / from stage 4 to the end |
| `teem run 5 -- --only proposed` | Passes options after `--` to the stage's script |
| `teem show all` | Prints the exact command of every stage without running it |

Options for `run` and `show`:
- `--raw-root "D:\data\Raw Dataset"`: raw data folder (default `Raw Dataset`).
- `--workdir D:\teem_run`: folder that holds the raw data and receives all outputs (default: the current folder).
- `--jobs N`: parallel processes for stages 2–5.
- `--force`: reruns finished stages.
- `--dry-run`: prints the commands without running them.

A typical first run:

```bash
teem check
teem run all --jobs 6
```

Each stage checks that the outputs of the earlier stages it needs exist before it starts. If a stage stops (error, power off), fix the cause and run the same command again: every stage caches its finished work, so it continues where it stopped.

**Stages**

| # | Name | Stage | Script | Output |
|---|---|---|---|---|
| 0a | `ingest` | Raw Emotiv and Delsys exports cut into 8-s windows at native rates (no filtering); survey ratings attached to each trial | `cdfn_v9.ingest` | `cdfn_v9_data/v9_manifest.csv`, `cdfn_v9_data/windows/` |
| 0b | `labels-mental` | Trial list, ratings and feature cache (mental) | `cdfn_v9.run_span_mental` | `span_mental/`, `mental_features.pkl` |
| 0c | `labels-physical` | Trial list, ratings and feature cache (physical) | `cdfn_v9.run_span_physical` | `span_physical/`, `physical_features.pkl` |
| 1 | `trial-times` | Trial start times (session order, time between trials) | `extract_trial_times` | `trial_times/trial_order.csv` |
| 2 | `channel` | Trial table, VAS/Borg targets, task-context reference models, per-channel features | `run_channel_fusion` | `channel_fusion/scores_channel.csv` |
| 3 | `baselines` | Published and basic baselines, signals only (also builds the raw-signal cache) | `run_baselines_plain` | `baselines_plain/scores_plain.csv` |
| 4 | `preprocess` | Preprocessing of the raw recordings (Section 4) | `run_preprocessing` | `pipeline_v7/`, `final_v2/window_features.npz` |
| 5 | `train` | TEEM (10 seeds), ablations (5 seeds), window lengths (3 seeds) | `run_final` | `final_v2/scores_final.csv`, `final_v2/folds/` |
| 6 | `paper` | Paper tables and figures | `make_paper_results` | `paper_results/` |
| 7 | `context` | EEG and EMG beyond the task record (planned contrasts) | `context_value` | `context_value/` |
| 8 | `fusion` | Signal contribution analyses | `fusion_value` | `fusion_value/` |
| 9 | `revision` | Tables 2–4 of the paper in their final layout | `revision_outputs` | `revision/` |

Scripts without a package name are in `cdfn_v14_3_posture`. Each script can also be run directly (`python -m <package>.<script> --help`); `teem show <stage>` prints the full command.

Notes:
- Stages 0b and 0c also train the earlier SPAN comparison models on the composite targets of that version (`y_true` in their output). TEEM uses only their trial list and the raw `vas` and `borg` columns (Section 6).
- Run directly, stages 0b, 0c and 3 need `--manifest`; without it they switch to synthetic development data. `teem` always passes it.
- From finished intermediate folders, stages 6–9 reproduce the reported results without training (minutes).

**Code layout.** `teem.py` is the command-line runner. `cdfn_v9/` holds stage 0 and `cdfn_v14_3_posture/` stages 1–9. The package names keep the project's version history (`cdfn_v9` = data pipeline version 9; `cdfn_v14_3_posture` = model version 14.3). Modules with version numbers in their names (`run_fusion_v4/v5/v6`, `run_span_*`, `cfn2`, `cfn4`, …) are earlier experiments whose functions the stages import. Each module's header states what the pipeline uses from it.

## 4. Preprocessing of the raw recordings (stage 4)

TEEM reads the raw Emotiv and Delsys files itself. The 8-s windows of stage 0 feed only the per-channel features of stage 2 and the baselines.

| Step | What it does | Code |
|---|---|---|
| 1 Raw trials | Emotiv EEG (14 channels, contact quality, 128 Hz) and Delsys Trigno EMG (10 sensors, ~1259 Hz) are read at native rates, without filtering. Muscles are assigned by Avanti sensor serial number, because the column order differs between recordings. | `raw_trials.py`, `run_fusion_v5.locate` |
| 2 MVIC and channel order | MVIC files: 20–450 Hz, 60 Hz notch, 500-ms RMS envelope. The reference for each muscle is its highest envelope in its own MVIC test. Writes the EMG channel order of every recording. | `run_fusion_v6.mvic_references` |
| 3 Conditioning, EEG cleaning, trial features | **EMG**: 20–450 Hz band-pass (4th order, zero phase), 60 Hz notch.<br>**EEG**: 1–45 Hz. Bad channels (contact quality < 2 of 4, or robust z of log variance > 3) are replaced by the mean of good neighbours. Trials with more than half the channels bad have no usable EEG. Common average reference. 2-s frames above max(250 µV, 5 × channel median) peak-to-peak are left out.<br>**Features** in 5 parts of task progress: 8 per muscle (EMG), 14 per electrode (EEG). | `run_pipeline_v7` (`clean_eeg`, `extract_v7`), `run_fusion_v5._emg_part` |
| 4 Sensor 8 repair, window features | Sensor 8 (right posterior deltoid, 2148 Hz; task files cut by row) is recovered by timestamp from the pooled recording and resampled; windows it cannot cover are masked. Window features for 1, 2, …, 10 s windows. | `run_final` stages 0–1 (`odd_rate_stage`, `trial_windows`) |

Features are z-scored within each participant (without ratings) when the models load them. `run_preprocessing` runs `run_pipeline_v7 --data-only` and `run_final --data-only`, so the processed data can be checked before training; `run_final` then reuses the cached results. The conditioning of the 8-s windows for the raw-signal baselines is in `preprocess.py`.

## 5. Training (stage 5) and outputs

- **Size.** `run_final` trains 2,340 networks: 26 held-out participants × 90 runs (proposed ensemble of 10, 10 ablations × 5 seeds, 10 window lengths × 3 seeds). On a laptop this takes about 3–5 h with 8 cores and 7–10 h with 4 cores.
- **Main numbers first.** `--only proposed,context_only,signals_only` runs about a fifth of the trainings.
- **Fusion and markers.** Cross-modal attention, FiLM task conditioning, session memory, auxiliary losses and the fatigue-marker path are in `run_final.py`. The markers come from `run_signal_index` / `run_signal_indicators`, computed inside each training fold.

### Where each result of the paper comes from

Some output files keep the numbering of an earlier draft; this table gives the numbering of the paper. "Pairwise AUROC" in the outputs is the within-participant pairwise concordance of the paper.

| Paper | Output file |
|---|---|
| Table 2 | `revision/Table2_main.csv` |
| Table 3 | `revision/Table3_ablation_signals.csv`, `context_value/context_value_contrasts.csv`, `paper_results/Table3_ablation.csv` |
| Table 4 | `revision/Table4_within_activity.csv` |
| Fig. 4 | `paper_results/Figure5_baselines.png` |
| Fig. 5 | `paper_results/Figure6_per_participant.png` |
| Fig. S3 | `paper_results/FigureS2_windows.png` |
| Fig. S4, Table S6 | `paper_results/Figure7_activity_confusion.png`, `paper_results/TableS7_activity_class.csv` |
| Table S4 | `context_value/context_value_by_pairs.csv` |
| Table S5 | `paper_results/Table3_ablation.csv` |
| Table S7 | `paper_results/EEG_*.csv` |
| Table S8 | `paper_results/EEG_weight_late_combination.csv` |
| Table S9 | `fusion_value/` |

`paper_results/paper_results.md` collects the tables and the counts quoted in the text. Fonts and labels of the published figures were edited after export; the values are unchanged.

**`context_value` (stage 7).** It compares, by type of trial pair:
- the order rule (later trial rated higher);
- the linear task-context model;
- the context-only network (A), EEG + context (B), EMG + context (C), concatenation (D) and TEEM (E, same five seeds).

The pair types are:
- all pairs;
- different activities;
- repetitions of one block without and with the exoskeleton;
- the same activity across exoskeleton conditions;
- matched repetition number.

The six primary contrasts and the pair rules were fixed in [`docs/analysis_plan_2026-12-15.md`](docs/analysis_plan_2026-12-15.md) before the script was run. Section 4 (EEG–EMG disagreement pairs) and the D/average contrasts were added on Dec 17.

**`fusion_value` (stage 8, added Dec 17).** It:
- compares fused signals with single-signal and published models on equal inputs;
- ranks the part of each rating that the task record cannot explain;
- measures personal task difficulty;
- adds the fused-signal score to the task record;
- replaces the logged activity with the activity recognized from the signals.

## 6. Evaluation conventions

- **Ratings.**
  - `cdfn_v9.ingest` reads the survey values (`vas_value`, `borg_cr10`) into the manifest.
  - Stages 0b–0c copy them unchanged into the `vas` and `borg` columns of `span_*/results/trial_scores_all.csv`.
  - `run_channel_fusion` z-scores them within each participant (`run_span_vas.z_within`). These are the only targets of TEEM and of all baselines.
  - No EEG- or accelerometer-derived component enters them.
- **Metric.** Within-participant pairwise concordance [Eq. (10) of the paper; named pairwise AUROC in the code].
  - A pair is two trials of the same participant whose ratings on that outcome differ by ≥ 0.6 SD; rating ties are excluded.
  - The metric is the share of correctly ordered pairs, with score ties counted as one half.
  - It is averaged over participants with at least 3 pairs.
- **Validation.** Leave-one-participant-out. Feature selection, scaling and model selection use the training participants only. For early stopping, 5 of the 25 training participants are drawn as inner-validation participants, separately for each seed.
- **Statistics.** Wilcoxon signed-rank over participants, Holm correction, bootstrap 95% CI over participants.

## 7. Citation

The paper is in preparation; the reference will be added after publication. Until then, please cite this repository (see [`CITATION.cff`](CITATION.cff), or "Cite this repository" on GitHub).

## 8. License and contact

MIT License (see [`LICENSE`](LICENSE)). Questions: please open an issue in this repository.
