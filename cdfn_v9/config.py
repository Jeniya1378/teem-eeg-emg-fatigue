"""Settings of the upstream stages, returned as one dictionary by make_config().

Acquisition (Emotiv channels and sites), raw-file layout, windowing and survey columns (RAW), signal conditioning
(PRE), EEG channel-integrity checks, label and pair rules, feature bands, and the settings of the earlier SPAN and
MVS models trained in stages 0b-0c.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# Acquisition: Emotiv EEG sampling rate, channel list and site groups
FS = 128.0
EMOTIV_14 = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
             "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]

SITES: Dict[str, List[str]] = {
    "frontal":      ["F3", "F4", "AF3", "AF4"],
    "frontal_left": ["F3", "AF3"],
    "frontal_right": ["F4", "AF4"],
    "posterior":    ["P7", "P8", "O1", "O2"],
    "temporal":     ["T7", "T8"],
    "ocular":       ["AF3", "AF4", "F7", "F8"],
    "cranial_emg":  ["T7", "T8", "F7", "F8"],
}

# Reporting thresholds of the earlier SPAN version (minimum detectable AUROC difference, clock-tracking flags)
MDE = 0.0274
N_SUBJECTS_ASSUMED = 26

FLAG_CLOCK = 0.15
FLAG_CT_GAP = 0.05
FLAG_NEG_CT_GAP = -0.03

# Signal conditioning (preprocess.py): EEG high-pass and conditional notch; EMG band-pass, notch and envelope
PRE: Dict = {
    "head_highpass_hz": 0.3,
    "head_notch": True,
    "line_freq_candidates": (50.0, 60.0),
    "notch_q": 30.0,
    "notch_detect_ratio": 4.0,
    "flatline_std": 1e-8,

    "emg_band_hz": (20.0, 450.0),
    "emg_envelope_lowpass_hz": 5.0,
    "emg_notch": True,

    "reject_amplitude_uv": 150.0,
    "reject_ica_components": 2,
}

# Raw data (ingest.py): folder layout, EEG and Delsys export formats, 8-s windows without overlap,
# survey columns and file-name parsing (activity and exoskeleton condition)
RAW: Dict = {
    "eeg_subdir": "EEG_dataset",
    "emg_subdir": "EMG_dataset",
    "survey_file": "merged_survey_responses.csv",

    "eeg_time_column": "latency__desc",
    "default_eeg_fs": 128.0,
    "min_eeg_channels": 10,

    "emg_sensor_line": 3,
    "emg_signal_line": 5,
    "emg_data_start_line": 8,
    "default_emg_fs": 1259.259258457829,

    "window_sec": 8.0,
    "window_overlap": 0.0,
    "min_windows_per_trial": 3,
    "max_windows_per_trial": 12,

    "survey_trial_column": "trial_number",
    "survey_session_column": "session_id",
    "survey_score_columns": ["vas_value", "borg_cr10", "nrs_stress"],

    "filename_tokens_to_remove": ["eeg", "emg", "clean", "preprocessed", "processed", "raw"],
    "condition_keywords": {
        "no_exo": ["no_exo", "no exo", "without_exo", "without exo", "noexo", "no-exo"],
        "with_exo": ["with_exo", "with exo", "withexo", "with-exo", "exo"],
    },
    "posture_keywords": {
        "lifting": ["lifting", "lift"],
        "overhead": ["overhead"],
        "squatting": ["squat", "squatting"],
        "standing": ["standing", "stand"],
        "outstretched_reach": ["outstretched"],
        "twisting": ["twist", "twisting", "asymmetrical", "asymmetric"],
        "walking": ["walking", "walk"],
    },
}

# EEG channel-integrity checks (integrity.py)
INTEGRITY: Dict = {
    "enable": True,
    "max_interp_fraction": 0.15,
    "min_good_channels": 8,

    "flat_std": 1e-8,
    "deviation_mad": 5.0,
    "min_correlation": 0.30,
    "correlation_outlier_mad": 4.0,

    "rank_eigenvalue_floor": 1e-10,
    "shrinkage_alpha": 0.10,
    "report_pre_regularisation": True,
}

# Labels and training pairs of the earlier SPAN version (pairs: ratings at least 0.6 SD apart)
LABELS: Dict = {
    "rank_method": "average",
    "margin_sd": 0.6,
    "residual_max_iter": 10,
    "residual_spearman_tol": 0.02,
    "isotonic_min_trials": 15,
    "ct_fraction_band": (0.45, 0.55),
    "min_pairs_per_subject": 3,
}

TARGETS: List[str] = ["y_composite", "y_borg_resid", "y_central_fatigue",
                      "y_vas_resid", "y_mean_resid", "y_diff_resid"]
PRIMARY_TARGET = "y_composite"

CENTRAL_TARGET = "y_central_fatigue"
COMPOSITE_TARGET = "y_composite"

# Artifact policy per target of the earlier SPAN version
TARGET_BRANCH: Dict[str, Dict] = {
    "y_borg_resid": {
        "construct": "physical", "artifact_policy": "robust",
        "allow_conventional_arm": True,
        "expected_families": ["cranial_emg", "motion", "autonomic"],
        "note": "cleaning costs ~-0.006, inside the MDE — the dissociation arm is safe here",
    },
    "y_vas_resid": {
        "construct": "mental", "artifact_policy": "dependent",
        "allow_conventional_arm": False,
        "expected_families": ["ocular", "fatigue_marker"],
        "note": "cleaning costs ~-0.03, EXCEEDS the MDE. NEVER run ICA on this branch — "
                "the ocular signal IS the finding",
    },
    "y_mean_resid": {
        "construct": "mixed", "artifact_policy": "dependent",
        "allow_conventional_arm": False,
        "expected_families": ["ocular", "cranial_emg", "motion", "autonomic"],
        "note": "contains the mental component, so it inherits the stricter policy",
    },
    "y_diff_resid": {
        "construct": "dissociation", "artifact_policy": "dependent",
        "allow_conventional_arm": False,
        "expected_families": ["ocular"],
        "note": "the physical-minus-mental contrast; inherits the stricter policy",
    },
}


def branch_of(target: str) -> Dict:
    """Stage 6 policy for a target. Unknown targets get the CONSERVATIVE policy — a target
    nobody has characterised must not silently be granted permission to run ICA."""
    return TARGET_BRANCH.get(target, {
        "construct": "unknown", "artifact_policy": "dependent",
        "allow_conventional_arm": False, "expected_families": [],
        "note": "target not characterised — the conservative policy applies by default"})

# EEG feature views, feature groups and frequency bands (features/head.py, features/views.py)
HEAD_VIEWS: List[str] = ["raw", "detrended", "withintrial", "detrended+withintrial"]
HEAD_SCHEMES: List[str] = ["raw", "car"]

HEAD_GROUPS_PRIMARY: List[str] = ["all", "fatigue_marker", "cranial_emg", "autonomic",
                                  "motion", "ocular"]
HEAD_GROUPS_DEPRIORITISED: List[str] = ["cortical"]
HEAD_GROUPS_CLOCK_RISK: List[str] = ["session_trend"]
HEAD_GROUPS: List[str] = HEAD_GROUPS_PRIMARY + HEAD_GROUPS_DEPRIORITISED

BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
    "low_alpha": (8.0, 10.5), "high_alpha": (10.5, 13.0),
    "beta": (13.0, 30.0), "beta_motor": (15.0, 30.0), "gamma": (30.0, 45.0),
    "cranial_emg": (20.0, 60.0), "motion": (0.5, 3.0),
    "blink": (0.5, 4.0),
}
APERIODIC_RANGE = (3.0, 30.0)

BLINK: Dict = {"mad_k": 3.0, "min_interval_ms": 200, "duration_ms": (50.0, 500.0)}
MIN_WINDOWS_FOR_WITHINTRIAL = 3

# Model settings of the earlier SPAN version: EMG arm, gates, composite targets, fusion models, MVS, SPAN
V9: Dict = {
    "head_target": "both",
    "residual_mode": "linear_oof",
    "residual_alpha_grid": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0],

    "uncertainty_estimators": ["ensemble_disagreement", "input_perturbation",
                               "pair_margin"],
    "uncertainty_primary": "ensemble_disagreement",
    "n_ensemble": 5,
    "n_perturbation": 8,
    "perturbation_sigma": 0.15,

    "uniquevar_metadata": ["alpha_power_mean", "motion_band_energy", "blink_rate",
                           "impedance_proxy", "flat_channel_rate", "signal_variance",
                           "theta_beta_ratio", "line_noise_ratio"],
    "uniquevar_min_trials": 6,

    "cluster_k": 3,
    "cluster_min_per_cluster": 3,

    "weight_map": "cohort_rank",
    "w_lo": 0.5,
    "w_hi": 0.9,
    "sigmoid_k": 6.0,
    "shrinkage_k": 10.0,
    "gate_min_trials": 6,
    "weight_grid": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],

    "calibration": "train_z",
    "calibrations": ["train_z", "subject_rank"],

    "head_estimator": "ridge",
    "emg_estimator": "ridge",
    "ridge_alphas_lo": -3.0,
    "ridge_alphas_hi": 5.0,
    "ridge_alphas_n": 17,

    "composite_w_borg": 0.6,
    "composite_w_central": 0.4,
    "central_target_enable": True,
    "exclude_construction_features": True,
    "circularity_max_r2": 0.70,

    "pcvcf_enable": True,
    "pcvcf_kappa_grid": [4.0, 16.0, 64.0, 256.0, float("inf")],
    "pcvcf_gamma_grid": [0.0, 0.25, 1.0],
    "pcvcf_top_k_head": 24,
    "pcvcf_guard_margin": 0.01,
    "pcvcf_select_on_ct_auroc": True,
    "pcvcf_one_se_rule": True,
    "pcvcf_context_bins": 4,
    "mvs_enable": True,
    "mvs_meta": "attention",
    "mvs_attention_steps": 300,
    "mvs_attention_lr": 0.05,
    "mvs_attention_l2": 1.0,
    "mvs_encoder_components": 24,
    "mvs_meta_lambda_grid": [0.3, 1.0, 3.0, 10.0, 30.0],
    "mvs_meta_lambda": 3.0,
    "mvs_max_views": 8,
    "mvs_guard_margin": 0.0,
    "mvs_kernel_components": 96,
    "mvs_kernel_gamma_mults": [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
    "mvs_drop_views": ["raw:withintrial", "car:withintrial",
                       "car:detrended+withintrial", "car:detrended"],
    "mvs_kernel_views": ["raw:detrended", "raw:detrended+withintrial"],
    "mvs_kernel_view_gamma_mults": [0.5, 1.0, 2.0, 4.0, 8.0],

    "xkf_enable": True,
    "xkf_gamma_mults": [0.25, 1.0, 4.0],
    "xkf_landmarks": [64, 128],
    "xkf_ranks": [0, 8],
    "xkf_alphas": [1.0, 10.0, 100.0, 1000.0],
    "xkf_inner_folds": 4,
    "xkf_one_se_rule": True,
    "xkf_guard_margin": 0.0,
    "pcvcf_vc_context": "auto",
    "pcvcf_graph_mu": 0.5,
    "pcvcf_graph_corr_threshold": 0.6,
    "pcvcf_graph_max_edges": 400,
    "pcvcf_bilinear_rank": 6,
    "xkf_enable": True,
    "xkf_gamma_mults": [0.25, 1.0, 4.0],
    "xkf_landmarks": [64, 128],
    "xkf_ranks": [0, 8],
    "xkf_alphas": [1.0, 10.0, 100.0, 1000.0],
    "xkf_inner_folds": 4,
    "xkf_one_se_rule": True,
    "xkf_guard_margin": 0.0,
    "pcvcf_vc_context": "auto",
    "pcvcf_graph_mu": 0.5,
    "pcvcf_graph_corr_threshold": 0.6,
    "pcvcf_graph_max_edges": 400,
    "pcvcf_bilinear_rank": 6,
    "pcvcf_vc_context_fallback": "exo",
    "posture_enable": True,
    "posture_C": 0.1,
    "posture_free_targets": True,
    "posture_targets": False,
    "exo_target": False,
    "posture_target_levels": [],

    "intermediate_enable": True,
    "intermediate_estimators": ["ridge", "lasso"],
    "intermediate_alphas": [10.0, 30.0, 100.0, 300.0, 1000.0],
    "intermediate_inner_folds": 5,
    "interaction_modulators": ["fatigue_marker_theta_beta_frontal",
                               "cortical_theta_frontal",
                               "fatigue_marker_beta_motor"],
    "interaction_top_k_emg": 24,

    "cleaner_enable": True,
    "cleaner_policies": ["downweight", "soft", "reject"],
    "cleaner_quantiles": [0.7, 0.8, 0.9],
    "cleaner_strength": 1.0,

    "baseline_model": "EMG_only",
    "stratify_enable": True,

    "midlevel_enable": False,
    "midlevel_backend": "auto",
    "midlevel_latent": 16,
    "midlevel_hidden": 32,
    "midlevel_epochs": 120,
    "midlevel_lr": 3e-3,
    "midlevel_weight_decay": 1e-4,
    "midlevel_dropout": 0.2,

    "n_seeds": 3,
    "bootstrap_resamples": 10000,
    "coverages": [0.5, 0.7, 0.9],
}

# Gates and comparison variants of the earlier version
GATE_SPECS: Dict[str, Dict] = {
    "agreement":   {"signal": "spearman(emg, head) per subject",
                    "deployable": True, "v8_carryover": True},
    "uncertainty": {"signal": "1 / per-subject EMG ensemble disagreement",
                    "deployable": True},
    "uniquevar":   {"signal": "predicted unique-head R^2 from sensor metadata",
                    "deployable": True},
    "cluster":     {"signal": "per-cluster optimal weight, clusters from sensor profile",
                    "deployable": True},
}

VARIANTS: Dict[str, Dict] = {
    "EMG_only":                 {"family": "unimodal", "arm": "emg"},
    "EMG_ensemble":             {"family": "unimodal", "arm": "emg"},
    "Head_direct":              {"family": "unimodal", "arm": "head"},
    "Head_residual":            {"family": "unimodal", "arm": "head",
                                 "note": "IDEA 1. Trained on the EMG residual, so its own "
                                         "AUROC is expected near chance BY DESIGN. Read "
                                         "its correlation with EMG failure, not its AUROC."},
    "Drift_only":               {"family": "control", "arm": "emg",
                                 "note": "confound floor: low-frequency power and DC only"},
    "Clock_only":               {"family": "control", "arm": "none",
                                 "note": "predicts trial index. Any model near this is "
                                         "reading the session clock."},
    "Fusion_fixed_0.5":         {"family": "fusion"},
    "Fusion_global_weight":     {"family": "fusion"},
    "Fusion_residual_additive": {"family": "fusion",
                                 "note": "IDEA 1. emg + alpha*head_residual, alpha fit "
                                         "on training subjects."},
    "Fusion_gated_agreement":   {"family": "fusion", "gate": "agreement"},
    "Fusion_gated_uncertainty": {"family": "fusion", "gate": "uncertainty", "primary": True,
                                 "note": "IDEA 2."},
    "Fusion_gated_uniquevar":   {"family": "fusion", "gate": "uniquevar", "note": "IDEA 3."},
    "Fusion_gated_cluster":     {"family": "fusion", "gate": "cluster", "note": "IDEA 6."},
    "Fusion_pcvcf":             {"family": "fusion", "primary": True,
                                 "note": "PC-VCF. Posture-conditioned varying "
                                         "coefficients with hierarchical shrinkage + "
                                         "cross-modal agreement anchoring. Nests "
                                         "Fusion_intermediate at kappa=inf."},
    "Fusion_pcvcf_pfree":       {"family": "fusion",
                                 "note": "PC-VCF with posture projected out of both "
                                         "feature blocks in-fold. Track B."},
    "Posture_only":             {"family": "control", "arm": "none",
                                 "note": "CONFOUND FLOOR: predicts the target from the "
                                         "posture one-hot alone. Any model near this is "
                                         "reading posture, not fatigue."},
    "Fusion_midlevel":          {"family": "fusion", "note": "IDEA 4."},
    "Fusion_oracle_weight":     {"family": "ceiling",
                                 "note": "CEILING, NOT A RESULT: per-subject weight chosen "
                                         "with the test subject's own labels."},
    "Fusion_oracle_uniquevar":  {"family": "ceiling",
                                 "note": "CEILING: unique-head R^2 measured with test "
                                         "labels rather than predicted from metadata."},
}

SHUFFLED_CONTROL_FOR = ["Fusion_gated_agreement", "Fusion_gated_uncertainty",
                        "Fusion_gated_uniquevar", "Fusion_gated_cluster"]


def make_config(overrides: Dict | None = None) -> Dict:
    """A plain nested dict. Flat, inspectable, hashable — no config class needed."""
    import copy
    cfg = {
        "fs": FS, "montage": list(EMOTIV_14), "sites": copy.deepcopy(SITES),
        "mde": MDE, "flag_clock": FLAG_CLOCK, "flag_ct_gap": FLAG_CT_GAP,
        "pre": copy.deepcopy(PRE), "labels": copy.deepcopy(LABELS),
        "raw": copy.deepcopy(RAW), "integrity": copy.deepcopy(INTEGRITY),
        "target_branch": copy.deepcopy(TARGET_BRANCH),
        "bands": copy.deepcopy(BANDS), "blink": copy.deepcopy(BLINK),
        "head_views": list(HEAD_VIEWS), "head_groups": list(HEAD_GROUPS),
        "head_schemes": list(HEAD_SCHEMES), "v9": copy.deepcopy(V9),
        "targets": list(TARGETS), "primary_target": PRIMARY_TARGET,
        "seed": 1337,
    }
    for k, v in (overrides or {}).items():
        _set_path(cfg, k, v)
    return cfg


def _set_path(d: Dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def config_hash(cfg: Dict) -> str:
    import hashlib
    import json
    return hashlib.sha1(
        json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
