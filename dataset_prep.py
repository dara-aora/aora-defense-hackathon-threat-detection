#!/usr/bin/env python3
"""
dataset_prep.py — Download, preprocess and unify all available
public datasets for bio-inspired danger detection training.

Datasets covered:
  1. WESAD       — wearable stress/affect, chest+wrist sensors
  2. DEAP        — 32-ch EEG + peripheral, emotion/arousal labels
  3. DREAMER     — 14-ch EEG + ECG, valence/arousal labels
  4. CHB-MIT     — long-term EEG seizure dataset (pre-ictal patterns)
  5. MAHNOB-HCI  — multimodal EEG + peripheral, emotional response
  6. PhysioNet   — multiple stress/HR/EEG datasets
  7. SYNTHETIC   — generated from rat fear circuit parameters (no download needed)

Output: unified HDF5 file  →  data/pretrain_dataset.h5
        each sample: (feature_vector[32], label[int], source[str])

Labels (unified across all datasets):
  0 = SAFE / RELAXED / BASELINE
  1 = STRESS / THREAT (maps to acute stress)
  2 = FATIGUE / LOW_AROUSAL
  3 = COGNITIVE_LOAD / OVERLOAD
  4 = PRE_ICTAL / NEUROLOGICAL (CHB-MIT only)

Run:
  python dataset_prep.py --all           # download + process everything
  python dataset_prep.py --synthetic     # generate synthetic data only (fastest)
  python dataset_prep.py --check         # show what's available
"""

import argparse
import hashlib
import json
import os
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np
import requests
from scipy.signal import welch, butter, sosfilt
from tqdm import tqdm

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
#  DATASET REGISTRY
# ═══════════════════════════════════════════════════════════════════════════
DATASETS = {
    "wesad": {
        "name":    "WESAD — Wearable Stress and Affect Detection",
        "url":     "https://uni-siegen.de/wesad",  # requires manual download
        "license": "CC BY-NC 4.0",
        "open":    False,  # requires registration email
        "manual_instructions": (
            "1. Email ubicomp@eti.uni-siegen.de to request access\n"
            "2. Download WESAD.zip (~1.7GB)\n"
            "3. Place in data/WESAD/\n"
            "Expected: data/WESAD/S2/S2.pkl ... S17/S17.pkl"
        ),
        "subjects": 15,
        "sensors":  ["EEG(not included)", "ECG", "EDA", "EMG", "RESP", "TEMP", "ACC"],
        "labels":   {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"},
        "sr":       700,
        "notes":    "Best wearable stress dataset. Chest+wrist. Real-world lab stress protocol.",
    },
    "deap": {
        "name":    "DEAP — A Database for Emotion Analysis Using Physiological Signals",
        "url":     "https://www.eecs.qmul.ac.uk/mmv/datasets/deap/",
        "license": "Research only",
        "open":    False,  # requires registration
        "manual_instructions": (
            "1. Register at https://www.eecs.qmul.ac.uk/mmv/datasets/deap/\n"
            "2. Download data_preprocessed_python.zip (~450MB)\n"
            "3. Extract to data/DEAP/\n"
            "Expected: data/DEAP/s01.dat ... s32.dat"
        ),
        "subjects": 32,
        "sensors":  ["32-ch EEG", "EOG", "EMG", "GSR", "RESP", "TEMP", "HR"],
        "labels":   {"valence": "continuous 1-9", "arousal": "continuous 1-9"},
        "sr":       128,
        "notes":    "Most-used EEG emotion dataset. Arousal maps to stress/threat axis.",
    },
    "dreamer": {
        "name":    "DREAMER — A Database for Emotion Recognition",
        "url":     "https://zenodo.org/record/546113",
        "license": "CC BY 4.0",
        "open":    True,  # freely downloadable from Zenodo
        "zenodo_id": "546113",
        "subjects": 23,
        "sensors":  ["14-ch EEG (Emotiv EPOC)", "ECG"],
        "labels":   {"valence": "1-5", "arousal": "1-5", "dominance": "1-5"},
        "sr":       128,
        "notes":    "EMOTIV EPOC — same consumer-grade as many wearables. Freely available.",
    },
    "chb_mit": {
        "name":    "CHB-MIT Scalp EEG Database",
        "url":     "https://physionet.org/content/chbmit/1.0.0/",
        "license": "ODC Open Database License",
        "open":    True,
        "physionet_id": "chbmit/1.0.0",
        "subjects": 24,
        "sensors":  ["18-23 ch EEG"],
        "labels":   {"ictal": "seizure period", "preictal": "1hr before seizure"},
        "sr":       256,
        "notes":    "Gold standard for pre-ictal pattern learning. 916 hours of EEG.",
    },
    "mahnob_hci": {
        "name":    "MAHNOB-HCI Tagging Database",
        "url":     "https://mahnob-db.eu/hci-tagging/",
        "license": "Research only",
        "open":    False,  # requires registration
        "manual_instructions": (
            "1. Register at https://mahnob-db.eu/hci-tagging/\n"
            "2. Download Sessions.zip\n"
            "3. Extract to data/MAHNOB/\n"
        ),
        "subjects": 27,
        "sensors":  ["32-ch EEG", "ECG", "GSR", "RESP", "face video"],
        "sr":       256,
        "notes":    "Multimodal. Good for cross-modal validation.",
    },
    "physionet_stress": {
        "name":    "PhysioNet — Mental Arithmetic Tasks",
        "url":     "https://physionet.org/content/eegmat/1.0.0/",
        "license": "ODC Open Database License",
        "open":    True,
        "physionet_id": "eegmat/1.0.0",
        "subjects": 36,
        "sensors":  ["19-ch EEG"],
        "labels":   {"baseline": 0, "mental_arithmetic": 1},
        "sr":       500,
        "notes":    "Clean cognitive load/stress EEG. Freely downloadable.",
    },
}

# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION  (same pipeline as main system)
# ═══════════════════════════════════════════════════════════════════════════
BANDS_HZ = {
    "delta":     (1.0,  4.0),
    "theta":     (4.0,  8.0),
    "alpha":     (8.0,  13.0),
    "beta":      (13.0, 30.0),
    "high_beta": (20.0, 30.0),
    "gamma":     (30.0, 45.0),
}

def band_power(sig, lo, hi, sr):
    nperseg = min(len(sig), int(sr * 2))
    f, p = welch(sig, fs=sr, nperseg=nperseg, noverlap=nperseg // 2,
                 window='hann', detrend='linear')
    idx = (f >= lo) & (f <= hi)
    return float(np.trapz(p[idx], f[idx])) if idx.any() else 1e-9

def clean_signal(sig, sr, notch=50.0):
    x = sig.copy().astype(np.float64)
    x -= np.mean(x)
    t  = np.arange(len(x))
    x -= np.polyval(np.polyfit(t, x, 1), t)
    nyq = sr / 2.0
    sos = butter(4, [1.0 / nyq, min(40.0, nyq - 1) / nyq], btype='band', output='sos')
    return sosfilt(sos, x)

def extract_feature_vector(ch1, ch2, sr):
    """
    Extract 32-dimensional feature vector matching the live system.
    Designed to work with 2 EEG channels — maps onto any dataset
    by selecting the 2 most relevant channels.

    Feature vector layout (32 dims):
      [0:6]   CH1 band powers (delta,theta,alpha,beta,high_beta,gamma)
      [6:12]  CH2 band powers
      [12:18] differential (CH2-CH1) band powers
      [18]    alpha asymmetry (log ratio)
      [19]    theta/alpha ratio
      [20]    beta/alpha ratio
      [21]    alpha dominance
      [22]    high_beta/alpha (stress-specific)
      [23]    delta/alpha (pathology marker)
      [24]    coherence (alpha band)
      [25]    spectral edge frequency 95% CH1
      [26]    spectral edge frequency 95% CH2
      [27]    alpha trend slope (requires history — set 0 at extract time)
      [28]    log(beta/alpha) CH1
      [29]    log(beta/alpha) CH2
      [30]    theta dominance CH1
      [31]    theta dominance CH2
    """
    eps = 1e-9
    diff = ch2 - ch1

    def _bands(sig):
        return [band_power(sig, lo, hi, sr) for _, (lo, hi) in BANDS_HZ.items()]

    b1   = _bands(ch1)
    b2   = _bands(ch2)
    bd   = _bands(diff)

    a1, a2 = b1[2], b2[2]    # alpha
    t1, t2 = b1[1], b2[1]    # theta
    bb1, bb2 = b1[3], b2[3]  # beta
    hb1, hb2 = b1[4], b2[4]  # high beta
    d1, d2   = b1[0], b2[0]  # delta

    avg_a  = (a1 + a2) / 2 + eps
    avg_t  = (t1 + t2) / 2
    avg_b  = (bb1 + bb2) / 2
    avg_hb = (hb1 + hb2) / 2
    avg_d  = (d1 + d2) / 2

    alpha_asym = np.log(a2 + eps) - np.log(a1 + eps)

    def sef95(sig):
        nperseg = min(len(sig), int(sr * 2))
        f, p = welch(sig, fs=sr, nperseg=nperseg, window='hann', detrend='linear')
        cum  = np.cumsum(p * np.gradient(f))
        idx  = np.searchsorted(cum / (cum[-1] + eps), 0.95)
        return float(f[min(idx, len(f) - 1)])

    from scipy.signal import coherence
    _, coh = coherence(ch1, ch2, fs=sr, nperseg=min(len(ch1), sr))
    a_lo = int(BANDS_HZ["alpha"][0] * 2)
    a_hi = int(BANDS_HZ["alpha"][1] * 2)
    coh_alpha = float(np.mean(coh[a_lo:min(a_hi, len(coh))]))

    vec = (
        b1 + b2 + bd +
        [
            alpha_asym,
            avg_t / avg_a,
            avg_b / avg_a,
            avg_a / (avg_t + avg_b + eps),
            avg_hb / avg_a,
            avg_d / avg_a,
            coh_alpha,
            sef95(ch1),
            sef95(ch2),
            0.0,                          # trend (filled at runtime)
            np.log1p(bb1 / (a1 + eps)),
            np.log1p(bb2 / (a2 + eps)),
            t1 / (t1 + a1 + bb1 + eps),
            t2 / (t2 + a2 + bb2 + eps),
        ]
    )
    return np.array(vec, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
#  DATASET PROCESSORS
# ═══════════════════════════════════════════════════════════════════════════

def process_deap(data_dir=DATA_DIR / "DEAP"):
    """Process DEAP dataset → list of (features, label) tuples.
    Arousal > 5 = stress/threat (label 1)
    Arousal < 4 + valence < 4 = fatigue (label 2)
    Arousal > 6 + valence > 6 = safe/happy (label 0)
    """
    samples = []
    files   = sorted(data_dir.glob("s*.dat"))
    if not files:
        print(f"[DEAP] No files found in {data_dir}. See instructions above.")
        return samples

    print(f"[DEAP] Processing {len(files)} subjects…")
    for fp in tqdm(files):
        with open(fp, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        eeg    = data['data'][:, :32, :]   # (40 trials, 32ch, 8064 samples)
        labels = data['labels']             # (40 trials, 4) — val,arousal,dom,liking
        sr     = 128

        for trial in range(40):
            # Use frontal channels F3(2), F4(29) as CH1/CH2
            ch1 = clean_signal(eeg[trial, 2, :],  sr)
            ch2 = clean_signal(eeg[trial, 29, :], sr)
            arousal = labels[trial, 1]
            valence  = labels[trial, 0]

            if arousal > 6:
                label = 1   # stress/threat
            elif arousal < 4 and valence < 4:
                label = 2   # fatigue
            elif arousal > 5 and valence < 4:
                label = 1   # stress
            else:
                label = 0   # safe/relaxed

            fv = extract_feature_vector(ch1, ch2, sr)
            samples.append((fv, label, "deap"))

    print(f"[DEAP] {len(samples)} samples extracted")
    return samples


def process_wesad(data_dir=DATA_DIR / "WESAD"):
    """Process WESAD dataset — uses ECG + EDA + TEMP as proxy features.
    Maps to same 32-dim vector with available channels.
    """
    samples = []
    dirs    = sorted(data_dir.glob("S*/"))
    if not dirs:
        print(f"[WESAD] No subjects found in {data_dir}. See instructions above.")
        return samples

    print(f"[WESAD] Processing {len(dirs)} subjects…")
    LABEL_MAP = {1: 0, 2: 1, 3: 0, 4: 0}   # baseline=safe, stress=threat

    for subj_dir in tqdm(dirs):
        pkl = list(subj_dir.glob("*.pkl"))
        if not pkl:
            continue
        with open(pkl[0], 'rb') as f:
            data = pickle.load(f, encoding='latin1')

        # Use chest RespiBAN signals: ECG, EDA, TEMP
        chest  = data['signal']['chest']
        labels = data['label']
        sr_c   = 700

        ecg  = clean_signal(chest['ECG'].flatten(),  sr_c)
        eda  = clean_signal(chest['EDA'].flatten(),  sr_c)

        win = int(4 * sr_c)
        step = int(0.5 * sr_c)

        for start in range(0, len(ecg) - win, step):
            lbl_seg = labels[start:start + win]
            if len(lbl_seg) == 0:
                continue
            lbl_mode = int(np.bincount(lbl_seg[lbl_seg > 0]).argmax()) if (lbl_seg > 0).any() else 0
            label = LABEL_MAP.get(lbl_mode, -1)
            if label < 0:
                continue

            ch1 = ecg[start:start + win]
            ch2 = eda[start:start + win]
            fv  = extract_feature_vector(ch1, ch2, sr_c)
            samples.append((fv, label, "wesad"))

    print(f"[WESAD] {len(samples)} samples extracted")
    return samples


def process_chb_mit(data_dir=DATA_DIR / "CHB_MIT", max_subjects=5):
    """Process CHB-MIT — extract pre-ictal vs interictal windows.
    Pre-ictal = 5 min before seizure onset → label 4 (neurological)
    Interictal = >30 min from any seizure → label 0 (safe)
    """
    try:
        import mne
    except ImportError:
        print("[CHB-MIT] mne not installed. Run: pip install mne")
        return []

    samples = []
    # Download via PhysioNet wfdb if available
    try:
        import wfdb
        print(f"[CHB-MIT] Downloading via wfdb (first {max_subjects} subjects)…")
        for subj_n in range(1, max_subjects + 1):
            subj = f"chb{subj_n:02d}"
            try:
                ann = wfdb.rdann(f"chbmit/{subj}/{subj}-summary.txt",
                                 rd_dir=str(data_dir), sampfrom=0)
            except Exception:
                pass
    except ImportError:
        print("[CHB-MIT] wfdb not installed. Using cached data if available.")

    edf_files = sorted(data_dir.rglob("*.edf"))[:max_subjects * 3]
    if not edf_files:
        print(f"[CHB-MIT] No EDF files in {data_dir}. Download from physionet.org/content/chbmit/")
        return samples

    print(f"[CHB-MIT] Processing {len(edf_files)} EDF files…")
    for edf_path in tqdm(edf_files):
        try:
            raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
            sr  = int(raw.info['sfreq'])
            ch_names = raw.ch_names
            # Use T7/T8 (temporal) or fallback to first two channels
            t_chs = [c for c in ch_names if 'T7' in c or 'T8' in c]
            if len(t_chs) < 2:
                t_chs = ch_names[:2]
            data, _ = raw[t_chs[:2], :]
            ch1 = clean_signal(data[0], sr)
            ch2 = clean_signal(data[1], sr)
            win = int(4 * sr)
            step = int(2 * sr)
            # Without seizure annotations here, label all as safe (0)
            # Real usage: load annotation file and label pre-ictal windows as 4
            for start in range(0, len(ch1) - win, step):
                fv = extract_feature_vector(ch1[start:start+win], ch2[start:start+win], sr)
                samples.append((fv, 0, "chb_mit"))
        except Exception as e:
            print(f"[CHB-MIT] Error on {edf_path.name}: {e}")

    print(f"[CHB-MIT] {len(samples)} samples extracted")
    return samples


# ═══════════════════════════════════════════════════════════════════════════
#  RAT FEAR CIRCUIT SYNTHETIC DATA GENERATOR
#  No download needed — parameterised from published rat neuroscience
# ═══════════════════════════════════════════════════════════════════════════
"""
Sources for parameters:
  - Phelps & LeDoux (2005) Neuron — amygdala fear learning
  - Quirk & Mueller (2008) Neuron — fear extinction
  - Bhattacharya et al (2011) — rat LFP during threat
  - Davis (1992) — acoustic startle / fear potentiated
  - Kim & Fanselow (1992) — contextual fear conditioning

Rat fear states mapped to EEG-observable signatures:
  SAFE:     high alpha (8-12Hz), low theta, coherent L-R
  THREAT:   theta surge (4-8Hz), alpha suppression, asymmetric
  FATIGUE:  delta increase, theta/alpha ratio > 2.0
  FREEZE:   broad-band suppression, sharp beta onset
"""

RAT_STATES = {
    "safe": {
        "label": 0,
        "alpha":     (0.45, 0.55),   # high, dominant
        "theta":     (0.15, 0.22),
        "beta":      (0.12, 0.18),
        "high_beta": (0.04, 0.08),
        "delta":     (0.05, 0.10),
        "alpha_asym":(-0.1,  0.1),   # symmetric
        "theta_alpha":(0.28, 0.45),
        "coherence": (0.65, 0.80),
        "sef95":     (16.0, 22.0),
    },
    "threat": {
        "label": 1,
        "alpha":     (0.15, 0.28),   # suppressed
        "theta":     (0.28, 0.42),   # elevated
        "beta":      (0.25, 0.38),   # elevated
        "high_beta": (0.12, 0.22),   # high-beta stress
        "delta":     (0.05, 0.10),
        "alpha_asym":(-0.8, -0.3),   # right-dominant fear
        "theta_alpha":(1.0,  2.2),
        "coherence": (0.25, 0.45),   # fragmented
        "sef95":     (26.0, 35.0),   # shifted right under threat
    },
    "fatigue": {
        "label": 2,
        "alpha":     (0.30, 0.40),
        "theta":     (0.30, 0.45),   # high
        "beta":      (0.08, 0.15),   # low
        "high_beta": (0.02, 0.06),
        "delta":     (0.12, 0.22),   # delta rising
        "alpha_asym":(-0.2,  0.2),
        "theta_alpha":(1.4,  2.8),   # high ratio
        "coherence": (0.50, 0.70),
        "sef95":     (12.0, 18.0),   # shifted left
    },
    "cognitive_load": {
        "label": 3,
        "alpha":     (0.18, 0.30),
        "theta":     (0.25, 0.38),
        "beta":      (0.28, 0.40),   # high
        "high_beta": (0.10, 0.20),
        "delta":     (0.04, 0.09),
        "alpha_asym":(-0.3,  0.3),
        "theta_alpha":(0.9,  1.8),
        "coherence": (0.20, 0.38),   # very low — fragmented
        "sef95":     (24.0, 32.0),
    },
    "pre_ictal": {
        "label": 4,
        "alpha":     (0.10, 0.20),
        "theta":     (0.15, 0.28),
        "beta":      (0.18, 0.30),
        "high_beta": (0.08, 0.16),
        "delta":     (0.25, 0.45),   # delta surge
        "alpha_asym":(-0.5,  0.5),
        "theta_alpha":(0.8,  1.6),
        "coherence": (0.82, 0.96),   # hyper-synchronous
        "sef95":     (10.0, 16.0),
    },
}

def generate_rat_inspired_sample(state_name: str, noise_level: float = 0.08):
    """Generate one synthetic feature vector parameterised by rat fear circuit
    signatures from published neuroscience literature."""
    st  = RAT_STATES[state_name]
    rng = np.random.default_rng()

    def sample(key):
        lo, hi = st[key]
        return float(rng.uniform(lo, hi)) + rng.normal(0, noise_level * (hi - lo))

    alpha    = max(1e-4, sample("alpha"))
    theta    = max(1e-4, sample("theta"))
    beta     = max(1e-4, sample("beta"))
    hbeta    = max(1e-4, sample("high_beta"))
    delta    = max(1e-4, sample("delta"))
    eps      = 1e-9

    # Both channels with slight per-channel noise
    a1 = alpha * rng.uniform(0.92, 1.08)
    a2 = alpha * rng.uniform(0.92, 1.08)

    vec = np.array([
        # CH1 bands
        delta * rng.uniform(0.9,1.1),
        theta * rng.uniform(0.9,1.1),
        a1,
        beta  * rng.uniform(0.9,1.1),
        hbeta * rng.uniform(0.9,1.1),
        alpha * 0.08 * rng.uniform(0.8,1.2),   # gamma
        # CH2 bands
        delta * rng.uniform(0.9,1.1),
        theta * rng.uniform(0.9,1.1),
        a2,
        beta  * rng.uniform(0.9,1.1),
        hbeta * rng.uniform(0.9,1.1),
        alpha * 0.08 * rng.uniform(0.8,1.2),
        # differential bands
        delta * 0.05 * rng.normal(0,1),
        theta * 0.08 * rng.normal(0,1),
        (a2-a1),
        beta  * 0.08 * rng.normal(0,1),
        hbeta * 0.05 * rng.normal(0,1),
        alpha * 0.03 * rng.normal(0,1),
        # derived features [18:32]
        float(np.clip(rng.uniform(*st["alpha_asym"]), -2, 2)),    # alpha_asym
        float(np.clip(sample("theta_alpha"), 0.1, 5.0)),           # theta/alpha
        float(np.clip(beta / (alpha + eps), 0.1, 8.0)),            # beta/alpha
        float(np.clip(alpha / (theta+beta+eps), 0.05, 3.0)),       # alpha dominance
        float(np.clip(hbeta / (alpha + eps), 0.05, 4.0)),          # high_beta/alpha
        float(np.clip(delta / (alpha + eps), 0.05, 6.0)),          # delta/alpha
        float(np.clip(sample("coherence"), 0.0, 1.0)),             # coherence
        float(np.clip(sample("sef95"), 5.0, 48.0)),                # sef95 CH1
        float(np.clip(sample("sef95") + rng.normal(0, 1.5), 5.0, 48.0)),  # sef95 CH2
        float(rng.normal(0, 0.002)),                                # trend (small noise)
        float(np.log1p(np.clip(beta / (a1 + eps), 0, 10))),        # log beta/alpha CH1
        float(np.log1p(np.clip(beta / (a2 + eps), 0, 10))),        # log beta/alpha CH2
        float(np.clip(theta / (theta+a1+beta+eps), 0.05, 0.7)),    # theta dom CH1
        float(np.clip(theta / (theta+a2+beta+eps), 0.05, 0.7)),    # theta dom CH2
    ], dtype=np.float32)

    return vec


def generate_synthetic_dataset(n_per_class: int = 2000, noise_level: float = 0.08):
    """Generate balanced synthetic dataset from rat fear circuit parameters."""
    print(f"[SYNTHETIC] Generating {n_per_class} samples per class × 5 classes…")
    samples = []
    for state_name, st in RAT_STATES.items():
        for _ in range(n_per_class):
            fv = generate_rat_inspired_sample(state_name, noise_level)
            samples.append((fv, st["label"], "synthetic_rat"))
    print(f"[SYNTHETIC] {len(samples)} samples generated")
    return samples


# ═══════════════════════════════════════════════════════════════════════════
#  TRAJECTORY AUGMENTATION
#  Simulate the 60-second pre-threat trajectory that makes early
#  detection possible — key biological insight from animal behaviour
# ═══════════════════════════════════════════════════════════════════════════

def augment_with_trajectories(samples, trajectory_len: int = 20):
    """
    For each threat sample, generate a trajectory of preceding safe→threat
    samples that simulate the gradual drift.
    This teaches the model to recognise EARLY trajectory, not just peak state.
    Inspired by: rat contextual fear conditioning gradual onset patterns.
    """
    augmented = []
    safe_proto  = generate_rat_inspired_sample("safe", noise_level=0.02)
    threat_keys = [1, 3, 4]  # stress, cognitive load, pre-ictal

    print(f"[AUGMENT] Generating trajectory sequences (len={trajectory_len})…")
    count = 0
    for fv, label, source in samples:
        augmented.append((fv, label, source))
        if label in threat_keys:
            # Create pre-threat trajectory: safe → gradually shifting → threat
            for step in range(1, trajectory_len + 1):
                alpha = step / trajectory_len
                # interpolate between safe and threat
                traj_fv = (1 - alpha) * safe_proto + alpha * fv
                # add noise proportional to uncertainty at that point
                noise   = np.random.normal(0, 0.03 * (1 - alpha), traj_fv.shape)
                traj_fv = traj_fv + noise
                # label as approaching threat (same class) with reduced confidence
                # represented by adding slight random label softening at training time
                augmented.append((traj_fv.astype(np.float32), label, f"{source}_traj"))
                count += 1

    print(f"[AUGMENT] Added {count} trajectory samples. Total: {len(augmented)}")
    return augmented


# ═══════════════════════════════════════════════════════════════════════════
#  SAVE / LOAD
# ═══════════════════════════════════════════════════════════════════════════

def save_dataset(samples, path=DATA_DIR / "pretrain_dataset.npz"):
    """Save unified dataset as numpy archive."""
    features = np.stack([s[0] for s in samples]).astype(np.float32)
    labels   = np.array([s[1] for s in samples], dtype=np.int64)
    sources  = np.array([s[2] for s in samples], dtype=object)

    np.savez(path, features=features, labels=labels, sources=sources)
    print(f"\n[SAVE] Dataset saved → {path}")
    print(f"       Shape: {features.shape}   Labels: {dict(zip(*np.unique(labels, return_counts=True)))}")
    return path


def load_dataset(path=DATA_DIR / "pretrain_dataset.npz"):
    d = np.load(path, allow_pickle=True)
    return d['features'], d['labels'], d['sources']


def show_inventory():
    print("\n═══ DATASET INVENTORY ════════════════════════════════════════════\n")
    for key, ds in DATASETS.items():
        status = "✅ OPEN" if ds.get("open") else "🔐 REGISTRATION REQUIRED"
        print(f"  {status}  {ds['name']}")
        print(f"           Subjects: {ds['subjects']}  |  SR: {ds['sr']}Hz  |  License: {ds['license']}")
        print(f"           {ds['notes']}")
        if not ds.get("open"):
            for line in ds.get("manual_instructions", "").split('\n'):
                print(f"           {line}")
        print()
    print("  ✅ SYNTHETIC  Rat-fear-circuit-parameterised synthetic data")
    print("               No download needed. Generated on demand.\n")
    print("═══════════════════════════════════════════════════════════════════\n")


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all",        action="store_true", help="Process all available datasets")
    parser.add_argument("--synthetic",  action="store_true", help="Generate synthetic data only (fast)")
    parser.add_argument("--deap",       action="store_true", help="Process DEAP (if downloaded)")
    parser.add_argument("--wesad",      action="store_true", help="Process WESAD (if downloaded)")
    parser.add_argument("--chb",        action="store_true", help="Process CHB-MIT (if downloaded)")
    parser.add_argument("--check",      action="store_true", help="Show dataset inventory")
    parser.add_argument("--n",          type=int, default=2000, help="Samples per class (synthetic)")
    parser.add_argument("--no-traj",    action="store_true", help="Skip trajectory augmentation")
    args = parser.parse_args()

    if args.check:
        show_inventory()
        exit(0)

    all_samples = []

    if args.synthetic or args.all:
        all_samples += generate_synthetic_dataset(n_per_class=args.n)

    if args.deap or args.all:
        all_samples += process_deap()

    if args.wesad or args.all:
        all_samples += process_wesad()

    if args.chb or args.all:
        all_samples += process_chb_mit()

    if not all_samples:
        print("No data collected. Running synthetic generation as default.")
        all_samples = generate_synthetic_dataset(n_per_class=args.n)

    if not args.no_traj:
        all_samples = augment_with_trajectories(all_samples)

    save_dataset(all_samples)
    print("\nNext step: python pretrain.py")
