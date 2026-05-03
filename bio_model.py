"""
bio_model.py — Bio-inspired danger detection neural network.

Architecture mirrors the rat fear circuit — the most efficient
threat-detection neural architecture in mammalian neuroscience:

  Input features (32-dim)
       ↓
  HIPPOCAMPUS MODULE   — contextual memory (Transformer)
  Biological basis: rat hippocampus stores WHERE+WHEN threat occurred.
  Encoding: attends over recent history to recognise trajectory patterns.
       ↓
  AMYGDALA MODULE      — fast threat pattern matcher (LSTM)
  Biological basis: rat amygdala fires in <50ms, before cortex is informed.
  Encoding: stateful sequence model, learns temporal danger dynamics.
       ↓
  PAG FAST-PATH        — immediate early-warning output (feedforward)
  Biological basis: periaqueductal gray executes freeze response
  before conscious processing completes.
  Output: P(danger NOW) — fires even with low confidence.
       ↓
  CORTEX MODULE        — full classification (deep MLP)
  Biological basis: prefrontal cortex provides deliberate assessment.
  Output: P(danger type), ETA, confidence.

Additional bio-inspired components:
  PersonalFewShotUpdater — rat single-trial fear learning
  CollectiveAggregator   — starling murmuration / alarm pheromone
  BearsNoseNormalizer    — bear olfactory feature scaling heuristic
"""

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_DIM  = 32    # must match dataset_prep.extract_feature_vector
NUM_CLASSES  = 5     # safe, stress, fatigue, cognitive_load, pre_ictal
HIDDEN_DIM   = 128
HISTORY_LEN  = 120   # timesteps kept in hippocampus context (60s @ 0.5s/step)
MODEL_PATH   = Path("data/rat_fear_model.pt")
PERSONAL_PATH = Path("data/personal_model.pt")

LABEL_NAMES = {
    0: "SAFE",
    1: "ACUTE STRESS / THREAT RESPONSE",
    2: "FATIGUE / MICROSLEEP RISK",
    3: "COGNITIVE OVERLOAD",
    4: "NEUROLOGICAL ANOMALY / PRE-SEIZURE",
}

LABEL_COLORS = {
    0: "#00e87a",
    1: "#ff3b3b",
    2: "#ffb020",
    3: "#ff8020",
    4: "#ff2200",
}

LABEL_ETA = {0: None, 1: 15, 2: 45, 3: 30, 4: 5}


# ═══════════════════════════════════════════════════════════════════════════
#  BEAR'S NOSE NORMALIZER
#  Bears have 350× human olfactory sensitivity.
#  Their olfactory bulb normalises signals across 7 orders of magnitude.
#  We apply the same log-compression + channel-wise scaling here —
#  makes the model robust to huge variance in absolute power values
#  between individuals and sessions.
# ═══════════════════════════════════════════════════════════════════════════
class BearsNoseNormalizer(nn.Module):
    """Log-compress + learned per-feature scaling.
    Mimics the bear olfactory bulb's dynamic range compression.
    """
    def __init__(self, n_features: int = FEATURE_DIM):
        super().__init__()
        self.scale  = nn.Parameter(torch.ones(n_features))
        self.bias   = nn.Parameter(torch.zeros(n_features))
        self.eps    = 1e-6

    def forward(self, x):
        # Log-compress positive features (band powers)
        # Leave ratio/asymmetry features (can be negative) untouched
        x_log = torch.sign(x) * torch.log1p(torch.abs(x) + self.eps)
        return x_log * self.scale + self.bias


# ═══════════════════════════════════════════════════════════════════════════
#  HIPPOCAMPUS MODULE — contextual threat memory
#  Rat hippocampus: encodes context (place + time) of threat events.
#  Here: attends over recent feature history to detect trajectory patterns.
# ═══════════════════════════════════════════════════════════════════════════
class HippocampusModule(nn.Module):
    def __init__(self, d_model=HIDDEN_DIM, nhead=4, n_layers=2, max_seq=HISTORY_LEN):
        super().__init__()
        self.input_proj = nn.Linear(FEATURE_DIM, d_model)
        self.pos_embed  = nn.Embedding(max_seq, d_model)
        encoder_layer   = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_proj    = nn.Linear(d_model, d_model)

    def forward(self, x_seq):
        """
        x_seq: (batch, seq_len, FEATURE_DIM)
        Returns: (batch, HIDDEN_DIM) — context-enriched encoding
        """
        B, S, _ = x_seq.shape
        pos = torch.arange(S, device=x_seq.device).unsqueeze(0)
        h   = self.input_proj(x_seq) + self.pos_embed(pos)
        h   = self.transformer(h)
        # Use last timestep as context summary (most recent state)
        return self.out_proj(h[:, -1, :])


# ═══════════════════════════════════════════════════════════════════════════
#  AMYGDALA MODULE — fast pattern matcher
#  Rat amygdala: fires before cortex, pattern-matches against fear memories.
#  LSTM retains hidden state across calls — stateful like the real amygdala.
# ═══════════════════════════════════════════════════════════════════════════
class AmygdalaModule(nn.Module):
    def __init__(self, input_dim=FEATURE_DIM + HIDDEN_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        self.out = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_fused, hidden=None):
        """
        x_fused: (batch, seq_len, input_dim)
        Returns: output (batch, hidden_dim), hidden state
        """
        out, hidden = self.lstm(x_fused, hidden)
        return self.out(out[:, -1, :]), hidden


# ═══════════════════════════════════════════════════════════════════════════
#  PAG FAST-PATH — immediate threat response
#  Rat PAG: executes freeze/flee BEFORE cortex finishes processing.
#  This module outputs a binary danger signal on minimal information —
#  fires early with low threshold, many false positives tolerated here.
# ═══════════════════════════════════════════════════════════════════════════
class PAGFastPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),   # single P(danger) output
        )

    def forward(self, x_current):
        """
        x_current: (batch, FEATURE_DIM) — just current timestep
        Returns: (batch, 1) — P(any danger present)
        Fast path — deliberately simple, low latency.
        """
        return torch.sigmoid(self.net(x_current))


# ═══════════════════════════════════════════════════════════════════════════
#  CORTEX MODULE — full deliberate classification
#  Slow but accurate. Integrates hippocampus context + amygdala pattern.
# ═══════════════════════════════════════════════════════════════════════════
class CortexModule(nn.Module):
    def __init__(self, input_dim=HIDDEN_DIM * 2 + FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        # Multi-head outputs — one per prediction horizon
        self.head_class = nn.Linear(64, NUM_CLASSES)   # danger type
        self.head_eta   = nn.Linear(64, 4)             # ETA: 10/30/60/120s
        self.head_conf  = nn.Linear(64, 1)             # confidence

    def forward(self, hippo_ctx, amyg_out, x_current):
        fused = torch.cat([hippo_ctx, amyg_out, x_current], dim=-1)
        h     = self.net(fused)
        return (
            self.head_class(h),             # logits (batch, NUM_CLASSES)
            torch.sigmoid(self.head_eta(h)),  # ETAs   (batch, 4)
            torch.sigmoid(self.head_conf(h)), # conf   (batch, 1)
        )


# ═══════════════════════════════════════════════════════════════════════════
#  RAT FEAR CIRCUIT — full model
# ═══════════════════════════════════════════════════════════════════════════
class RatFearCircuitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalizer  = BearsNoseNormalizer(FEATURE_DIM)
        self.hippocampus = HippocampusModule()
        self.amygdala    = AmygdalaModule(FEATURE_DIM + HIDDEN_DIM, HIDDEN_DIM)
        self.pag         = PAGFastPath()
        self.cortex      = CortexModule(HIDDEN_DIM * 2 + FEATURE_DIM)

        # AMYGDALA HIDDEN STATE — persists between forward calls
        # This is the biological "fear memory" that accumulates
        self._amyg_hidden = None

    def reset_hidden(self):
        """Call at start of new session / new subject."""
        self._amyg_hidden = None

    def forward(self, x_seq):
        """
        x_seq: (batch, seq_len, FEATURE_DIM) — recent history + current
        Returns dict of outputs.
        """
        # 1. Normalise (bear's nose dynamic range compression)
        B, S, nfeat = x_seq.shape
        x_flat  = x_seq.view(B * S, nfeat)
        x_norm  = self.normalizer(x_flat).view(B, S, nfeat)

        # 2. Hippocampus — contextual memory over full sequence
        hippo_ctx = self.hippocampus(x_norm)          # (B, HIDDEN_DIM)

        # 3. PAG fast-path — fires on current step only (low latency)
        x_current = x_norm[:, -1, :]                   # most recent timestep
        pag_out   = self.pag(x_current)                # (B, 1)

        # 4. Amygdala — fuse current features + hippocampus context, stateful
        fused = torch.cat(
            [x_norm, hippo_ctx.unsqueeze(1).expand(-1, S, -1)],
            dim=-1
        )
        amyg_out, self._amyg_hidden = self.amygdala(
            fused,
            self._amyg_hidden if self._amyg_hidden is None else
            tuple(h.detach() for h in self._amyg_hidden)
        )

        # 5. Cortex — full classification
        class_logits, eta_probs, confidence = self.cortex(
            hippo_ctx, amyg_out, x_current
        )

        return {
            "class_logits":  class_logits,   # (B, NUM_CLASSES) — raw
            "class_probs":   F.softmax(class_logits, dim=-1),
            "pag_danger":    pag_out,        # (B, 1) — fast-path P(danger)
            "eta_probs":     eta_probs,      # (B, 4) — P(danger in 10/30/60/120s)
            "confidence":    confidence,     # (B, 1)
        }

    def predict(self, feature_history: np.ndarray) -> dict:
        """
        Inference-only call.
        feature_history: np.ndarray of shape (seq_len, FEATURE_DIM)
        Returns human-readable assessment dict.
        """
        self.eval()
        with torch.no_grad():
            x = torch.from_numpy(feature_history).float().unsqueeze(0)
            out = self.forward(x)

        probs     = out["class_probs"][0].numpy()
        pag       = float(out["pag_danger"][0, 0])
        eta_probs = out["eta_probs"][0].numpy()
        conf      = float(out["confidence"][0, 0])

        pred_class = int(np.argmax(probs))
        pred_prob  = float(probs[pred_class])

        # PAG OVERRIDE — if fast-path fires above threshold,
        # escalate even if cortex hasn't reached high confidence
        # This is the biological "freeze before thinking" mechanism
        pag_threshold = 0.65
        if pag > pag_threshold and pred_class == 0:
            # PAG says danger, cortex says safe — escalate to stress
            pred_class = 1
            pred_prob  = pag * 0.7
            conf       = pag * 0.6

        # ETA from multi-horizon heads
        eta_horizons = [10, 30, 60, 120]
        eta_seconds  = None
        for horizon, p in zip(eta_horizons, eta_probs):
            if p > 0.5:
                eta_seconds = horizon
                break

        return {
            "danger_type":   LABEL_NAMES[pred_class],
            "danger_level":  round(pred_prob, 3),
            "confidence":    round(conf, 3),
            "pag_signal":    round(pag, 3),
            "eta_seconds":   eta_seconds,
            "all_probs":     {LABEL_NAMES[i]: round(float(p), 3) for i, p in enumerate(probs)},
            "color":         LABEL_COLORS[pred_class],
            "icon":          ["✓", "!", "~", "○", "⚠"][pred_class],
            "indicators":    _build_indicators(probs, pag, eta_probs),
        }


def _build_indicators(probs, pag, eta_probs) -> list:
    indicators = []
    for cls_idx, prob in enumerate(probs):
        if prob > 0.15 and cls_idx != 0:
            indicators.append(f"{LABEL_NAMES[cls_idx]}: {prob*100:.0f}%")
    if pag > 0.65:
        indicators.append(f"PAG fast-path alert: {pag*100:.0f}% (pre-conscious signal)")
    for h, p in zip([10, 30, 60, 120], eta_probs):
        if p > 0.5:
            indicators.append(f"Danger probable within {h}s (P={p*100:.0f}%)")
            break
    return indicators[:4] if indicators else ["All indicators within normal parameters"]


# ═══════════════════════════════════════════════════════════════════════════
#  PERSONAL FEW-SHOT UPDATER
#  Rat single-trial fear learning: one exposure → lifetime memory.
#  Here: update personal model from as few as 5–10 confirmed events.
#  Uses prototypical network approach — stores class prototypes,
#  updates them with each new confirmed example.
# ═══════════════════════════════════════════════════════════════════════════
class PersonalFewShotUpdater:
    """
    Maintains personal class prototypes in feature space.
    Blends base model predictions with personal prototype distances.
    No gradient updates needed — pure nearest-prototype inference.
    """
    def __init__(self, n_classes=NUM_CLASSES, feature_dim=FEATURE_DIM,
                 memory_per_class=20):
        self.n_classes        = n_classes
        self.feature_dim      = feature_dim
        self.memory_per_class = memory_per_class

        # Personal episodic memory — like rat hippocampus
        self.memories: Dict[int, List[np.ndarray]] = {i: [] for i in range(n_classes)}
        self.prototypes: Optional[np.ndarray] = None   # (n_classes, feature_dim)

    def add_example(self, feature_vec: np.ndarray, label: int):
        """Add one confirmed example — update personal prototype."""
        mem = self.memories[label]
        mem.append(feature_vec.copy())
        if len(mem) > self.memory_per_class:
            mem.pop(0)  # remove oldest (sliding window memory)
        self._recompute_prototypes()

    def _recompute_prototypes(self):
        self.prototypes = np.zeros((self.n_classes, self.feature_dim), dtype=np.float32)
        for i in range(self.n_classes):
            if self.memories[i]:
                self.prototypes[i] = np.mean(self.memories[i], axis=0)

    def adjust_probs(self, base_probs: np.ndarray,
                     current_vec: np.ndarray,
                     blend_weight: float = 0.35) -> np.ndarray:
        """
        Blend base model probabilities with personal prototype distances.
        blend_weight increases as more personal examples are collected.
        """
        if self.prototypes is None:
            return base_probs
        n_personal = sum(len(m) for m in self.memories.values())
        if n_personal < 5:
            return base_probs  # not enough personal data yet

        # Euclidean distance to each personal prototype
        dists = np.linalg.norm(self.prototypes - current_vec, axis=1)
        inv   = np.exp(-dists * 2.0)
        personal_probs = inv / (inv.sum() + 1e-9)

        # Increase personal weight as more examples accumulate
        actual_weight = min(blend_weight * (n_personal / 20.0), 0.6)
        return (1 - actual_weight) * base_probs + actual_weight * personal_probs

    def n_examples(self) -> int:
        return sum(len(m) for m in self.memories.values())

    def save(self, path=PERSONAL_PATH):
        data = {
            "memories":  {str(k): [v.tolist() for v in vs]
                          for k, vs in self.memories.items()},
            "prototypes": self.prototypes.tolist() if self.prototypes is not None else None,
        }
        with open(path, 'w') as f:
            json.dump(data, f)

    def load(self, path=PERSONAL_PATH):
        if not Path(path).exists():
            return
        with open(path) as f:
            data = json.load(f)
        self.memories = {int(k): [np.array(v, dtype=np.float32) for v in vs]
                         for k, vs in data["memories"].items()}
        if data["prototypes"]:
            self.prototypes = np.array(data["prototypes"], dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
#  COLLECTIVE SENSING AGGREGATOR
#  Starling murmuration / alarm pheromone principle:
#  no individual needs to reach threshold — collective signal does.
#  Each peer's assessment updates local danger prior.
# ═══════════════════════════════════════════════════════════════════════════
class CollectiveAggregator:
    """
    Aggregates danger assessments from nearby peers (squad members).
    Implements the alarm-pheromone propagation model:
      If K out of N peers show elevated danger signal,
      local danger prior is elevated proportionally.
    """
    def __init__(self, decay: float = 0.85, max_peers: int = 8):
        self.decay     = decay          # signal decay per step (like pheromone decay)
        self.max_peers = max_peers
        self.peer_signals: Dict[str, float] = {}   # peer_id → danger_level

    def update_peer(self, peer_id: str, danger_level: float):
        self.peer_signals[peer_id] = danger_level

    def decay_signals(self):
        """Call every timestep — pheromone fades over time."""
        for k in list(self.peer_signals.keys()):
            self.peer_signals[k] *= self.decay
            if self.peer_signals[k] < 0.02:
                del self.peer_signals[k]

    def collective_prior(self) -> float:
        """
        Returns collective danger prior from peers.
        Modelled on ant colony alarm pheromone concentration.
        """
        if not self.peer_signals:
            return 0.0
        signals = list(self.peer_signals.values())
        n       = len(signals)
        # Weighted: more peers + higher individual signals = stronger prior
        avg_sig = np.mean(signals)
        # Statistical amplification: P(at least one peer correct)
        # = 1 - P(all peers wrong)
        p_collective = 1.0 - np.prod([1.0 - s for s in signals])
        return float(np.clip((avg_sig + p_collective) / 2, 0, 1))

    def adjust_assessment(self, assessment: dict) -> dict:
        """Elevate danger level if collective prior is high."""
        prior = self.collective_prior()
        if prior > 0.3:
            new_level = min(1.0, assessment["danger_level"] + prior * 0.4)
            assessment = dict(assessment)
            assessment["danger_level"] = round(new_level, 3)
            if prior > 0.5 and assessment["danger_type"] == "SAFE":
                assessment["danger_type"] = "ACUTE STRESS / THREAT RESPONSE"
                assessment["color"]       = LABEL_COLORS[1]
                assessment["indicators"]  = [
                    f"Collective squad signal: {prior*100:.0f}% ({len(self.peer_signals)} peers)"
                ] + assessment.get("indicators", [])
        return assessment


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL UTILITIES
# ═══════════════════════════════════════════════════════════════════════════
def build_model() -> RatFearCircuitModel:
    return RatFearCircuitModel()


def save_model(model: RatFearCircuitModel, path=MODEL_PATH):
    Path(path).parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[MODEL] Saved → {path}")


def load_model(path=MODEL_PATH) -> Optional[RatFearCircuitModel]:
    if not Path(path).exists():
        return None
    model = build_model()
    model.load_state_dict(torch.load(path, map_location='cpu'))
    model.eval()
    print(f"[MODEL] Loaded from {path}")
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
