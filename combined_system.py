#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════╗
║  UNIFIED BIOSENSOR DANGER SYSTEM                                        ║
║  OpenBCI Ganglion · Rat Fear Circuit AI · BeeHive Collective            ║
║  Personal → Squad → Area-wide threat detection                          ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  LAYER 1 — PERSONAL (Rat Fear Circuit)                                  ║
║    EEG behind ear → 32-dim features → Transformer+LSTM → danger state   ║
║    Lead time: 15–90 seconds from personal signal trajectory              ║
║                                                                          ║
║  LAYER 2 — SQUAD (Alarm Pheromone / Starling)                           ║
║    8 wearers on BLE mesh → collective signal aggregation                 ║
║    Detects threats no individual reaches threshold for alone             ║
║    Lead time: +30–60s vs individual detection                            ║
║                                                                          ║
║  LAYER 3 — AREA (BeeHive Intelligence)                                  ║
║    N wearers across miles → quorum sensing → waggle-dance direction      ║
║    Detects approach direction, speed, scale of threat wave               ║
║    Lead time: minutes to hours depending on network scale                ║
║                                                                          ║
║  ACTION ENGINE                                                           ║
║    Combines all three layers → tiered actionable recommendations         ║
║    NORMAL → HEIGHTEN → SCOUT → DEFEND → MOBILISE → EVACUATE             ║
║                                                                          ║
║  Run:                                                                    ║
║    python combined_system.py              # native BLE Ganglion          ║
║    python combined_system.py --synthetic  # no hardware needed           ║
║    python combined_system.py --demo       # simulate full squad+hive     ║
║                                                                          ║
║  Dashboard: http://localhost:5000                                        ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import argparse, json, logging, math, os, random, socket, threading, time
from collections import deque
from pathlib import Path

import numpy as np
from flask import Flask
from flask_socketio import SocketIO
from scipy.signal import welch, butter, sosfilt, iirnotch, coherence, lfilter
from scipy.stats import zscore

# ── BrainFlow ─────────────────────────────────────────────────────────────────
from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

# ── Optional: pre-trained AI model ────────────────────────────────────────────
try:
    from bio_model import (
        RatFearCircuitModel, load_model as _load_bio,
        PersonalFewShotUpdater, LABEL_NAMES, LABEL_COLORS, MODEL_PATH
    )
    from pretrain import load_scaler_params, apply_scaler
    _AI_AVAILABLE = True
except ImportError:
    _AI_AVAILABLE = False

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("BIO-SYSTEM")

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
BOARD_ID     = BoardIds.GANGLION_NATIVE_BOARD.value
SAMPLE_RATE  = BoardShim.get_sampling_rate(BOARD_ID)
WINDOW_SEC   = 4.0
WIN_SAMPLES  = int(WINDOW_SEC * SAMPLE_RATE)
WIN_LONG     = int(60 * SAMPLE_RATE)
UPDATE_EVERY = 0.5
NOTCH_HZ     = 50.0
LEFT_CH      = 1   # TP9  — behind left ear
RIGHT_CH     = 2   # TP10 — above/behind ear

BANDS = {
    "delta":     (1.0,  4.0),
    "theta":     (4.0,  7.5),
    "alpha":     (8.0, 13.0),
    "beta":      (13.0, 30.0),
    "high_beta": (20.0, 30.0),
    "gamma":     (30.0, 45.0),
}

# ═══════════════════════════════════════════════════════════════════════════════
#  SIGNAL PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
def clean(sig, sr=SAMPLE_RATE, notch=NOTCH_HZ):
    x = sig.copy().astype(np.float64)
    x -= np.mean(x)
    t  = np.arange(len(x))
    x -= np.polyval(np.polyfit(t, x, 1), t)
    nyq = sr / 2.0
    f0  = notch / nyq
    if f0 < 1.0:
        b_n, a_n = iirnotch(f0, Q=35.0)
        x = lfilter(b_n, a_n, x)
    sos = butter(4, [1.0/nyq, min(40., nyq-1)/nyq], btype='band', output='sos')
    return sosfilt(sos, x)

def band_power(sig, lo, hi, sr=SAMPLE_RATE):
    if len(sig) < sr:
        return 1e-9
    nperseg = min(len(sig), int(sr * 2))
    f, p = welch(sig, fs=sr, nperseg=nperseg, noverlap=nperseg//2,
                 window='hann', detrend='linear')
    idx = (f >= lo) & (f <= hi)
    return float(np.trapz(p[idx], f[idx])) if idx.any() else 1e-9

def extract_features(ch1, ch2, sr=SAMPLE_RATE):
    """Extract 32-dim feature vector from 2 EEG channels."""
    eps = 1e-9
    diff = ch2 - ch1
    def _bands(s):
        return [band_power(s, lo, hi, sr) for lo, hi in BANDS.values()]
    b1, b2, bd = _bands(ch1), _bands(ch2), _bands(diff)
    a1, a2     = b1[2], b2[2]
    t1, t2     = b1[1], b2[1]
    bt1, bt2   = b1[3], b2[3]
    hb1, hb2   = b1[4], b2[4]
    d1, d2     = b1[0], b2[0]
    avg_a = (a1+a2)/2 + eps
    avg_t = (t1+t2)/2
    avg_b = (bt1+bt2)/2
    avg_d = (d1+d2)/2
    _, coh_arr = coherence(ch1, ch2, fs=sr, nperseg=min(len(ch1), sr))
    al, ah = int(BANDS["alpha"][0]*2), int(BANDS["alpha"][1]*2)
    coh_a = float(np.mean(coh_arr[al:min(ah, len(coh_arr))]))
    def sef95(s):
        nperseg = min(len(s), int(sr*2))
        f2, p2 = welch(s, fs=sr, nperseg=nperseg, window='hann', detrend='linear')
        cum = np.cumsum(p2 * np.gradient(f2))
        idx = np.searchsorted(cum/(cum[-1]+eps), 0.95)
        return float(f2[min(idx, len(f2)-1)])
    return np.array(b1 + b2 + bd + [
        math.log(a2+eps) - math.log(a1+eps),   # alpha asymmetry
        avg_t / avg_a,                           # theta/alpha
        avg_b / avg_a,                           # beta/alpha
        avg_a / (avg_t+avg_b+eps),               # alpha dominance
        ((hb1+hb2)/2) / avg_a,                  # high_beta/alpha
        avg_d / avg_a,                           # delta/alpha
        coh_a,                                   # coherence
        sef95(ch1), sef95(ch2),                  # spectral edge
        0.0,                                     # trend (filled live)
        math.log1p(bt1/(a1+eps)),
        math.log1p(bt2/(a2+eps)),
        t1/(t1+a1+bt1+eps),
        t2/(t2+a2+bt2+eps),
    ], dtype=np.float32)

# ═══════════════════════════════════════════════════════════════════════════════
#  DANGER TAXONOMY
# ═══════════════════════════════════════════════════════════════════════════════
class State:
    SAFE      = "SAFE"
    STRESS    = "ACUTE STRESS / THREAT"
    FATIGUE   = "FATIGUE / MICROSLEEP"
    OVERLOAD  = "COGNITIVE OVERLOAD"
    NEURO     = "NEUROLOGICAL ANOMALY"

STATE_META = {
    State.SAFE:    {"color":"#00e87a","icon":"✓","urgency":0},
    State.STRESS:  {"color":"#ff3b3b","icon":"!","urgency":4},
    State.FATIGUE: {"color":"#ffb020","icon":"~","urgency":2},
    State.OVERLOAD:{"color":"#ff8020","icon":"○","urgency":2},
    State.NEURO:   {"color":"#ff2200","icon":"⚠","urgency":5},
}

# ═══════════════════════════════════════════════════════════════════════════════
#  RULE-BASED CLASSIFIER  (fallback when AI model not trained)
# ═══════════════════════════════════════════════════════════════════════════════
def rule_classify(fv, history, baseline):
    eps = 1e-9
    a_avg = (fv[2]+fv[8])/2 + eps
    t_avg = (fv[1]+fv[7])/2
    b_avg = (fv[3]+fv[9])/2
    d_avg = (fv[0]+fv[6])/2
    coh   = fv[24]
    asym  = fv[18]
    tar   = fv[19]   # theta/alpha
    bar   = fv[20]   # beta/alpha
    base_a = baseline.get("alpha", a_avg)
    sup   = max(0., (base_a - a_avg) / base_a)

    scores = {}
    scores[State.STRESS]   = min(0.4*min(sup/0.35,1) + 0.3*min(max(0,-asym-0.3)/0.5,1) + 0.3*min((bar-1.5)/1.5,1), 1.0)
    scores[State.FATIGUE]  = min(0.5*min((tar-1.0)/1.5,1) + 0.3*(1-min(sup/0.5,1)) + 0.2*min(d_avg/(a_avg+eps),1), 1.0)
    scores[State.OVERLOAD] = min(0.5*min((bar-1.5)/1.5,1)*min((tar-0.8)/1.2,1) + 0.3*(1-coh)*2, 1.0)
    scores[State.NEURO]    = min(0.5*min(d_avg/(a_avg+eps)/3,1) + 0.5*min(coh/0.88,1), 1.0)

    # trajectory bonus — slope of theta/alpha over last 30 steps
    if len(history) >= 10:
        tars = [h[19] for h in list(history)[-15:]]
        slope = np.polyfit(range(len(tars)), tars, 1)[0]
        if slope > 0.04:
            scores[State.FATIGUE] = min(scores[State.FATIGUE] + 0.2, 1.0)
        if slope > 0.06:
            scores[State.STRESS]  = min(scores[State.STRESS]  + 0.15, 1.0)

    best, bval = max(scores.items(), key=lambda x: x[1])
    if bval < 0.20:
        return State.SAFE, 0.0, 0.88, None, ["All parameters within normal range (rule-based)"]
    reasons = {
        State.STRESS:  [f"Alpha suppressed {sup*100:.0f}%", f"β/α={bar:.2f}", f"FAA={asym:.2f}"],
        State.FATIGUE: [f"θ/α={tar:.2f} (fatigue >1.2)", "Theta trajectory rising"],
        State.OVERLOAD:[f"β/α={bar:.2f} + coherence={coh:.2f}", "Fragmented processing"],
        State.NEURO:   [f"Delta surge: {d_avg/a_avg:.2f}×alpha", f"Coherence={coh:.2f}"],
    }
    eta = 60 if bval < 0.4 else 30 if bval < 0.6 else 10 if bval < 0.8 else 0
    return best, round(bval, 3), round(min(bval+0.15, 1.0), 3), eta, reasons.get(best, [])


# ═══════════════════════════════════════════════════════════════════════════════
#  AI MODEL WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════
class AIClassifier:
    SEQ = 20
    def __init__(self):
        self.model    = None
        self.personal = None
        self.sm, self.ss = None, None
        self.hist     = deque(maxlen=self.SEQ)
        self.ready    = False
        if _AI_AVAILABLE:
            try:
                self.model = _load_bio()
                if self.model:
                    self.personal = PersonalFewShotUpdater()
                    self.personal.load()
                    self.sm, self.ss = load_scaler_params()
                    self.ready = True
                    log.info(f"AI model loaded  personal_examples={self.personal.n_examples()}")
                else:
                    log.info("No trained weights — using rule-based. Run: python pretrain.py")
            except Exception as e:
                log.warning(f"AI load failed: {e}")

    def push(self, fv):
        x = fv.copy()
        if self.sm is not None:
            x = apply_scaler(x, self.sm, self.ss)
        self.hist.append(x.astype(np.float32))

    def classify(self, fv):
        if not self.ready or len(self.hist) < self.SEQ:
            return None
        import numpy as np
        hist = np.stack(list(self.hist))
        r = self.model.predict(hist)
        if self.personal and self.personal.n_examples() >= 5:
            from bio_model import LABEL_NAMES, LABEL_COLORS, LABEL_ETA
            base = np.array(list(r["all_probs"].values()))
            adj  = self.personal.adjust_probs(base, hist[-1])
            best = int(np.argmax(adj))
            r = dict(r)
            r["danger_type"]  = LABEL_NAMES[best]
            r["danger_level"] = round(float(adj[best]), 3)
            r["color"]        = LABEL_COLORS[best]
            r["eta_seconds"]  = LABEL_ETA[best]
        return r


# ═══════════════════════════════════════════════════════════════════════════════
#  LAYER 2 — SQUAD COLLECTIVE  (alarm pheromone / starling)
# ═══════════════════════════════════════════════════════════════════════════════
class SquadLayer:
    """
    Models alarm-pheromone propagation across a squad.
    Each member's danger signal contributes to a collective prior.
    Statistical amplification: weak individual signals → strong collective signal.
    Biological basis: rat alarm pheromone, starling murmuration.
    """
    def __init__(self, decay=0.88, quorum=3):
        self.members  = {}   # id → {level, ts, name}
        self.decay    = decay
        self.quorum   = quorum   # min members above threshold for squad alert

    def update(self, member_id, level, name=""):
        self.members[member_id] = {"level": level, "ts": time.time(), "name": name or member_id}

    def tick(self):
        now = time.time()
        for mid in list(self.members):
            age = now - self.members[mid]["ts"]
            self.members[mid]["level"] *= (self.decay ** age)
            if self.members[mid]["level"] < 0.02:
                del self.members[mid]

    def collective_danger(self):
        if not self.members:
            return 0.0, 0
        levels = [m["level"] for m in self.members.values()]
        above  = sum(1 for l in levels if l > 0.35)
        # alarm-pheromone concentration model
        p_collective = 1.0 - np.prod([1.0 - l for l in levels])
        avg          = np.mean(levels)
        score        = float(np.clip((avg + p_collective) / 2, 0, 1))
        return score, above

    def roster(self):
        return [{"id":k,"name":v["name"],"level":round(v["level"],3)}
                for k,v in self.members.items()]


# ═══════════════════════════════════════════════════════════════════════════════
#  LAYER 3 — BEEHIVE INTELLIGENCE  (area-wide, miles scale)
#  Biological basis: honeybee colony threat detection and waggle dance
# ═══════════════════════════════════════════════════════════════════════════════
class BeeHive:
    """
    BeeHive colony threat detection across distributed wearers spanning miles.

    Bee colony mechanics translated:
    ─────────────────────────────────────────────────────────────────────
    Scout bees      → first wearers to show elevated signals
    Waggle dance    → encode threat bearing + distance + urgency
    Quorum sensing  → minimum N scouts must agree before colony acts
    Pheromone trail → signal intensity decays with distance and time
    Colony states   → FORAGING → SCOUT_ALERT → DEFENCE → MOBILISE → EVACUATE

    Miles-range detection:
      Scouts distributed across an area report in over a network.
      Signal arrival sequence + intensity gradient → threat wave direction.
      Colony model detects the WAVE (multiple scouts alarming sequentially)
      not just individual events — same as bees detecting predator approach
      before it reaches the hive entrance.
    ─────────────────────────────────────────────────────────────────────
    """

    # Colony state thresholds
    STATES = ["FORAGING", "SCOUT_ALERT", "DEFENCE", "MOBILISE", "EVACUATE"]
    THRESHOLDS = {
        "FORAGING":    (0.00, 0.15),   # < 15% scouts alarmed
        "SCOUT_ALERT": (0.15, 0.30),   # 1–2 scouts reporting
        "DEFENCE":     (0.30, 0.50),   # partial quorum — stop, observe
        "MOBILISE":    (0.50, 0.72),   # quorum reached — defensive action
        "EVACUATE":    (0.72, 1.00),   # critical — immediate action
    }

    def __init__(self, quorum_pct=0.25, pheromone_decay=0.92):
        self.nodes           = {}    # node_id → HiveNode
        self.colony_state    = "FORAGING"
        self.quorum_pct      = quorum_pct   # fraction needed for quorum
        self.pheromone_decay = pheromone_decay
        self.threat_bearing  = None    # degrees 0-360, estimated threat direction
        self.threat_distance = None    # relative 0-1 (1 = at the hive)
        self.alarm_history   = deque(maxlen=120)  # colony alarm level over time
        self.dance_log       = deque(maxlen=20)   # recent waggle dance signals
        self._lock           = threading.Lock()

    def register_node(self, node_id, bearing=0.0, distance_km=0.0, name=""):
        """Register a wearer as a hive node. bearing=compass degrees from HQ."""
        with self._lock:
            self.nodes[node_id] = {
                "name":        name or node_id,
                "bearing":     bearing,          # direction from central HQ
                "distance_km": distance_km,      # km from HQ
                "danger":      0.0,
                "alarm_ts":    None,             # when they first alarmed
                "pheromone":   0.0,              # accumulated alarm pheromone
                "state":       "calm",
                "last_update": time.time(),
            }

    def update_node(self, node_id, danger_level, bearing=None, distance_km=None):
        """Receive danger report from one node — the bee returning to the hive."""
        with self._lock:
            if node_id not in self.nodes:
                self.register_node(node_id, bearing or 0, distance_km or 0)
            n = self.nodes[node_id]
            prev_danger = n["danger"]
            n["danger"]      = float(danger_level)
            n["last_update"] = time.time()
            if bearing is not None:
                n["bearing"] = bearing
            if distance_km is not None:
                n["distance_km"] = distance_km

            # Scout detection: node crosses alarm threshold for first time
            if danger_level > 0.45 and (n["alarm_ts"] is None or prev_danger < 0.45):
                n["alarm_ts"] = time.time()
                n["state"]    = "alarmed"
                self._waggle_dance(node_id, danger_level, n["bearing"], n["distance_km"])
            elif danger_level < 0.20:
                n["state"]    = "calm"
                n["alarm_ts"] = None

            # Update pheromone level (accumulates when danger is high)
            n["pheromone"] = min(1.0, n["pheromone"] * self.pheromone_decay
                                 + danger_level * (1 - self.pheromone_decay))

            self._update_colony()

    def _waggle_dance(self, node_id, danger, bearing, distance_km):
        """
        Encode threat information as a waggle dance signal.
        Real bee waggle dance:
          - Duration → distance to resource/threat
          - Angle → direction relative to sun
          - Vigor → quality/urgency
        Our translation:
          - urgency  → danger level (0-1)
          - bearing  → geographic direction of threat source
          - distance → estimated km from origin
        """
        dance = {
            "ts":          time.time(),
            "scout_id":    node_id,
            "urgency":     round(danger, 3),
            "bearing_deg": round(bearing, 1),
            "distance_km": round(distance_km, 2),
            "message":     self._dance_message(danger, bearing, distance_km),
        }
        self.dance_log.append(dance)
        log.info(f"[HIVE] Waggle dance: {dance['message']}")

    def _dance_message(self, danger, bearing, dist_km):
        compass = ["N","NE","E","SE","S","SW","W","NW"][int((bearing+22.5)/45)%8]
        urgency = "LOW" if danger < 0.4 else "MODERATE" if danger < 0.65 else "HIGH" if danger < 0.82 else "CRITICAL"
        if dist_km < 0.1:
            loc = "AT YOUR POSITION"
        elif dist_km < 0.5:
            loc = f"{dist_km*1000:.0f}m {compass}"
        elif dist_km < 5:
            loc = f"{dist_km:.1f}km {compass}"
        else:
            loc = f"{dist_km:.0f}km {compass} (distant)"
        return f"{urgency} threat signal from {loc}"

    def _update_colony(self):
        """Compute colony state from all node signals — quorum sensing."""
        if not self.nodes:
            return
        levels = [n["danger"] for n in self.nodes.values()]
        pheroms= [n["pheromone"] for n in self.nodes.values()]
        n_total = len(levels)
        n_alarmed = sum(1 for l in levels if l > 0.40)
        quorum_reached = n_alarmed >= max(1, int(n_total * self.quorum_pct))

        # Colony alarm = weighted combination of individual dangers + pheromone
        alarm_level = float(np.clip(
            0.5 * np.mean(levels) +
            0.3 * np.mean(pheroms) +
            0.2 * (n_alarmed / max(n_total, 1)),
            0, 1
        ))
        self.alarm_history.append(alarm_level)

        # Determine colony state from alarm level
        for state, (lo, hi) in self.THRESHOLDS.items():
            if lo <= alarm_level < hi:
                self.colony_state = state
                break
        if alarm_level >= 0.72:
            self.colony_state = "EVACUATE"

        # Estimate threat bearing from alarmed nodes
        alarmed_nodes = [n for n in self.nodes.values() if n["danger"] > 0.40]
        if len(alarmed_nodes) >= 2:
            # Weighted circular mean of alarmed node bearings
            # (nodes closer to threat have higher danger → higher weight)
            weights = [n["danger"] for n in alarmed_nodes]
            bearings = [n["bearing"] for n in alarmed_nodes]
            sin_sum  = sum(w * math.sin(math.radians(b)) for w,b in zip(weights, bearings))
            cos_sum  = sum(w * math.cos(math.radians(b)) for w,b in zip(weights, bearings))
            self.threat_bearing = round(math.degrees(math.atan2(sin_sum, cos_sum)) % 360, 1)
            # Distance estimate: average distance of alarmed nodes
            self.threat_distance = round(
                sum(n["distance_km"] for n in alarmed_nodes) / len(alarmed_nodes), 2
            )
        elif len(alarmed_nodes) == 1:
            self.threat_bearing  = alarmed_nodes[0]["bearing"]
            self.threat_distance = alarmed_nodes[0]["distance_km"]

    def tick(self):
        """Decay pheromones over time — called every second."""
        with self._lock:
            for n in self.nodes.values():
                age = time.time() - n["last_update"]
                if age > 5:
                    n["pheromone"] *= self.pheromone_decay
                    if n["danger"] > 0 and age > 10:
                        n["danger"] *= 0.95

    def colony_alarm_level(self):
        if not self.alarm_history:
            return 0.0
        return float(self.alarm_history[-1])

    def snapshot(self):
        with self._lock:
            return {
                "colony_state":    self.colony_state,
                "alarm_level":     round(self.colony_alarm_level(), 3),
                "threat_bearing":  self.threat_bearing,
                "threat_distance": self.threat_distance,
                "n_nodes":         len(self.nodes),
                "n_alarmed":       sum(1 for n in self.nodes.values() if n["danger"] > 0.40),
                "nodes": [
                    {"id":k, "name":v["name"], "bearing":v["bearing"],
                     "distance_km":v["distance_km"], "danger":round(v["danger"],3),
                     "pheromone":round(v["pheromone"],3), "state":v["state"]}
                    for k,v in self.nodes.items()
                ],
                "dance_log": list(self.dance_log)[-5:],
                "alarm_history": list(self.alarm_history)[-60:],
            }


# ═══════════════════════════════════════════════════════════════════════════════
#  ACTION ENGINE
#  Combines all three layers → specific, tiered action recommendations
# ═══════════════════════════════════════════════════════════════════════════════
class ActionEngine:
    """
    Translates multi-layer danger signals into battlefield-actionable orders.

    Tiered response mirrors bee colony response to threat:
    NORMAL     → Continue mission, standard vigilance
    HEIGHTEN   → Slow pace, widen spacing, visual scan  [bee: orient guards]
    SCOUT      → Halt, send forward observer, radio sitrep [bee: recruit scouts]
    DEFEND     → Establish 360° security, prepare weapons [bee: defensive cluster]
    MOBILISE   → Request QRF/fire support, prepare extraction [bee: swarm]
    EVACUATE   → Break contact, E&E route, call CASEVAC   [bee: colony evacuation]
    """

    LEVELS = {
        "NORMAL":   {"color":"#00e87a","bg":"#00e87a15","icon":"✓","vibration":0},
        "HEIGHTEN": {"color":"#88cc00","bg":"#88cc0015","icon":"↑","vibration":1},
        "SCOUT":    {"color":"#ffb020","bg":"#ffb02015","icon":"◉","vibration":2},
        "DEFEND":   {"color":"#ff8020","bg":"#ff802015","icon":"⬡","vibration":3},
        "MOBILISE": {"color":"#ff4444","bg":"#ff444415","icon":"⚡","vibration":4},
        "EVACUATE": {"color":"#ff0000","bg":"#ff000020","icon":"⚠","vibration":5},
    }

    HIVE_TO_ACTION = {
        "FORAGING":    "NORMAL",
        "SCOUT_ALERT": "HEIGHTEN",
        "DEFENCE":     "SCOUT",
        "MOBILISE":    "DEFEND",
        "EVACUATE":    "EVACUATE",
    }

    def recommend(self, personal_level, personal_state,
                  squad_level, squad_above,
                  hive_state, hive_level,
                  threat_bearing, threat_distance_km):

        # Determine base action from worst signal across all three layers
        if personal_level >= 0.80 or hive_level >= 0.75:
            base = "EVACUATE"
        elif personal_level >= 0.65 or hive_level >= 0.55 or squad_above >= 4:
            base = "MOBILISE"
        elif personal_level >= 0.50 or hive_level >= 0.35 or squad_above >= 2:
            base = "DEFEND"
        elif personal_level >= 0.35 or hive_level >= 0.20 or squad_above >= 1:
            base = "SCOUT"
        elif personal_level >= 0.20 or hive_level >= 0.10:
            base = "HEIGHTEN"
        else:
            base = "NORMAL"

        # Hive can only escalate, never de-escalate vs personal reading
        hive_action = self.HIVE_TO_ACTION.get(hive_state, "NORMAL")
        hive_idx    = list(self.LEVELS).index(hive_action)
        base_idx    = list(self.LEVELS).index(base)
        final_action = list(self.LEVELS)[max(hive_idx, base_idx)]

        # Build orders
        orders = self._orders(
            final_action, personal_state, squad_above,
            threat_bearing, threat_distance_km, hive_level
        )

        meta = self.LEVELS[final_action]
        return {
            "action":          final_action,
            "color":           meta["color"],
            "bg":              meta["bg"],
            "icon":            meta["icon"],
            "vibration":       meta["vibration"],
            "orders":          orders,
            "threat_bearing":  threat_bearing,
            "threat_distance": threat_distance_km,
        }

    def _orders(self, action, personal_state, squad_above,
                bearing, dist_km, hive_level):
        bearing_str = ""
        if bearing is not None:
            dirs = ["N","NE","E","SE","S","SW","W","NW"]
            d    = dirs[int((bearing+22.5)/45)%8]
            bearing_str = f"Threat bearing: {bearing:.0f}° ({d})"
            if dist_km:
                bearing_str += f" · ~{dist_km:.1f}km"

        orders_map = {
            "NORMAL":   [
                "Continue mission — all systems nominal",
                "Maintain standard patrol spacing and pace",
                f"Personal state: {personal_state}",
            ],
            "HEIGHTEN": [
                "Reduce pace by 30%, widen interval to 10m",
                "Increase visual scan — check windows, rooflines, soil",
                "Verify comms are up — report in to HQ in 5 min",
                f"Personal signal elevated — heighten personal awareness",
            ],
            "SCOUT":    [
                "HALT — establish hasty security, face outward",
                "Send forward observer 50m — check ground sign",
                "Radio immediate sitrep to higher: grid, strength, direction",
                bearing_str or "Unable to estimate threat bearing",
                f"Squad: {squad_above} members showing elevated signals",
            ],
            "DEFEND":   [
                "HALT — establish 360° defensive perimeter NOW",
                "Weapons ready — identify sectors of fire",
                "Request QRF and fire support — send 9-line if casualties",
                bearing_str or "Threat direction unknown — all-round defence",
                f"Hive alarm: {hive_level*100:.0f}% — multiple units reporting",
                "Prepare E&E route — identify rally point",
            ],
            "MOBILISE": [
                "PREPARE FOR CONTACT — assume threat is within 500m",
                "Suppressive fire posture — gunners identify arcs",
                "Call CASEVAC and QRF — pass full SALUTE report",
                bearing_str or "Threat direction unknown",
                "Identify bound-back routes — section commanders confirm",
                f"BeeHive: {hive_level*100:.0f}% colony alarm — significant threat confirmed",
            ],
            "EVACUATE": [
                "⚠ IMMEDIATE ACTION — BREAK CONTACT NOW",
                "Fire and movement rearward — bounding withdrawal",
                "Smoke if available — cover extraction",
                bearing_str or "Threat direction — ALL ROUND",
                "CASEVAC requested — designated point: rally point ALPHA",
                "All elements: head count at rally point — account for all personnel",
                f"BeeHive EVACUATE: {hive_level*100:.0f}% colony alarm",
            ],
        }
        return [o for o in orders_map.get(action, []) if o]


# ═══════════════════════════════════════════════════════════════════════════════
#  DEMO NODE SIMULATOR  (populates squad + hive without extra hardware)
# ═══════════════════════════════════════════════════════════════════════════════
class DemoSimulator:
    """
    Simulates 7 squad members + 12 distributed hive nodes
    to demonstrate the full three-layer system without extra hardware.
    Nodes gradually respond to a simulated threat approaching from the east.
    """
    def __init__(self, squad: SquadLayer, hive: BeeHive):
        self.squad    = squad
        self.hive     = hive
        self.t        = 0
        self.scenario = "patrol"  # patrol → approach → contact → withdraw

        # Register squad members (local, ~50m range)
        squad_names = ["Cpl_Smith","Pte_Jones","Sgt_Lee","Pte_Brown",
                       "Cpl_Davis","Pte_Wilson","LCpl_Moore"]
        for i, name in enumerate(squad_names):
            squad.update(f"squad_{i}", 0.05 + random.uniform(0,.05), name)

        # Register hive nodes — spread across 20km radius, various bearings
        hive_nodes = [
            ("patrol_a", 90,  0.5,  "Patrol Alpha"),   # east 0.5km
            ("patrol_b", 110, 1.2,  "Patrol Bravo"),   # ESE 1.2km
            ("patrol_c", 75,  2.1,  "Patrol Charlie"),  # ENE 2.1km
            ("op_post_1", 95, 3.5,  "OP-1 East"),      # east 3.5km
            ("op_post_2", 45, 5.0,  "OP-2 NE"),        # NE 5km
            ("op_post_3", 135,4.2,  "OP-3 SE"),        # SE 4.2km
            ("fob_main",  270,0.2,  "FOB Main"),       # west (HQ)
            ("fob_gate",  280,0.1,  "FOB Gate"),
            ("vp_north",  350,8.0,  "VP-North"),       # 8km north
            ("vp_south",  180,9.5,  "VP-South"),
            ("relay_1",   90, 12.0, "Relay-1 East"),   # 12km east
            ("relay_2",   85, 18.0, "Relay-2 Far"),    # 18km east — far scout
        ]
        for nid, bearing, dist, name in hive_nodes:
            hive.register_node(nid, bearing, dist, name)
            hive.update_node(nid, 0.05 + random.uniform(0,.04), bearing, dist)

    def tick(self):
        self.t += 1
        # Scenario phases: 0-30 patrol, 30-60 approach from east, 60-90 contact, 90+ withdraw
        phase = min(self.t // 30, 3)

        # ── Squad dynamics ─────────────────────────────────────────────────
        for i in range(7):
            base = [0.07, 0.32, 0.55, 0.72][phase]
            # Soldiers closer to east alarm earlier
            spatial = math.sin(i * 0.4) * 0.15 * phase
            noise   = random.gauss(0, 0.05)
            level   = float(np.clip(base + spatial + noise, 0, 1))
            self.squad.update(f"squad_{i}", level)

        # ── Hive dynamics — threat wave approaching from east ──────────────
        hive_configs = [
            # (node_id, base_alarm by phase, distance from threat origin)
            ("relay_2",  [0.05, 0.72, 0.92, 0.40], 18.0, 85),  # furthest east — alarms first
            ("relay_1",  [0.05, 0.55, 0.88, 0.35], 12.0, 90),
            ("op_post_1",[0.06, 0.38, 0.82, 0.30], 3.5,  95),
            ("patrol_a", [0.07, 0.28, 0.75, 0.28], 0.5,  90),
            ("patrol_b", [0.06, 0.22, 0.68, 0.25], 1.2, 110),
            ("patrol_c", [0.06, 0.18, 0.62, 0.22], 2.1,  75),
            ("op_post_2",[0.05, 0.14, 0.45, 0.18], 5.0,  45),
            ("op_post_3",[0.05, 0.16, 0.48, 0.20], 4.2, 135),
            ("vp_north", [0.04, 0.08, 0.22, 0.12], 8.0, 350),
            ("vp_south", [0.04, 0.08, 0.20, 0.10], 9.5, 180),
            ("fob_main", [0.04, 0.06, 0.15, 0.25], 0.2, 270),
            ("fob_gate", [0.04, 0.07, 0.18, 0.30], 0.1, 280),
        ]
        for nid, phases, dist, bearing in hive_configs:
            base  = phases[phase]
            noise = random.gauss(0, 0.04)
            level = float(np.clip(base + noise, 0, 1))
            self.hive.update_node(nid, level, bearing, dist)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN DETECTOR — ties everything together
# ═══════════════════════════════════════════════════════════════════════════════
class UnifiedDetector:
    def __init__(self, demo_mode=False):
        self.board      = None
        self.running    = False
        self.status     = "disconnected"
        self.calibrated = False
        self.baseline   = {}
        self.demo_mode  = demo_mode

        self.buf_l = deque(maxlen=WIN_LONG)
        self.buf_r = deque(maxlen=WIN_LONG)
        self.fv_history   = deque(maxlen=120)
        self.alpha_history= deque(maxlen=60)

        self.ai       = AIClassifier()
        self.squad    = SquadLayer(quorum=2)
        self.hive     = BeeHive(quorum_pct=0.25)
        self.action   = ActionEngine()
        self.demo_sim = None

        self.last_payload = {}
        self.on_update    = None

        # Register self as a hive node (the wearer)
        my_id = socket.gethostname()
        self.hive.register_node("SELF", bearing=0, distance_km=0, name="YOU")
        self.squad.update("SELF", 0.05, "YOU")

    # ── Connection ─────────────────────────────────────────────────────────
    def connect(self):
        params = BrainFlowInputParams()
        self._start(BoardIds.GANGLION_NATIVE_BOARD.value, params)

    def connect_synthetic(self):
        self._start(BoardIds.SYNTHETIC_BOARD.value, BrainFlowInputParams())

    def _start(self, board_id, params):
        BoardShim.enable_dev_board_logger()
        self.board = BoardShim(board_id, params)
        self.board.prepare_session()
        self.board.start_stream()
        self.running = True
        self.status  = "calibrating"
        sr = BoardShim.get_sampling_rate(board_id)
        log.info(f"Board started — id={board_id} sr={sr}Hz")
        if self.demo_mode:
            self.demo_sim = DemoSimulator(self.squad, self.hive)
        threading.Thread(target=self._loop, daemon=True).start()
        threading.Thread(target=self._hive_tick, daemon=True).start()

    def disconnect(self):
        self.running = False
        if self.board:
            self.board.stop_stream()
            self.board.release_session()
        self.status = "disconnected"

    # ── Calibration ────────────────────────────────────────────────────────
    def _calibrate(self, ch1, ch2):
        eps = 1e-9
        self.baseline = {
            "alpha": (band_power(ch1, *BANDS["alpha"]) +
                      band_power(ch2, *BANDS["alpha"])) / 2 + eps,
            "theta": (band_power(ch1, *BANDS["theta"]) +
                      band_power(ch2, *BANDS["theta"])) / 2 + eps,
        }
        self.calibrated = True
        self.status     = "running"
        log.info(f"Calibrated α={self.baseline['alpha']:.5f}")

    # ── EEG loop ───────────────────────────────────────────────────────────
    def _loop(self):
        bid      = self.board.get_board_id()
        native   = BoardIds.GANGLION_NATIVE_BOARD.value
        lookup_id = (native if bid == native else
                     BoardIds.GANGLION_BOARD.value if bid == BoardIds.GANGLION_BOARD.value
                     else BoardIds.SYNTHETIC_BOARD.value)
        eeg_chs  = BoardShim.get_eeg_channels(lookup_id)
        ch_l_idx = eeg_chs[LEFT_CH  - 1]
        ch_r_idx = eeg_chs[RIGHT_CH - 1]
        sr       = BoardShim.get_sampling_rate(bid)
        win      = int(WINDOW_SEC * sr)
        cal_l, cal_r = [], []
        cal_needed   = int(30 * sr)

        while self.running:
            time.sleep(UPDATE_EVERY)
            try:
                data = self.board.get_current_board_data(win)
                if data.shape[1] < win:
                    continue
                ch1 = clean(data[ch_l_idx, :], sr)
                ch2 = clean(data[ch_r_idx, :], sr)

                if not self.calibrated:
                    cal_l.extend(ch1); cal_r.extend(ch2)
                    if len(cal_l) >= cal_needed:
                        self._calibrate(np.array(cal_l[:cal_needed]),
                                        np.array(cal_r[:cal_needed]))
                    self._emit(None)
                    continue

                self.buf_l.extend(ch1)
                self.buf_r.extend(ch2)

                fv = extract_features(
                    np.array(self.buf_l)[-win:],
                    np.array(self.buf_r)[-win:], sr
                )

                # Alpha trend
                avg_a = (fv[2] + fv[8]) / 2
                self.alpha_history.append(avg_a)
                if len(self.alpha_history) >= 10:
                    slope = np.polyfit(range(len(self.alpha_history)),
                                       list(self.alpha_history), 1)[0]
                    fv[27] = float(slope)

                self.fv_history.append(fv)
                self.ai.push(fv)

                # ── Classify ──────────────────────────────────────────────
                ai_result = self.ai.classify(fv) if self.ai.ready else None

                if ai_result:
                    p_state  = ai_result["danger_type"]
                    p_level  = ai_result["danger_level"]
                    p_conf   = ai_result["confidence"]
                    p_eta    = ai_result["eta_seconds"]
                    p_inds   = ai_result["indicators"]
                    p_color  = ai_result["color"]
                    p_icon   = ai_result.get("icon", "!")
                    p_pag    = ai_result.get("pag_signal", 0)
                else:
                    p_state, p_level, p_conf, p_eta, p_inds = rule_classify(
                        fv, list(self.fv_history), self.baseline)
                    meta    = STATE_META.get(p_state, STATE_META[State.SAFE])
                    p_color = meta["color"]
                    p_icon  = meta["icon"]
                    p_pag   = 0.0

                # ── Update squad + hive with personal signal ───────────────
                self.squad.update("SELF", p_level, "YOU")
                self.hive.update_node("SELF", p_level)

                # ── Demo simulator tick ────────────────────────────────────
                if self.demo_sim:
                    self.demo_sim.tick()

                # ── Squad + Hive aggregation ───────────────────────────────
                self.squad.tick()
                s_level, s_above = self.squad.collective_danger()
                hive_snap = self.hive.snapshot()

                # ── Action recommendation ──────────────────────────────────
                rec = self.action.recommend(
                    p_level, p_state,
                    s_level, s_above,
                    hive_snap["colony_state"], hive_snap["alarm_level"],
                    hive_snap["threat_bearing"], hive_snap["threat_distance"]
                )

                self._emit({
                    # Personal
                    "personal": {
                        "state":      p_state,
                        "level":      p_level,
                        "confidence": p_conf,
                        "eta":        p_eta,
                        "indicators": p_inds,
                        "color":      p_color,
                        "icon":       p_icon,
                        "pag":        round(p_pag, 3),
                        "bands": {
                            "delta_l": round(fv[0],5), "theta_l": round(fv[1],5),
                            "alpha_l": round(fv[2],5), "beta_l":  round(fv[3],5),
                            "delta_r": round(fv[6],5), "theta_r": round(fv[7],5),
                            "alpha_r": round(fv[8],5), "beta_r":  round(fv[9],5),
                        },
                        "feats": {
                            "alpha_asym": round(float(fv[18]),3),
                            "theta_alpha": round(float(fv[19]),3),
                            "beta_alpha":  round(float(fv[20]),3),
                            "coherence":   round(float(fv[24]),3),
                            "sef95":       round(float(fv[25]),1),
                            "trend":       round(float(fv[27]),5),
                        },
                        "alpha_history": list(self.alpha_history),
                    },
                    # Squad
                    "squad": {
                        "level":   round(s_level, 3),
                        "above":   s_above,
                        "roster":  self.squad.roster(),
                    },
                    # BeeHive
                    "hive":   hive_snap,
                    # Action
                    "action": rec,
                    "status": self.status,
                    "ai_active": self.ai.ready,
                })

            except Exception as e:
                log.error(f"Loop error: {e}", exc_info=True)

    def _hive_tick(self):
        while self.running:
            time.sleep(2.0)
            self.hive.tick()

    def _emit(self, payload):
        if payload:
            self.last_payload = payload
        if self.on_update:
            self.on_update(payload or {"status": self.status})


# ═══════════════════════════════════════════════════════════════════════════════
#  FLASK SERVER
# ═══════════════════════════════════════════════════════════════════════════════
app      = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")
detector = UnifiedDetector()


def _json_safe(obj):
    """Recursively convert numpy/scalar objects into JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def on_update(payload):
    socketio.emit("update", _json_safe(payload))

detector.on_update = on_update


@app.route("/")
def index():
    html_path = Path(__file__).parent / "dashboard_combined.html"
    if html_path.exists():
        return html_path.read_text()
    return "<h1>dashboard_combined.html not found</h1>"


@socketio.on("cmd_connect")
def cmd_connect():   detector.connect()

@socketio.on("cmd_synthetic")
def cmd_synthetic(): detector.connect_synthetic()

@socketio.on("cmd_demo")
def cmd_demo():
    detector.demo_mode = True
    detector.connect_synthetic()

@socketio.on("cmd_disconnect")
def cmd_disconnect(): detector.disconnect()

@socketio.on("confirm_event")
def confirm_event(data):
    """After-action: confirm a threat event to update personal model."""
    if detector.ai.ready and detector.fv_history:
        detector.ai.personal.add_example(
            list(detector.fv_history)[-1], int(data.get("label", 1)))
        detector.ai.personal.save()


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Unified Biosensor Danger System")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--connect",   action="store_true", help="Native BLE Ganglion")
    g.add_argument("--synthetic", action="store_true", help="No hardware")
    g.add_argument("--demo",      action="store_true", help="Full demo with simulated squad+hive")
    p.add_argument("--notch",     type=float, default=50.0)
    p.add_argument("--port",      type=int,   default=5000)
    args = p.parse_args()

    NOTCH_HZ = args.notch

    if args.demo:
        log.info("DEMO MODE — simulating full squad + beehive network")
        detector.demo_mode = True
        detector.connect_synthetic()
    elif args.synthetic:
        detector.connect_synthetic()
    else:
        detector.connect()

    log.info(f"Dashboard → http://localhost:{args.port}")
    socketio.run(app, host="0.0.0.0", port=args.port, debug=False)
