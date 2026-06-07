"""Rover Braid — 7-strand confidence-gated intent fusion for rover control.

Strands:
  1. Engagement  — beta/(alpha+theta) → is the user locked on or scanning?
  2. Approach    — frontal alpha asymmetry → go toward or avoid gaze target?
  3. Spatial     — gaze fixation + alpha lateralization → directional bias
  4. Error       — frontal ErrP detection → correction/stop signal
  5. Exploration — theta + saccade rate → explore vs exploit mode
  6. Vestibular  — IMU head stillness + orientation → postural commitment
  7. Autonomic   — PPG heart rate + HRV → arousal gain modulator

Each strand outputs (vector, confidence). The Braid fuses them with
competitive attention gating: accurate strands dominate, noisy ones
get suppressed automatically. Two learning loops:
  - Strand-level: REINFORCE on per-dimension reward
  - Braid-level: EMA prediction error → fusion weight adjustment
"""

import time
import numpy as np
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

try:
    import weave
    HAS_WEAVE = True
except ImportError:
    HAS_WEAVE = False


# ---------------------------------------------------------------------------
# Strand: independent agent for one brain/sensor dimension
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    context: np.ndarray
    output: np.ndarray
    reward: float
    timestamp: float


class RoverStrand:
    """Single-dimension learning agent for rover intent detection."""

    def __init__(self, name: str, input_dim: int, output_dim: int = 4,
                 lr: float = 0.03, memory_k: int = 128):
        self.name = name
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.lr = lr

        self._W = np.random.randn(output_dim, input_dim).astype(np.float64) * 0.02
        self._bias = np.zeros(output_dim, dtype=np.float64)

        self._error_ema = 0.3
        self._error_alpha = 0.12
        self._memory: deque = deque(maxlen=memory_k)
        self._reward_history: deque = deque(maxlen=200)
        self._output_history: deque = deque(maxlen=50)
        self._total_steps = 0

    def infer(self, context: np.ndarray) -> tuple[np.ndarray, float]:
        ctx = np.asarray(context, dtype=np.float64).ravel()[:self.input_dim]
        if len(ctx) < self.input_dim:
            ctx = np.concatenate([ctx, np.zeros(self.input_dim - len(ctx))])

        output = np.maximum(self._W @ ctx + self._bias, 0)

        mem_blend = self._retrieve_similar(ctx)
        if mem_blend is not None:
            w = 0.2 * self.confidence
            output = (1 - w) * output + w * mem_blend

        output = np.clip(output[:self.output_dim], 0, 1)
        self._output_history.append(output.copy())
        return output, self.confidence

    def step(self, reward: float, context: np.ndarray):
        self._total_steps += 1
        self._reward_history.append(reward)

        pred_error = abs(reward - 0.5)
        self._error_ema = (1 - self._error_alpha) * self._error_ema + self._error_alpha * pred_error

        ctx = np.asarray(context, dtype=np.float64).ravel()[:self.input_dim]
        if len(ctx) < self.input_dim:
            ctx = np.concatenate([ctx, np.zeros(self.input_dim - len(ctx))])

        if self._output_history:
            last = self._output_history[-1]
            baseline = np.mean(list(self._reward_history)[-20:]) if len(self._reward_history) > 1 else 0.5
            advantage = reward - baseline
            grad = advantage * np.outer(last, ctx)
            self._W += self.lr * grad[:self._W.shape[0], :self._W.shape[1]]
            self._bias += self.lr * advantage * last[:len(self._bias)]
            self._W = np.clip(self._W, -5, 5)
            self._memory.append(Episode(ctx.copy(), last.copy(), reward, time.time()))

    def _retrieve_similar(self, ctx: np.ndarray, top_k: int = 3):
        if len(self._memory) < 5:
            return None
        sims = []
        for mem in self._memory:
            norm = np.linalg.norm(ctx) * np.linalg.norm(mem.context) + 1e-8
            sim = float(np.dot(ctx, mem.context) / norm)
            sims.append((sim, mem))
        sims.sort(key=lambda x: -x[0])
        top = sims[:top_k]
        if not top or top[0][0] < 0.6:
            return None
        weights = np.array([s * max(0.1, m.reward) for s, m in top])
        weights /= weights.sum() + 1e-8
        blended = np.zeros(self.output_dim)
        for (_, mem), w in zip(top, weights):
            blended += w * mem.output[:self.output_dim]
        return blended

    @property
    def confidence(self) -> float:
        return float(np.clip(1.0 / (1.0 + self._error_ema), 0.05, 1.0))

    def get_stats(self) -> dict:
        recent = list(self._reward_history)[-20:]
        return {
            "name": self.name, "confidence": round(self.confidence, 3),
            "avg_reward": round(float(np.mean(recent)), 3) if recent else 0,
            "steps": self._total_steps, "memory": len(self._memory),
        }


# ---------------------------------------------------------------------------
# Specialized context extractors for each strand
# ---------------------------------------------------------------------------

class EngagementExtractor:
    """Extracts engagement features from band powers."""

    def __call__(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> np.ndarray:
        bp = brain.get("band_powers", {})
        alpha = bp.get("alpha", 0) + 1e-6
        theta = bp.get("theta", 0) + 1e-6
        beta = bp.get("beta", 0) + 1e-6
        gamma = bp.get("gamma", 0) + 1e-6
        return np.array([
            beta / (alpha + theta),       # engagement ratio
            beta / alpha,                 # focus ratio
            gamma / beta,                 # high-freq activity
            brain.get("signal_quality", 0.5),
        ], dtype=np.float64)


class ApproachExtractor:
    """Extracts approach/withdrawal from frontal alpha asymmetry."""

    def __init__(self):
        self._faa_baseline = deque(maxlen=50)

    def __call__(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> np.ndarray:
        faa = brain.get("asymmetry", 0.0)
        self._faa_baseline.append(faa)
        baseline = np.mean(self._faa_baseline) if len(self._faa_baseline) > 5 else 0.0
        faa_delta = faa - baseline

        bp = brain.get("band_powers", {})
        af7_alpha = brain.get("channel_bands", {}).get("AF7", {}).get("alpha", 0)
        af8_alpha = brain.get("channel_bands", {}).get("AF8", {}).get("alpha", 0)

        return np.array([
            faa,                           # raw frontal asymmetry
            faa_delta,                     # change from baseline
            af7_alpha / (af8_alpha + 1e-6),  # lateralization ratio
            float(faa > 0),                # binary approach signal
        ], dtype=np.float64)


class SpatialExtractor:
    """Extracts spatial intent from gaze fixation patterns."""

    def __init__(self):
        self._fixation_history = deque(maxlen=30)
        self._last_gaze = None
        self._fixation_start = 0

    def __call__(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> np.ndarray:
        gx = gaze.get("x", 0.5)
        gy = gaze.get("y", 0.5)
        now = time.time()

        if self._last_gaze is not None:
            dx = gx - self._last_gaze[0]
            dy = gy - self._last_gaze[1]
            displacement = np.sqrt(dx**2 + dy**2)
        else:
            displacement = 0.0
            self._fixation_start = now

        if displacement > 0.05:
            self._fixation_start = now

        fixation_duration = now - self._fixation_start
        self._fixation_history.append((gx, gy))
        self._last_gaze = (gx, gy)

        revisitation = 0.0
        if len(self._fixation_history) > 10:
            recent = np.array(list(self._fixation_history)[-10:])
            center = recent.mean(axis=0)
            spread = np.std(np.linalg.norm(recent - center, axis=1))
            revisitation = max(0, 1.0 - spread * 5)

        return np.array([
            gx,                                  # normalized gaze x
            gy,                                  # normalized gaze y
            min(fixation_duration / 2.0, 1.0),   # fixation duration (saturate at 2s)
            revisitation,                         # how much gaze returns to same spot
        ], dtype=np.float64)


class ErrorExtractor:
    """Extracts error-related potential signals from frontal channels."""

    def __init__(self):
        self._recent_frontal = deque(maxlen=128)
        self._errp_threshold = -2.0
        self._baseline_std = 1.0
        self._baseline_samples = deque(maxlen=500)

    def __call__(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> np.ndarray:
        frontal = brain.get("frontal_amplitude", 0.0)
        self._recent_frontal.append(frontal)
        self._baseline_samples.append(abs(frontal))

        if len(self._baseline_samples) > 50:
            self._baseline_std = np.std(self._baseline_samples)

        errp_score = 0.0
        if len(self._recent_frontal) >= 10:
            recent = np.array(list(self._recent_frontal)[-10:])
            min_val = recent.min()
            if self._baseline_std > 0:
                z_score = min_val / (self._baseline_std + 1e-6)
                if z_score < self._errp_threshold:
                    errp_score = min(1.0, abs(z_score) / 5.0)

        bp = brain.get("band_powers", {})
        theta_burst = bp.get("theta", 0) / (bp.get("alpha", 0) + 1e-6)

        return np.array([
            errp_score,
            frontal,
            min(theta_burst / 3.0, 1.0),
            brain.get("signal_quality", 0.5),
        ], dtype=np.float64)


class ExplorationExtractor:
    """Extracts explore vs exploit state from theta + gaze saccade rate."""

    def __init__(self):
        self._saccade_times = deque(maxlen=50)
        self._last_gaze_pos = None

    def __call__(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> np.ndarray:
        bp = brain.get("band_powers", {})
        theta = bp.get("theta", 0)
        alpha = bp.get("alpha", 0) + 1e-6
        beta = bp.get("beta", 0) + 1e-6

        gx, gy = gaze.get("x", 0.5), gaze.get("y", 0.5)
        now = time.time()
        if self._last_gaze_pos is not None:
            disp = np.sqrt((gx - self._last_gaze_pos[0])**2 + (gy - self._last_gaze_pos[1])**2)
            if disp > 0.08:
                self._saccade_times.append(now)
        self._last_gaze_pos = (gx, gy)

        recent_saccades = sum(1 for t in self._saccade_times if now - t < 3.0)
        saccade_rate = recent_saccades / 3.0

        return np.array([
            theta / alpha,              # theta dominance → exploration
            min(saccade_rate / 5.0, 1.0),  # saccade rate (saturate at 5/sec)
            1.0 / (1.0 + beta / alpha),    # inverse focus → exploration
            brain.get("signal_quality", 0.5),
        ], dtype=np.float64)


class VestibularExtractor:
    """Extracts head stillness, orientation, and gaze-head agreement from IMU."""

    def __init__(self):
        self._gyro_history = deque(maxlen=52)  # 1 second at 52Hz
        self._accel_lp = np.array([0.0, 0.0, -1.0])

    def __call__(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> np.ndarray:
        gyro = np.array([
            imu.get("gyro_x", 0.0),
            imu.get("gyro_y", 0.0),
            imu.get("gyro_z", 0.0),
        ])
        accel = np.array([
            imu.get("accel_x", 0.0),
            imu.get("accel_y", 0.0),
            imu.get("accel_z", -1.0),
        ])

        self._gyro_history.append(gyro)
        alpha_lp = 0.1
        self._accel_lp = (1 - alpha_lp) * self._accel_lp + alpha_lp * accel

        gyro_mag = np.linalg.norm(gyro)
        stillness = 1.0 / (1.0 + gyro_mag * 2.0)

        if len(self._gyro_history) >= 10:
            recent = np.array(list(self._gyro_history)[-10:])
            stillness_sustained = 1.0 / (1.0 + np.std(np.linalg.norm(recent, axis=1)) * 3.0)
        else:
            stillness_sustained = stillness

        pitch = np.arctan2(self._accel_lp[0],
                           np.sqrt(self._accel_lp[1]**2 + self._accel_lp[2]**2))
        forward_lean = np.clip(pitch / 0.3, -1, 1)

        yaw_rate = gyro[2]
        gaze_x = gaze.get("x", 0.5) - 0.5
        head_gaze_agreement = 1.0 - min(1.0, abs(np.sign(yaw_rate) - np.sign(gaze_x)))

        return np.array([
            stillness,
            stillness_sustained,
            max(0, forward_lean),       # forward lean only (approach)
            head_gaze_agreement,
        ], dtype=np.float64)


class AutonomicExtractor:
    """Extracts arousal modulation from PPG heart rate and HRV."""

    def __init__(self):
        self._hr_baseline = deque(maxlen=30)
        self._hrv_baseline = deque(maxlen=30)
        self._ibi_history = deque(maxlen=60)

    def __call__(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> np.ndarray:
        hr = ppg.get("heart_rate", 70.0)
        ibi = ppg.get("ibi", 0.857)
        self._ibi_history.append(ibi)
        self._hr_baseline.append(hr)

        hr_mean = np.mean(self._hr_baseline) if len(self._hr_baseline) > 5 else 70
        hr_delta = (hr - hr_mean) / (hr_mean + 1e-6)

        if len(self._ibi_history) >= 10:
            ibis = np.array(list(self._ibi_history)[-10:])
            rmssd = np.sqrt(np.mean(np.diff(ibis)**2))
            self._hrv_baseline.append(rmssd)
        else:
            rmssd = 0.05

        hrv_mean = np.mean(self._hrv_baseline) if len(self._hrv_baseline) > 5 else 0.05
        hrv_delta = (rmssd - hrv_mean) / (hrv_mean + 1e-6)

        arousal = np.clip(0.5 + hr_delta - hrv_delta * 0.5, 0, 1)

        return np.array([
            arousal,                          # composite arousal
            np.clip(hr_delta + 0.5, 0, 1),    # HR change from baseline
            np.clip(0.5 - hrv_delta, 0, 1),   # HRV compression (inverted)
            ppg.get("signal_quality", 0.5),
        ], dtype=np.float64)


# ---------------------------------------------------------------------------
# RoverBraid: competitive attention fusion for rover intent
# ---------------------------------------------------------------------------

ROVER_ACTIONS = ["forward", "left", "right", "stop", "navigate_to"]


class RoverBraid:
    """7-strand confidence-gated fusion for rover intent detection.

    Outputs a unified intent vector:
      [0] navigate_confidence  — how sure are we the user wants to move?
      [1] direction_x          — target direction (-1 left, +1 right)
      [2] direction_y          — target direction (-1 back, +1 forward)
      [3] urgency              — how fast should we move?

    Plus P(intent) — the progressive commitment probability.
    """

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=7)

        self._extractors = {
            "engagement":  EngagementExtractor(),
            "approach":    ApproachExtractor(),
            "spatial":     SpatialExtractor(),
            "error":       ErrorExtractor(),
            "exploration": ExplorationExtractor(),
            "vestibular":  VestibularExtractor(),
            "autonomic":   AutonomicExtractor(),
        }

        self._strands = {
            "engagement":  RoverStrand("engagement",  input_dim=4, output_dim=4, lr=0.03),
            "approach":    RoverStrand("approach",     input_dim=4, output_dim=4, lr=0.03),
            "spatial":     RoverStrand("spatial",      input_dim=4, output_dim=4, lr=0.05),
            "error":       RoverStrand("error",        input_dim=4, output_dim=4, lr=0.02),
            "exploration": RoverStrand("exploration",  input_dim=4, output_dim=4, lr=0.03),
            "vestibular":  RoverStrand("vestibular",   input_dim=4, output_dim=4, lr=0.04),
            "autonomic":   RoverStrand("autonomic",    input_dim=4, output_dim=4, lr=0.01),
        }

        self._fusion_history = deque(maxlen=100)
        self._p_intent = 0.0
        self._p_intent_alpha_rise = 0.3
        self._p_intent_alpha_decay = 0.4
        self._total_fusions = 0

    def fuse(self, brain: dict, gaze: dict, imu: dict, ppg: dict) -> dict:
        """Run all 7 strands in parallel, fuse into rover intent."""
        contexts = {}
        for name, extractor in self._extractors.items():
            contexts[name] = extractor(brain, gaze, imu, ppg)

        futures = {}
        for name, strand in self._strands.items():
            futures[name] = self._executor.submit(strand.infer, contexts[name])

        outputs = {}
        confidences = {}
        for name, future in futures.items():
            try:
                output, conf = future.result(timeout=0.5)
                outputs[name] = output
                confidences[name] = conf
            except Exception:
                outputs[name] = np.full(4, 0.5)
                confidences[name] = 0.1

        fused = self._attention_fuse(outputs, confidences)

        error_signal = outputs["error"][0] * confidences["error"]
        explore_signal = outputs["exploration"][0] * confidences["exploration"]
        autonomic_gain = outputs["autonomic"][0]

        nav_confidence = fused[0]
        navigate_evidence = (
            nav_confidence * 0.3
            + outputs["spatial"][2] * confidences["spatial"] * 0.25    # fixation duration
            + outputs["approach"][3] * confidences["approach"] * 0.15  # approach binary
            + outputs["vestibular"][0] * confidences["vestibular"] * 0.15  # head stillness
            + outputs["engagement"][0] * confidences["engagement"] * 0.15  # engagement
        )

        navigate_evidence *= (1.0 + 0.3 * (autonomic_gain - 0.5))

        if error_signal > 0.5:
            navigate_evidence *= 0.1
        if explore_signal > 0.6:
            navigate_evidence *= 0.5

        if navigate_evidence > self._p_intent:
            self._p_intent += self._p_intent_alpha_rise * (navigate_evidence - self._p_intent)
        else:
            self._p_intent += self._p_intent_alpha_decay * (navigate_evidence - self._p_intent)
        self._p_intent = np.clip(self._p_intent, 0, 1)

        gaze_x = gaze.get("x", 0.5) - 0.5
        gaze_y = gaze.get("y", 0.5) - 0.5

        self._total_fusions += 1
        fusion_state = {
            "weights": {n: round(float(confidences[n]), 3) for n in self._strands},
            "p_intent": round(float(self._p_intent), 3),
            "error_signal": round(float(error_signal), 3),
            "explore_mode": round(float(explore_signal), 3),
            "autonomic_gain": round(float(autonomic_gain), 3),
        }
        self._fusion_history.append(fusion_state)

        result = {
            "p_intent": float(self._p_intent),
            "direction_x": float(gaze_x * 2),
            "direction_y": float(gaze_y * 2),
            "urgency": float(nav_confidence * autonomic_gain),
            "error_signal": float(error_signal),
            "explore_mode": float(explore_signal > 0.6),
            "strand_confidences": {n: round(float(confidences[n]), 3) for n in self._strands},
            "fusion_state": fusion_state,
        }
        return result

    def _attention_fuse(self, outputs: dict, confidences: dict) -> np.ndarray:
        names = list(outputs.keys())
        vectors = np.array([outputs[n] for n in names])
        weights = np.array([confidences[n] for n in names])

        agreement = 1.0 - np.mean(np.std(vectors, axis=0))
        temperature = 0.5 + 0.5 * agreement
        weights = weights ** (1.0 / max(temperature, 0.1))
        weights /= weights.sum() + 1e-8

        return np.clip(np.average(vectors, axis=0, weights=weights), 0, 1)

    def step(self, reward: float, brain: dict, gaze: dict, imu: dict, ppg: dict):
        """Update all strands from reward (1 - P(ErrP))."""
        strand_rewards = self._decompose_reward(reward, brain, gaze, imu, ppg)
        for name, strand in self._strands.items():
            ctx = self._extractors[name](brain, gaze, imu, ppg)
            strand.step(strand_rewards.get(name, reward), ctx)

    def _decompose_reward(self, reward: float, brain: dict, gaze: dict,
                          imu: dict, ppg: dict) -> dict:
        bp = brain.get("band_powers", {})
        engagement = bp.get("beta", 0) / (bp.get("alpha", 0) + bp.get("theta", 0) + 1e-6)
        faa = brain.get("asymmetry", 0)

        spatial_ext = self._extractors["spatial"]
        fixation = 0.0
        if hasattr(spatial_ext, '_fixation_history') and spatial_ext._fixation_history:
            fixation = min(1.0, (time.time() - spatial_ext._fixation_start) / 2.0)

        return {
            "engagement":  reward * (0.5 + 0.5 * min(engagement, 1)),
            "approach":    reward * (0.5 + 0.5 * np.clip(faa, -1, 1)),
            "spatial":     reward * (0.5 + 0.5 * fixation),
            "error":       1.0 - reward,
            "exploration": reward * 0.5,
            "vestibular":  reward * (0.5 + 0.5 * imu.get("stillness", 0.5)),
            "autonomic":   reward,
        }

    def reset_intent(self):
        self._p_intent = 0.0

    def get_stats(self) -> dict:
        return {
            "strands": {n: s.get_stats() for n, s in self._strands.items()},
            "p_intent": round(self._p_intent, 3),
            "total_fusions": self._total_fusions,
            "fusion_state": self._fusion_history[-1] if self._fusion_history else {},
        }
