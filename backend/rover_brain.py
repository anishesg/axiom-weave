#!/usr/bin/env python3
"""Rover Brain — EEG+gaze embodied rover control.

Gaze = steering (look left/right → rover turns)
EEG engagement = throttle (focused → faster, relaxed → stop)
Ultrasonic = obstacle safety (auto-stop if too close)

Startup: calibrate gaze (9 points) → drive.
"""

import argparse, asyncio, json, logging, math, sys, time
import numpy as np
import websockets

from rover_braid import RoverBraid

try:
    import weave
    HAS_WEAVE = True
except ImportError:
    HAS_WEAVE = False

try:
    from gaze_tracker import GazeTracker
    HAS_GAZE = True
except ImportError:
    HAS_GAZE = False

try:
    from muse_bridge import EEGBridgeClient
    HAS_MUSE = True
except ImportError:
    HAS_MUSE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rover_brain")

RC_DAEMON_WS = "ws://localhost:8766"
DASHBOARD_PORT = 8767
OBSTACLE_STOP_CM = 15
CREEP_SPEED = 200
FULL_SPEED = 255
STEER_DEADZONE = 0.12
STEER_HARD = 0.30

CALIBRATION_POINTS = [
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
    (0.9, 0.5), (0.5, 0.5), (0.1, 0.5),
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
]


class SimulatedEEG:
    def __init__(self):
        self._t = 0
    def get_brain_state(self):
        self._t += 1
        n = np.random.randn() * 0.1
        a = 10+np.sin(self._t*.05)*3+n; b = 8+np.sin(self._t*.08)*4+n
        th = 6+np.sin(self._t*.03)*2+n
        return {"band_powers":{"delta":max(0,5+n),"theta":max(0,th),"alpha":max(0,a),
                "beta":max(0,b),"gamma":max(0,3+n)},
                "asymmetry":np.sin(self._t*.02)*.3+np.random.randn()*.05,
                "frontal_amplitude":np.random.randn()*5,"signal_quality":.8,
                "channel_bands":{"AF7":{"alpha":a*.9},"AF8":{"alpha":a*1.1},
                "TP9":{"alpha":a},"TP10":{"alpha":a}}}
    def get_imu(self):
        return {k:np.random.randn()*(2 if 'gyro' in k else .05) for k in
                ["accel_x","accel_y","gyro_x","gyro_y","gyro_z"]}|{"accel_z":-1.0}
    def get_ppg(self):
        hr=72+np.sin(self._t*.01)*5+np.random.randn()
        return {"heart_rate":hr,"ibi":60/max(hr,40),"signal_quality":.7}


class EngagementTracker:
    """Direct EEG engagement → throttle. No learning needed, works immediately."""
    def __init__(self):
        self._baseline_eng = None
        self._baseline_samples = []
        self._calibrating = True
        self._cal_seconds = 5  # seconds of baseline at start

    def compute_throttle(self, brain: dict) -> float:
        bp = brain.get("band_powers", {})
        alpha = bp.get("alpha", 1) + 1e-6
        beta = bp.get("beta", 0)
        theta = bp.get("theta", 1) + 1e-6
        engagement = beta / (alpha + theta)

        if self._calibrating:
            self._baseline_samples.append(engagement)
            if len(self._baseline_samples) >= self._cal_seconds * 10:
                self._baseline_eng = np.mean(self._baseline_samples)
                self._calibrating = False
                log.info("EEG baseline: engagement=%.3f", self._baseline_eng)
            return 0.3  # gentle creep during baseline calibration

        if self._baseline_eng is None or self._baseline_eng < 0.01:
            return min(engagement / 2.0, 1.0)

        # Ratio to baseline — above 1.0 means more engaged than baseline
        ratio = engagement / (self._baseline_eng + 1e-6)
        # Map: 0.5x baseline → 0.15, 1x baseline → 0.4, 2x baseline → 0.85
        throttle = 0.15 + 0.7 * np.clip(ratio - 0.3, 0, 1.0)
        return float(np.clip(throttle, 0.08, 1.0))


def compute_drive(gaze_x, throttle, obstacle_dist):
    if 0 <= obstacle_dist < OBSTACLE_STOP_CM:
        return {"cmd":"S","speed":0,"reason":"obstacle"}
    if throttle < 0.05:
        return {"cmd":"S","speed":0,"reason":"idle"}
    speed = int(CREEP_SPEED + (FULL_SPEED-CREEP_SPEED)*min(throttle,1.0))
    steer = gaze_x - 0.5
    if abs(steer) < STEER_DEADZONE:
        return {"cmd":"F","speed":speed,"reason":"forward"}
    if abs(steer) > STEER_HARD:
        return {"cmd":"L" if steer<0 else "R","speed":speed,
                "reason":"hard_left" if steer<0 else "hard_right"}
    ratio = 1.0-(abs(steer)-STEER_DEADZONE)/(STEER_HARD-STEER_DEADZONE)
    fast, slow = speed, int(speed*max(ratio,.2))
    if steer < 0:
        return {"cmd":"T","left":slow,"right":fast,"reason":"steer_left"}
    return {"cmd":"T","left":fast,"right":slow,"reason":"steer_right"}


def cmd_to_str(cmd):
    c = cmd.get("cmd","S")
    if c=="S": return "S"
    if c=="F": return f"F{cmd['speed']}"
    if c=="L": return f"L{cmd['speed']}"
    if c=="R": return f"R{cmd['speed']}"
    if c=="T": return f"T{cmd['left']},{cmd['right']}"
    if c=="A": return f"A{cmd.get('angle',90)}"
    return "S"


class RoverBrain:
    def __init__(self, sim_eeg=False, use_gaze=True, port=DASHBOARD_PORT):
        self.sim_eeg = sim_eeg
        self.port = port
        self.braid = RoverBraid()
        self.engagement = EngagementTracker()

        # EEG
        self.eeg_src = None
        self.eeg_bridge = None
        if sim_eeg:
            self.eeg_src = SimulatedEEG()
        elif HAS_MUSE:
            self.eeg_bridge = EEGBridgeClient(sim=False)
            self.eeg_bridge.start()
            log.info("EEG bridge connected (real Muse)")
        else:
            self.eeg_src = SimulatedEEG()
            self.sim_eeg = True
            log.warning("No Muse bridge, using simulated EEG")

        # Gaze
        self.gaze_tracker = None
        if use_gaze and HAS_GAZE:
            for cam in [1, 0]:
                gt = GazeTracker(camera_id=cam)
                gt.start()
                if gt._cap and gt._cap.isOpened():
                    self.gaze_tracker = gt
                    log.info("Gaze tracker on camera %d", cam)
                    break
                gt.stop()

        self._brain = {}
        self._imu = {}
        self._ppg = {}
        self._gaze = {"x":.5,"y":.5,"confidence":0}
        self._ultrasonic = -1
        self._last_cmd = {}
        self._last_cmd_str = "S"
        self._last_send_time = 0
        self._actions = 0
        self._rewards = []

        self._rc_ws = None
        self._rc_ready = asyncio.Event()
        self._clients = set()
        self._client_ready = asyncio.Event()
        self._cal_confirm = None
        self._phase = "startup"
        self._running = False

        if HAS_WEAVE:
            try: weave.init("axiom-rover")
            except: pass

    # ── RC daemon ──────────────────────────────────────────────
    async def _rc_loop(self):
        while self._running:
            try:
                self._rc_ws = await websockets.connect(RC_DAEMON_WS)
                log.info("RC daemon connected")
                self._rc_ready.set()
                async for msg in self._rc_ws:
                    try:
                        d = json.loads(msg)
                        if d.get("type")=="data":
                            for line in d["text"].split("\n"):
                                line = line.strip()
                                if line.startswith("DIST "):
                                    try: self._ultrasonic = int(line.split()[1])
                                    except: pass
                    except: pass
            except (ConnectionRefusedError, OSError):
                await asyncio.sleep(2)
            except websockets.exceptions.ConnectionClosed:
                self._rc_ws = None; self._rc_ready.clear()
                await asyncio.sleep(1)

    async def _send(self, s):
        if self._rc_ws:
            try: await self._rc_ws.send(s)
            except: pass

    # ── Dashboard ──────────────────────────────────────────────
    async def _ws_handler(self, ws):
        self._clients.add(ws)
        self._client_ready.set()
        log.info("Dashboard connected")
        await ws.send(json.dumps({"type":"phase","phase":self._phase}))
        try:
            async for msg in ws:
                try:
                    d = json.loads(msg)
                    if d.get("type")=="cal_confirm" and self._cal_confirm:
                        self._cal_confirm.set()
                except: pass
        except: pass
        finally:
            self._clients.discard(ws)

    async def _broadcast(self, obj):
        msg = json.dumps(obj)
        dead = set()
        for ws in list(self._clients):
            try: await ws.send(msg)
            except: dead.add(ws)
        self._clients -= dead

    # ── Sensors ────────────────────────────────────────────────
    async def _eeg_loop(self):
        prev_bands = None
        while self._running:
            if self.sim_eeg and self.eeg_src:
                self._brain = self.eeg_src.get_brain_state()
                self._imu = self.eeg_src.get_imu()
                self._ppg = self.eeg_src.get_ppg()
            elif self.eeg_bridge:
                self.eeg_bridge.pull()
                w = self.eeg_bridge.get_window(1.0)
                if w.shape[1] >= 256:
                    try:
                        from features import extract_state
                        r = extract_state(w, prev_bands)
                        prev_bands = r.get("bands")
                        bp = r.get("bands") or {}
                        self._brain = {
                            "band_powers": bp,
                            "asymmetry": r.get("asymmetry",0),
                            "frontal_amplitude": float(np.mean(w[1,-10:])),
                            "signal_quality": np.mean(list(r.get("quality",{}).values())) if r.get("quality") else .5,
                            "channel_bands":{"AF7":{"alpha":bp.get("alpha",0)*.9},
                                "AF8":{"alpha":bp.get("alpha",0)*1.1},
                                "TP9":{"alpha":bp.get("alpha",0)},
                                "TP10":{"alpha":bp.get("alpha",0)}},
                        }
                    except Exception as e:
                        log.warning("EEG extract error: %s", e)
            await asyncio.sleep(0.1)

    async def _gaze_loop(self):
        loop = asyncio.get_event_loop()
        while self._running:
            if self.gaze_tracker:
                r = await loop.run_in_executor(None, self.gaze_tracker.process_frame)
                if r.confidence > 0.1:
                    if r.calibrated:
                        sx = r.screen_x / self.gaze_tracker.screen_w
                        sy = r.screen_y / self.gaze_tracker.screen_h
                    else:
                        sx = (r.left_iris_x + r.right_iris_x) / 2
                        sy = (r.left_iris_y + r.right_iris_y) / 2
                    self._gaze = {"x":float(np.clip(sx,0,1)),
                                  "y":float(np.clip(1-sy,0,1)),
                                  "confidence":r.confidence,
                                  "calibrated":r.calibrated,
                                  "head_yaw":r.head_yaw}
            await asyncio.sleep(0.066)

    async def _ultrasonic_loop(self):
        while self._running:
            await self._send("U")
            await asyncio.sleep(0.2)

    # ── Calibration ────────────────────────────────────────────
    async def _calibrate(self):
        if not self.gaze_tracker:
            log.info("No gaze tracker, skipping calibration")
            return

        log.info("Waiting for dashboard...")
        await self._client_ready.wait()
        await asyncio.sleep(0.5)

        self._phase = "calibration"
        await self._broadcast({"type":"phase","phase":"calibration"})
        log.info("Starting 9-point gaze calibration")
        await asyncio.sleep(0.5)

        loop = asyncio.get_event_loop()
        for i, (nx, ny) in enumerate(CALIBRATION_POINTS):
            if not self._running: break
            sx = nx * self.gaze_tracker.screen_w
            sy = ny * self.gaze_tracker.screen_h
            await self._broadcast({"type":"cal","x":nx,"y":ny,"i":i,"n":len(CALIBRATION_POINTS)})
            self._cal_confirm = asyncio.Event()
            await self._cal_confirm.wait()
            self._cal_confirm = None
            await loop.run_in_executor(None, self.gaze_tracker.add_calibration_point, sx, sy)
            log.info("  Cal %d/9 done", i+1)
            await asyncio.sleep(0.15)

        ok = await loop.run_in_executor(None, self.gaze_tracker.calibrate)
        log.info("Calibration %s", "OK!" if ok else "failed, using raw iris")

    # ── Drive loop ─────────────────────────────────────────────
    async def _drive_loop(self):
        self._phase = "live"
        await self._broadcast({"type":"phase","phase":"live"})
        log.info("DRIVE ACTIVE — gaze steers, EEG throttles")
        log.info("  EEG baseline calibrating for 5s (rover creeps forward)...")

        while self._running:
            if not self._brain:
                await asyncio.sleep(0.1); continue

            # Direct EEG engagement → throttle (works immediately)
            throttle = self.engagement.compute_throttle(self._brain)

            # Braid runs in background for RL improvement
            br = self.braid.fuse(self._brain, self._gaze, self._imu, self._ppg)

            cmd = compute_drive(self._gaze.get("x",.5), throttle, self._ultrasonic)
            cs = cmd_to_str(cmd)
            now = time.time()
            changed = cs != self._last_cmd_str
            stale = now - self._last_send_time > 0.5
            if changed or stale:
                await self._send(cs)
                self._last_cmd_str = cs
                self._last_send_time = now
                if changed:
                    self._actions += 1
                    reward = 1.0 - br["error_signal"]
                    self.braid.step(reward, self._brain, self._gaze, self._imu, self._ppg)
                    self._rewards.append(reward)

            self._last_cmd = cmd
            self._throttle = throttle

            if self._clients:
                steer = self._gaze.get("x",.5) - .5
                bp = self._brain.get("band_powers", {})
                eng_raw = bp.get("beta",0) / (bp.get("alpha",1)+bp.get("theta",1)+1e-6)
                await self._broadcast({
                    "type":"state",
                    "phase":"live",
                    "throttle": round(throttle, 3),
                    "engagement_raw": round(eng_raw, 3),
                    "p_intent": br["p_intent"],
                    "gaze": self._gaze,
                    "steer": round(steer, 3),
                    "nav": {"command":cmd.get("cmd","S"),"reason":cmd.get("reason",""),
                            "speed":cmd.get("speed",0)},
                    "ultrasonic_cm": self._ultrasonic,
                    "actions": self._actions,
                    "avg_reward": round(float(np.mean(self._rewards[-50:])),3) if self._rewards else 0,
                })
            await asyncio.sleep(0.08)

    # ── Main ───────────────────────────────────────────────────
    async def run(self):
        self._running = True
        eeg = "SIMULATED" if self.sim_eeg else "LIVE Muse S"
        gaze = "LIVE MediaPipe" if self.gaze_tracker else "OFF"
        log.info("═"*50)
        log.info("  AXIOM ROVER BRAIN")
        log.info("  EEG:  %s  |  Gaze: %s", eeg, gaze)
        log.info("═"*50)

        async with websockets.serve(self._ws_handler, "localhost", self.port):
            # Start background loops
            tasks = [
                asyncio.create_task(self._rc_loop()),
                asyncio.create_task(self._eeg_loop()),
                asyncio.create_task(self._gaze_loop()),
                asyncio.create_task(self._ultrasonic_loop()),
            ]
            # Sequential startup: calibrate then drive
            await self._calibrate()
            await self._drive_loop()
            for t in tasks: t.cancel()

    async def shutdown(self):
        self._running = False
        if self.gaze_tracker: self.gaze_tracker.stop()
        if self._rc_ws:
            try: await self._send("S"); await self._rc_ws.close()
            except: pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true", help="Full sim")
    p.add_argument("--sim-eeg", action="store_true", help="Sim EEG only")
    p.add_argument("--no-gaze", action="store_true")
    p.add_argument("--port", type=int, default=DASHBOARD_PORT)
    a = p.parse_args()
    brain = RoverBrain(sim_eeg=a.sim_eeg or a.sim, use_gaze=not a.no_gaze, port=a.port)
    try: asyncio.run(brain.run())
    except KeyboardInterrupt: asyncio.run(brain.shutdown())

if __name__ == "__main__":
    main()
