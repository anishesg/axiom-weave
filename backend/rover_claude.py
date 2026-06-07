#!/usr/bin/env python3
"""Rover Claude — autonomous rover driven by Claude vision via Vercel relay.

iPhone → Vercel /api/frame → laptop polls → Claude decides → BLE → rover
Dashboard on localhost:8769 lets you set missions in real time.
"""

import asyncio, json, logging, os, time
import websockets

try:
    import anthropic
except ImportError:
    print("pip install anthropic"); exit(1)

try:
    import httpx
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "httpx"])
    import httpx

try:
    import weave
    HAS_WEAVE = True
except ImportError:
    HAS_WEAVE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rover")

RC_WS = "ws://localhost:8766"
VERCEL = "https://rover-cam.vercel.app"
DASH_PORT = 8769
SPEED = 230

SYSTEM = """You are the autonomous navigation brain of a small wheeled rover robot.
You see the world through a single forward-facing camera mounted on the rover.

## Actions
- FORWARD: drive straight ahead
- LEFT: pivot left
- RIGHT: pivot right
- STOP: halt all motors
- DONE: mission complete — stop permanently

## Output format (strict JSON, nothing else)
{"action":"FORWARD"|"LEFT"|"RIGHT"|"STOP"|"DONE","obs":"what you see in 10 words","reason":"why this action in 5 words","confidence":0.0-1.0,"duration_ms":500-3000}

## Duration: 500ms=micro-correction, 1000ms=normal, 2000ms=clear path, 3000ms=wide open

## Rules
- KEEP MOVING unless blocked or mission is complete.
- People nearby? Go AROUND them.
- Work toward your mission gradually. Each action is one small step.
- If you've been turning same direction 3+ frames, try the other.
- When your mission target is directly in front of you and close (within ~30cm), output DONE.
- DONE means you achieved the goal. Only use DONE when the mission objective is clearly fulfilled.
- After DONE, the rover stops permanently until a new mission is set.
- If the mission is open-ended (like "explore"), never output DONE — keep exploring."""


class RoverClaude:
    def __init__(self):
        if os.environ.get("CLAUDE_CODE_USE_BEDROCK") or os.environ.get("USE_BEDROCK"):
            self.client = anthropic.AnthropicBedrock(
                aws_region=os.environ.get("AWS_REGION", "us-east-1"))
            self._model = os.environ.get("ANTHROPIC_DEFAULT_SONNET_MODEL",
                                         "us.anthropic.claude-sonnet-4-6")
            log.info("Bedrock: %s", self._model)
        else:
            self.client = anthropic.Anthropic()
            self._model = "claude-sonnet-4-20250514"

        self._http = httpx.Client(timeout=10)
        self._rc_ws = None
        self._dash_clients = set()
        self._running = False
        self._last_ts = 0
        self._n = 0
        self._history = []  # last N decisions for context
        self._mission = "Explore the environment. Navigate around obstacles. Keep moving forward."

        if HAS_WEAVE:
            try: weave.init("axiom-rover-claude")
            except: pass

    # ── RC daemon ──────────────────────────────────────────
    async def _rc_loop(self):
        while self._running:
            try:
                self._rc_ws = await websockets.connect(RC_WS)
                log.info("RC connected")
                await self._reset_rover()
                async for _ in self._rc_ws: pass
            except (ConnectionRefusedError, OSError): await asyncio.sleep(2)
            except websockets.exceptions.ConnectionClosed:
                self._rc_ws = None; await asyncio.sleep(1)

    async def _send(self, cmd):
        if self._rc_ws:
            try:
                await self._rc_ws.send(cmd)
                await asyncio.sleep(0.05)
            except: pass

    # ── Dashboard ──────────────────────────────────────────
    async def _dash_handler(self, ws):
        self._dash_clients.add(ws)
        log.info("Dashboard connected")
        await ws.send(json.dumps({
            "type": "init", "mission": self._mission,
            "history": self._history[-20:]
        }))
        try:
            async for msg in ws:
                try:
                    d = json.loads(msg)
                    if d.get("type") == "mission" and d.get("text", "").strip():
                        self._mission = d["text"].strip()
                        self._history = []
                        self._n = 0
                        self._last_ts = 0  # force fresh frame
                        log.info("NEW MISSION: %s", self._mission)
                        await self._reset_rover()
                        await self._bcast({"type": "mission_set", "mission": self._mission})
                except: pass
        except: pass
        finally: self._dash_clients.discard(ws)

    async def _bcast(self, obj):
        msg = json.dumps(obj)
        dead = set()
        for ws in list(self._dash_clients):
            try: await ws.send(msg)
            except: dead.add(ws)
        self._dash_clients -= dead

    # ── Vercel polling ─────────────────────────────────────
    def _poll(self):
        try:
            r = self._http.get(f"{VERCEL}/api/frame")
            d = r.json()
            if d.get("frame") and d.get("ts", 0) > self._last_ts:
                self._last_ts = d["ts"]
                return d["frame"]
        except Exception as e:
            log.warning("Poll: %s", e)
        return None

    def _post_decision(self, dec):
        try: self._http.post(f"{VERCEL}/api/decision", json=dec)
        except: pass

    # ── Claude ─────────────────────────────────────────────
    def _ask(self, frame_b64):
        # Build context from recent history
        history_text = ""
        if self._history:
            recent = self._history[-5:]
            history_text = "\n\nRecent actions (newest last):\n"
            for h in recent:
                history_text += f"  #{h['n']}: {h['action']} — {h.get('obs','')} — {h.get('reason','')}\n"

        user_text = f"""MISSION: {self._mission}
{history_text}
Frame #{self._n + 1}. Decide your next action. JSON only."""

        resp = self.client.messages.create(
            model=self._model,
            max_tokens=120,
            system=SYSTEM,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": frame_b64}},
                {"type": "text", "text": user_text}
            ]}]
        )
        text = resp.content[0].text.strip()
        try:
            s = text.index("{")
            e = text.index("}", s) + 1
            return json.loads(text[s:e])
        except:
            for a in ["FORWARD", "LEFT", "RIGHT", "STOP"]:
                if a in text.upper():
                    return {"action": a, "obs": "parse fallback", "reason": text[:40], "confidence": 0.5}
            return {"action": "FORWARD", "obs": "parse error", "reason": "defaulting forward", "confidence": 0.3}

    def _to_cmd(self, d):
        a = d.get("action", "STOP").upper()
        c = max(d.get("confidence", 0.5), 0.7)
        s = int(SPEED * c)
        if a == "FORWARD": return f"F{s}"
        if a == "LEFT": return f"L{s}"
        if a == "RIGHT": return f"R{s}"
        return "S"  # STOP and DONE both map to S

    # ── Rover Reset ──────────────────────────────────────
    async def _reset_rover(self):
        """Clean motor state — send commands slowly so BLE doesn't fragment."""
        log.info("Resetting rover motors...")
        for cmd in ["S", "V200", "M0=0", "M1=0", "M2=0", "M3=0"]:
            await self._send(cmd)
            await asyncio.sleep(0.5)
        await self._send("S")
        await asyncio.sleep(0.3)
        log.info("Rover reset complete")

    # ── Drive ──────────────────────────────────────────────
    async def _drive(self):
        log.info("Waiting for camera frames...")
        loop = asyncio.get_event_loop()

        while self._running:
            frame = await loop.run_in_executor(None, self._poll)
            if not frame:
                await asyncio.sleep(0.5)
                continue

            t0 = time.time()
            try:
                dec = await loop.run_in_executor(None, self._ask, frame)
            except Exception as e:
                log.warning("Claude: %s", e)
                dec = {"action": "FORWARD", "obs": "api error", "reason": "keep moving", "confidence": 0.3}
            lat = time.time() - t0

            self._n += 1
            cmd = self._to_cmd(dec)
            dur = min(dec.get("duration_ms", 2000), 3000) / 1000.0

            entry = {
                "n": self._n, "action": dec["action"],
                "obs": dec.get("obs", ""), "reason": dec.get("reason", ""),
                "confidence": dec.get("confidence", 0),
                "cmd": cmd, "latency": round(lat, 2), "duration": round(dur, 1),
                "mission": self._mission, "time": time.time()
            }
            self._history.append(entry)
            if len(self._history) > 50:
                self._history = self._history[-50:]

            log.info("#%d %s %s (%.0f%%) %.1fs | %s | %s",
                     self._n, dec["action"], cmd,
                     dec.get("confidence", 0) * 100, lat,
                     dec.get("obs", ""), dec.get("reason", ""))

            await loop.run_in_executor(None, self._post_decision, dec)
            await self._bcast({"type": "decision", **entry})

            if dec.get("action", "").upper() == "DONE":
                log.info("MISSION COMPLETE — rover stopped")
                await self._send("S")
                await self._bcast({"type": "done", "reason": dec.get("reason", ""),
                                   "obs": dec.get("obs", ""), "total": self._n})
                # Wait for new mission
                while self._running and self._n == entry["n"]:
                    await asyncio.sleep(0.5)
                continue

            steps = max(1, int(dur / 0.3))
            for _ in range(steps):
                await self._send(cmd)
                await asyncio.sleep(0.3)

    # ── Main ───────────────────────────────────────────────
    async def run(self):
        self._running = True
        log.info("═" * 50)
        log.info("  AXIOM ROVER — Claude Vision Autopilot")
        log.info("  Camera:    %s", VERCEL)
        log.info("  Dashboard: http://localhost:%d", DASH_PORT)
        log.info("═" * 50)

        async with websockets.serve(self._dash_handler, "localhost", DASH_PORT):
            await asyncio.gather(self._rc_loop(), self._drive())

if __name__ == "__main__":
    try: asyncio.run(RoverClaude().run())
    except KeyboardInterrupt: pass
