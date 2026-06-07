#!/usr/bin/env bash
# start_rover.sh — Launch the full Axiom rover brain stack
#
# Spawns muse_bridge, rc_daemon, and rover_brain as background processes,
# opens the dashboard in the browser, and tails all logs in foreground.
# Ctrl-C kills everything cleanly.

set -euo pipefail
cd "$(dirname "$0")"

# ── Config ─────────────────────────────────────────────────────
SIM_MODE="${1:-}"  # pass --sim to skip hardware
LOG_DIR="/tmp/axiom_rover"
mkdir -p "$LOG_DIR"

MUSE_LOG="$LOG_DIR/muse_bridge.log"
RC_LOG="$LOG_DIR/rc_daemon.log"
BRAIN_LOG="$LOG_DIR/rover_brain.log"

PIDS=()

# ── Cleanup on exit ───────────────────────────────────────────
cleanup() {
    echo ""
    echo "Shutting down Axiom rover stack..."
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
    # Give processes a moment to stop motors
    sleep 1
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
    echo "All processes stopped."
}
trap cleanup EXIT INT TERM

# ── Stop any existing bridge ──────────────────────────────────
if python3 backend/muse_bridge.py --status 2>/dev/null | grep -q "connected"; then
    echo "Stopping existing muse_bridge..."
    python3 backend/muse_bridge.py --stop 2>/dev/null || true
    sleep 2
fi

# ── Activate venv if present ──────────────────────────────────
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

echo "═══════════════════════════════════════════════════"
echo "  AXIOM ROVER BRAIN — Full Stack Launcher"
echo "═══════════════════════════════════════════════════"

# ── 1. Muse Bridge ────────────────────────────────────────────
if [ "$SIM_MODE" = "--sim" ]; then
    echo "[1/3] Starting muse_bridge (SIMULATION)..."
    python3 backend/muse_bridge.py --sim > "$MUSE_LOG" 2>&1 &
else
    echo "[1/3] Starting muse_bridge (connecting to Muse S)..."
    python3 backend/muse_bridge.py > "$MUSE_LOG" 2>&1 &
fi
PIDS+=($!)
MUSE_PID=$!
echo "      PID=$MUSE_PID  log=$MUSE_LOG"

# Wait for bridge to be ready
echo "      Waiting for Muse connection..."
for i in $(seq 1 30); do
    if python3 backend/muse_bridge.py --status 2>/dev/null | grep -q "connected\|samples"; then
        echo "      Muse bridge ready!"
        break
    fi
    if ! kill -0 "$MUSE_PID" 2>/dev/null; then
        echo "      WARNING: muse_bridge exited. Check $MUSE_LOG"
        break
    fi
    sleep 1
done

# ── 2. RC Daemon ──────────────────────────────────────────────
echo "[2/3] Starting rc_daemon (BLE + USB → ws://localhost:8766)..."
python3 control/rc_daemon.py > "$RC_LOG" 2>&1 &
PIDS+=($!)
RC_PID=$!
echo "      PID=$RC_PID  log=$RC_LOG"
sleep 2

# ── 3. Rover Brain ────────────────────────────────────────────
BRAIN_ARGS=""
if [ "$SIM_MODE" = "--sim" ]; then
    BRAIN_ARGS="--sim"
fi
echo "[3/3] Starting rover_brain (ws://localhost:8767)..."
python3 backend/rover_brain.py $BRAIN_ARGS > "$BRAIN_LOG" 2>&1 &
PIDS+=($!)
BRAIN_PID=$!
echo "      PID=$BRAIN_PID  log=$BRAIN_LOG"
sleep 1

# ── 4. Open Dashboard ────────────────────────────────────────
DASHBOARD="$(pwd)/control/rover_dashboard.html"
echo ""
echo "Opening dashboard..."
open "$DASHBOARD" 2>/dev/null || xdg-open "$DASHBOARD" 2>/dev/null || echo "Open $DASHBOARD in your browser"

echo ""
echo "═══════════════════════════════════════════════════"
echo "  Stack running:"
echo "    Muse Bridge:  PID $MUSE_PID"
echo "    RC Daemon:    PID $RC_PID  → ws://localhost:8766"
echo "    Rover Brain:  PID $BRAIN_PID  → ws://localhost:8767"
echo "    Dashboard:    $DASHBOARD"
echo ""
echo "  Logs: tail -f $LOG_DIR/*.log"
echo "  Press Ctrl-C to stop everything"
echo "═══════════════════════════════════════════════════"
echo ""

# ── Tail all logs in foreground ───────────────────────────────
tail -f "$MUSE_LOG" "$RC_LOG" "$BRAIN_LOG" 2>/dev/null
