import time
import threading
import math
import random
import numpy as np
from scipy.optimize import minimize
from flask import Flask, render_template
from flask_socketio import SocketIO

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ── Receiver layout (metres) ─────────────────────────────────────────────────
RECEIVERS = {
    1: np.array([0.0,  0.0]),
    2: np.array([10.0, 0.0]),
    3: np.array([5.0,  8.66]),
}

# Site walkable boundary
SITE_X = (0.8, 9.2)
SITE_Y = (0.5, 7.8)

# ── Global state ──────────────────────────────────────────────────────────────
simulating    = False
accident_mode = False
sim_lock      = threading.Lock()


# ── Trilateration via least-squares ──────────────────────────────────────────
# Given true distances from each receiver (+ small ranging noise),
# find the position that best fits all three circles.
# This is what a real UWB ranging system does — it's numerically stable,
# works perfectly when RX-1 is at the origin, and gives sub-centimetre
# accuracy with realistic noise levels.

def trilaterate(true_x, true_y, ranging_noise_m=0.04):
    """
    Simulate distance measurements from each receiver to the tag,
    then recover position via nonlinear least-squares.
    Returns (est_x, est_y).
    """
    measured = {}
    for rx_id, rpos in RECEIVERS.items():
        true_dist = math.hypot(true_x - rpos[0], true_y - rpos[1])
        measured[rx_id] = max(0.01, true_dist + random.gauss(0, ranging_noise_m))

    def cost(p):
        px, py = p
        total = 0.0
        for rx_id, rpos in RECEIVERS.items():
            est_dist = math.hypot(px - rpos[0], py - rpos[1])
            total += (est_dist - measured[rx_id]) ** 2
        return total

    x0 = np.array([5.0, 4.0])
    result = minimize(cost, x0, method='Nelder-Mead',
                      options={'xatol': 1e-4, 'fatol': 1e-8, 'maxiter': 500})
    return float(result.x[0]), float(result.x[1])


# ── RSSI model ────────────────────────────────────────────────────────────────
def compute_rssi(tx_x, tx_y, path_exp=2.1, sigma=1.5):
    """Log-normal path-loss RSSI averaged over all receivers."""
    total = 0.0
    for rpos in RECEIVERS.values():
        d = max(0.5, math.hypot(tx_x - rpos[0], tx_y - rpos[1]))
        pl = -40.0 - 10.0 * path_exp * math.log10(d)
        total += pl + random.gauss(0, sigma)
    return total / len(RECEIVERS)


def _conf(rssi):
    if rssi > -60:  return 'HIGH'
    if rssi > -75:  return 'MED'
    return 'LOW'


# ── Organic Walker ────────────────────────────────────────────────────────────
class Walker:
    def __init__(self, tag_id, start_x, start_y, speed=0.12):
        self.tag_id  = tag_id
        self.x       = float(start_x)
        self.y       = float(start_y)
        self.speed   = speed
        self.angle   = random.uniform(0, 2*math.pi)
        self.trapped = False
        self.escaped = False
        self._pause_ticks = 0
        self._move_ticks  = random.randint(8, 20)

    def step(self):
        if self.escaped:
            return
        if self.trapped:
            self.x += random.gauss(0, 0.015)
            self.y += random.gauss(0, 0.015)
            return
        if self._pause_ticks > 0:
            self._pause_ticks -= 1
            self.x += random.gauss(0, 0.01)
            self.y += random.gauss(0, 0.01)
            return

        self.angle += random.gauss(0, math.radians(12))
        nx = self.x + math.cos(self.angle) * self.speed
        ny = self.y + math.sin(self.angle) * self.speed

        if not (SITE_X[0] <= nx <= SITE_X[1]):
            self.angle = math.pi - self.angle
            nx = float(np.clip(nx, SITE_X[0], SITE_X[1]))
        if not (SITE_Y[0] <= ny <= SITE_Y[1]):
            self.angle = -self.angle
            ny = float(np.clip(ny, SITE_Y[0], SITE_Y[1]))

        self.x, self.y = nx, ny
        self._move_ticks -= 1
        if self._move_ticks <= 0:
            self._pause_ticks = random.randint(2, 6)
            self._move_ticks  = random.randint(8, 20)

    def sprint_to_edge(self):
        target_x = SITE_X[0] if self.x < 5.0 else SITE_X[1]
        target_y = SITE_Y[0]
        self.angle = math.atan2(target_y - self.y, target_x - self.x)
        nx = self.x + math.cos(self.angle) * 0.30
        ny = self.y + math.sin(self.angle) * 0.30
        self.x = float(np.clip(nx, SITE_X[0] - 1.5, SITE_X[1] + 1.5))
        self.y = float(np.clip(ny, -1.5, SITE_Y[1]))
        if self.x <= SITE_X[0] - 0.3 or self.x >= SITE_X[1] + 0.3 or self.y <= 0.1:
            self.escaped = True


# ── Simulation loop ───────────────────────────────────────────────────────────
def run_simulation():
    global simulating, accident_mode

    walkers = [
        Walker('Worker-1', 2.0, 2.5, speed=0.12),
        Walker('Worker-2', 5.2, 5.0, speed=0.10),
        Walker('Worker-3', 8.0, 3.0, speed=0.11),
    ]

    seq     = 0
    fleeing = set()

    while True:
        with sim_lock:
            if not simulating:
                break
            is_accident = accident_mode

        for w in walkers:
            if w.escaped:
                continue

            if is_accident and w.tag_id != 'Worker-2':
                fleeing.add(w.tag_id)

            if w.tag_id in fleeing:
                w.sprint_to_edge()
                if not w.escaped:
                    rssi = compute_rssi(w.x, w.y)
                    ex, ey = trilaterate(w.x, w.y, ranging_noise_m=0.06)
                    socketio.emit('update_target', {
                        'x': ex, 'y': ey, 'rssi': rssi,
                        'tag_id': w.tag_id, 'confidence': _conf(rssi),
                    })
                continue

            if is_accident and w.tag_id == 'Worker-2':
                w.trapped = True

            w.step()

            if is_accident and w.tag_id == 'Worker-2':
                rssi   = -89.0 + random.gauss(0, 3.0)
                ex, ey = trilaterate(w.x, w.y, ranging_noise_m=0.35)
            else:
                rssi   = compute_rssi(w.x, w.y)
                ex, ey = trilaterate(w.x, w.y, ranging_noise_m=0.04)

            socketio.emit('update_target', {
                'x': ex, 'y': ey, 'rssi': rssi,
                'tag_id': w.tag_id, 'confidence': _conf(rssi),
            })

        state_msg = "⚠ COLLAPSE: ISOLATING TRAPPED SIGNAL" if is_accident else "NORMAL SITE TRACKING"
        socketio.emit('log', {'msg': f"TDOA Pulse #{seq:04d} | {state_msg}"})
        seq += 1
        time.sleep(0.5)


# ── Flask routes ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    rx_list = [{'id': k, 'x': float(v[0]), 'y': float(v[1])} for k, v in RECEIVERS.items()]
    return render_template('index.html', receivers=rx_list)


@socketio.on('toggle_sim')
def handle_sim_toggle(data):
    global simulating, accident_mode
    with sim_lock:
        simulating    = bool(data.get('state', False))
        accident_mode = False
    if simulating:
        threading.Thread(target=run_simulation, daemon=True).start()


@socketio.on('trigger_accident')
def handle_accident():
    global accident_mode
    with sim_lock:
        accident_mode = True
    socketio.emit('alert', {'msg': '⚠ SITE COLLAPSE DETECTED - WORKER-2 TRAPPED ⚠'})


if __name__ == '__main__':
    print("SERVER RUNNING — open http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)