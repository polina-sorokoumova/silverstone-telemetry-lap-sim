"""Silverstone lap-time simulator: quasi-steady-state point-mass model

Install:  pip install numpy scipy matplotlib
"""
import math
from datetime import timedelta
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.gridspec import GridSpec

# ============================================================
# 1. SETTINGS
# ============================================================
G = 9.81                  # m/s^2
V_CAP = 120.0             # numerical cap on speed (432 km/h), NOT a car parameter

TARGET_DS = 1.0           # Target spatial resolution, m
COORD_SMOOTH_WINDOW = 9   # Odd number of samples
CURVATURE_SMOOTH_WINDOW = 15
MAX_ITER = 1000
TOLERANCE = 1e-7

# --- Real telemetry ---
USE_TELEMETRY = True
TELEMETRY_YEAR = 2026
TELEMETRY_EVENT = "Silverstone"
TELEMETRY_SESSION = "Qualifying"    # OpenF1 session name: "Qualifying", "Race", "Practice 1"...
CALIBRATION_DRIVER = None   # None = driver with the fastest lap
HOLDOUT_DRIVER = None       # None = driver with the 2nd fastest lap (not used for fitting)

# --- Calibration ---
CALIBRATE = True
RESIDUAL_STEP = 5           # use every 5th grid point (5 m) in the fit
TIME_WEIGHT = 20.0          # lap-time error weight (km/h-equivalent per second)
PRIOR_WEIGHT = 30.0         # weak pull towards the initial values (regularisation)

# --- Visualisation ---
SHOW_PLOTS = True
ANIMATE = False             # replay of the whole lap
SAVE_GIF = True
ANIM_SPEEDUP = 4.0          # animation runs 4x faster than real time
ANIM_FPS = 15

# --- Corner analysis (zoom on one corner + GG diagram) ---
CORNER_ANALYSIS = True
CORNER = None               # corner number from corners_overview.png / console table; None = slowest
CORNER_WINDOW_M = 250       # metres before and after the apex
CORNER_SLOWMO = 0.5         # 0.5 = half of real speed
CORNER_MAX_RADIUS = 400.0   # a curvature peak with a smaller radius counts as a corner

SCRIPT_DIR = Path(__file__).resolve().parent
CSV_PATH = SCRIPT_DIR / "racetrack-database" / "racelines" / "Silverstone.csv"
CACHE_DIR = SCRIPT_DIR / "f1_cache"


# ============================================================
# 2. CAR MODEL
# ============================================================
@dataclass(frozen=True)
class Car:
    """Per-unit-mass parameters (SI). Initial values are assumptions."""
    mu: float = 2.0           # lateral grip coefficient
    mu_trac: float = 1.4      # traction grip coefficient (driven wheels)
    mu_brake: float = 1.4     # braking grip coefficient
    c_down: float = 0.0035    # downforce per unit mass: F/m = c_down * v^2, 1/m
    p_spec: float = 850.0     # specific power at the wheels, W/kg
    cd_spec: float = 0.0009   # drag per unit mass: 0.5*rho*CdA/m, 1/m


PARAM_NAMES = [f.name for f in fields(Car)]
BOUNDS = {
    "mu": (1.0, 3.5), "mu_trac": (0.8, 2.5), "mu_brake": (0.8, 3.0),
    "c_down": (0.001, 0.008), "p_spec": (500.0, 1200.0), "cd_spec": (0.0004, 0.0016),
}


def car_to_vector(car):
    return np.array([getattr(car, n) for n in PARAM_NAMES], dtype=float)


def vector_to_car(vec):
    return Car(**{n: float(x) for n, x in zip(PARAM_NAMES, vec)})


def corner_speed_limits(curvature, car):
    """Max speed from lateral grip: v^2*k <= mu*(G + c_down*v^2). Vectorised."""
    k = np.abs(curvature)
    denom = k - car.mu * car.c_down
    limit = np.full_like(k, V_CAP)
    ok = denom > 1e-12
    limit[ok] = np.minimum(np.sqrt(car.mu * G / denom[ok]), V_CAP)
    return limit


def grip_fraction(v, kappa, car):
    """Friction ellipse: share of tyre grip left for longitudinal force."""
    lateral = v * v * abs(kappa)
    available = car.mu * (G + car.c_down * v * v)
    return math.sqrt(max(0.0, 1.0 - (lateral / available) ** 2))


def accel(v, kappa, car):
    """Forward acceleration: min(traction, power) minus drag, m/s^2."""
    traction = car.mu_trac * (G + car.c_down * v * v) * grip_fraction(v, kappa, car)
    power = car.p_spec / max(v, 1.0)
    return max(min(traction, power) - car.cd_spec * v * v, 0.0)


def decel(v, kappa, car):
    """Braking deceleration (positive): tyres + drag, m/s^2."""
    tyres = car.mu_brake * (G + car.c_down * v * v) * grip_fraction(v, kappa, car)
    return tyres + car.cd_spec * v * v


# ============================================================
# 3. PERIODIC SMOOTHING AND DIFFERENTIATION
# ============================================================
def smooth_circular(values, window):
    """Moving average with periodic boundary conditions."""
    values = np.asarray(values, dtype=float)
    if window <= 1:
        return values.copy()
    if window % 2 == 0:
        window += 1
    if window > len(values):
        raise ValueError("Smoothing window exceeds data length.")
    pad = window // 2
    kernel = np.ones(window, dtype=float) / window
    extended = np.concatenate((values[-pad:], values, values[:pad]))
    return np.convolve(extended, kernel, mode="valid")


def periodic_derivative(values, ds):
    return (np.roll(values, -1) - np.roll(values, 1)) / (2.0 * ds)


def calculate_curvature(x, y, ds):
    """Signed curvature of a periodic planar trajectory, 1/m."""
    dx = periodic_derivative(x, ds)
    dy = periodic_derivative(y, ds)
    ddx = (np.roll(x, -1) - 2.0 * x + np.roll(x, 1)) / ds**2
    ddy = (np.roll(y, -1) - 2.0 * y + np.roll(y, 1)) / ds**2
    denominator = (dx**2 + dy**2) ** 1.5
    curvature = np.zeros_like(x)
    valid = denominator > 1e-12
    curvature[valid] = (dx[valid] * ddy[valid] - dy[valid] * ddx[valid]) / denominator[valid]
    return curvature


# ============================================================
# 4. TRACK LOADING
# ============================================================
def load_track(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"Track file not found: {csv_path}")

    data = np.loadtxt(csv_path, delimiter=",", comments="#", ndmin=2)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("CSV must contain x and y coordinate columns.")
    points = data[:, :2]
    if len(points) < 3:
        raise ValueError("At least three track points are required.")
    if not np.all(np.isfinite(points)):
        raise ValueError("Track coordinates contain NaN or infinity.")

    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.any(np.diff(points, axis=0) != 0, axis=1)
    points = points[keep]
    if len(points) > 1 and np.allclose(points[-1], points[0], rtol=0.0, atol=1e-9):
        points = points[:-1]
    if len(points) < 3:
        raise ValueError("Not enough distinct points to form a loop.")

    closed = np.vstack((points, points[0]))
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if np.any(seg <= 0):
        raise ValueError("Track contains zero-length segments.")
    total_length = float(np.sum(seg))

    n = max(3, int(math.ceil(total_length / TARGET_DS)))
    ds = total_length / n
    s_original = np.concatenate(([0.0], np.cumsum(seg)))
    s = np.arange(n, dtype=float) * ds
    x = np.interp(s, s_original, closed[:, 0])
    y = np.interp(s, s_original, closed[:, 1])

    x_smooth = smooth_circular(x, COORD_SMOOTH_WINDOW)
    y_smooth = smooth_circular(y, COORD_SMOOTH_WINDOW)
    curvature = smooth_circular(calculate_curvature(x_smooth, y_smooth, ds),
                                CURVATURE_SMOOTH_WINDOW)
    return x, y, s, curvature, ds, total_length


# ============================================================
# 5. SPEED PROFILE
# ============================================================
def solve_speed_profile(v_limit, curvature, ds, car):
    """Cyclic forward/backward iteration.

    The lap is rotated to start at the slowest corner (where the car is surely
    at its grip limit), which makes the cyclic problem well-posed.
    """
    n = len(v_limit)
    k = int(np.argmin(v_limit))
    kap = np.roll(curvature, -k)
    v = np.roll(v_limit, -k).copy()
    limit = v.copy()

    converged = False
    iteration = 0
    for iteration in range(1, MAX_ITER + 1):
        previous = v.copy()

        for i in range(n - 1, -1, -1):          # braking (backward)
            j = (i + 1) % n
            v_can = math.sqrt(v[j] ** 2 + 2.0 * decel(v[j], kap[j], car) * ds)
            if v_can < v[i]:
                v[i] = v_can

        for i in range(1, n):                   # acceleration (forward)
            j = i - 1
            v_can = math.sqrt(v[j] ** 2 + 2.0 * accel(v[j], kap[j], car) * ds)
            if v_can < v[i]:
                v[i] = v_can

        np.minimum(v, limit, out=v)
        if np.max(np.abs(v - previous)) < TOLERANCE:
            converged = True
            break

    return np.roll(v, k), iteration, converged


def simulate(car, curvature, ds):
    v_limit = corner_speed_limits(curvature, car)
    v, iterations, converged = solve_speed_profile(v_limit, curvature, ds, car)
    return v, v_limit, iterations, converged


def validate_profile(v, curvature, ds, car):
    if not np.all(np.isfinite(v)):
        raise ValueError("Calculated speed contains invalid values.")
    if np.any(v <= 0):
        raise ValueError("Non-positive speed detected.")

    n = len(v)
    worst = 0.0
    for i in range(n):
        j = (i + 1) % n
        worst = max(worst, v[i] ** 2 - (v[j] ** 2 + 2.0 * decel(v[j], curvature[j], car) * ds))
        worst = max(worst, v[j] ** 2 - (v[i] ** 2 + 2.0 * accel(v[i], curvature[i], car) * ds))
    if worst > 1e-3:
        raise RuntimeError(f"Speed profile violates a longitudinal constraint by {worst:.2e} m2/s2.")


def lap_time_from_speed(v, ds):
    v_average = (v + np.roll(v, -1)) / 2.0
    if np.any(v_average <= 0):
        raise ValueError("Zero average speed found; lap time cannot be calculated.")
    return float(np.sum(ds / v_average))


def format_time(t):
    minutes = int(t // 60)
    return f"{minutes}:{t - 60 * minutes:06.3f}"


# ============================================================
# 6. REAL TELEMETRY (OpenF1)
# ============================================================
# OpenF1Source provides:  .label, .ranked_drivers(), .lap_telemetry(driver)
# lap_telemetry returns {"driver", "lap_time" (s), "s" (m), "v" (m/s)}.

class OpenF1Source:
    """OpenF1 REST API: free, no account for historical sessions (2023+).
    Limits: ~3 requests/s, 30/min. Car data is sampled at only ~3.7 Hz
    (about 20 m between samples at 300 km/h), which blunts sharp speed
    minima: expect a higher error floor than high-rate telemetry."""

    BASE = "https://api.openf1.org/v1"

    def __init__(self, year, circuit, session_name):
        CACHE_DIR.mkdir(exist_ok=True)
        sessions = []
        for key, value in (("circuit_short_name", circuit), ("location", circuit),
                           ("country_name", "Great Britain"), ("country_name", "United Kingdom")):
            sessions = self._get("sessions", [("year", "=", year), (key, "=", value),
                                              ("session_name", "=", session_name)])
            if sessions:
                break
        if not sessions:
            raise RuntimeError(f"OpenF1: no session found for {year} {circuit} {session_name}")
        self.key = sessions[0]["session_key"]
        self.label = f"OpenF1 {year} {circuit} {session_name} (session {self.key})"

        drivers = self._get("drivers", [("session_key", "=", self.key)])
        self.acronym = {d["driver_number"]: d.get("name_acronym", str(d["driver_number"]))
                        for d in drivers}
        self.laps = self._get("laps", [("session_key", "=", self.key)])

    def _get(self, endpoint, conditions):
        import hashlib
        import json
        import time
        import urllib.error
        import urllib.parse
        import urllib.request

        query = "&".join(f"{k}{op}{urllib.parse.quote(str(v), safe=':')}" for k, op, v in conditions)
        url = f"{self.BASE}/{endpoint}?{query}"
        cache = CACHE_DIR / f"openf1_{hashlib.md5(url.encode()).hexdigest()}.json"
        if cache.is_file():
            return json.loads(cache.read_text(encoding="utf-8"))

        for attempt in range(4):
            time.sleep(0.5)  # stay below the rate limit
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "silverstone-lap-simulator"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:      # OpenF1 answers 404 when nothing matches
                    data = []
                    break
                if exc.code == 429 and attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise
        cache.write_text(json.dumps(data), encoding="utf-8")
        return data

    def _best_lap(self, number):
        mine = [l for l in self.laps if l["driver_number"] == number
                and l.get("lap_duration") and l.get("date_start")]
        return min(mine, key=lambda l: l["lap_duration"]) if mine else None

    def ranked_drivers(self):
        best = {}
        for number, name in self.acronym.items():
            lap = self._best_lap(number)
            if lap:
                best[name] = lap["lap_duration"]
        return sorted(best, key=best.get)

    def lap_telemetry(self, driver):
        import pandas as pd

        number = next(n for n, name in self.acronym.items() if name == driver)
        lap = self._best_lap(number)
        t0 = pd.Timestamp(lap["date_start"])
        t1 = t0 + timedelta(seconds=float(lap["lap_duration"]))
        margin = timedelta(seconds=0.5)
        rows = self._get("car_data", [("session_key", "=", self.key),
                                      ("driver_number", "=", number),
                                      ("date", ">=", (t0 - margin).round("us").isoformat()),
                                      ("date", "<", (t1 + margin).round("us").isoformat())])
        if len(rows) < 20:
            raise RuntimeError(f"OpenF1: too little car data for {driver} ({len(rows)} samples)")

        stamps = pd.to_datetime([r["date"] for r in rows])
        t = np.asarray((stamps - stamps[0]).total_seconds(), dtype=float)
        v = np.array([r["speed"] for r in rows], dtype=float) / 3.6
        order = np.argsort(t)
        t, v = t[order], v[order]
        ok = np.diff(t, prepend=-1.0) > 0
        t, v = t[ok], v[ok]

        s = np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))))
        return {"driver": driver, "lap_time": float(lap["lap_duration"]), "s": s, "v": v}


def make_source():
    return OpenF1Source(TELEMETRY_YEAR, TELEMETRY_EVENT, TELEMETRY_SESSION)


def real_speed_on_grid(real, s_grid, track_length):
    """Distance integrated from speed != CSV length, so rescale it first."""
    s_scaled = real["s"] * (track_length / real["s"][-1])
    return np.interp(s_grid, s_scaled, real["v"])


def circular_best_shift(a, b):
    a = a - a.mean()
    b = b - b.mean()
    corr = np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b))).real
    k = int(np.argmax(corr))
    return k, float(corr[k])


def align_real(v_ref, v_real_grid):
    """Rotate (and if needed reverse) the real lap to match the CSV start/direction."""
    best = None
    for flipped in (False, True):
        cand = v_real_grid[::-1] if flipped else v_real_grid
        k, score = circular_best_shift(v_ref, cand)
        if best is None or score > best[0]:
            best = (score, k, flipped)
    _, k, flipped = best
    return np.roll(v_real_grid[::-1] if flipped else v_real_grid, k), flipped


def metrics(v_sim, v_real_aligned, ds):
    err = v_sim - v_real_aligned
    t_sim = lap_time_from_speed(v_sim, ds)
    t_real = lap_time_from_speed(np.maximum(v_real_aligned, 1.0), ds)
    return {"rmse_kmh": float(np.sqrt(np.mean(err**2)) * 3.6),
            "bias_kmh": float(np.mean(err) * 3.6),     # > 0: simulation too fast
            "t_sim": t_sim, "t_real": t_real, "dt": t_sim - t_real}


# ============================================================
# 7. CALIBRATION
# ============================================================
def calibrate(car0, curvature, ds, v_real_aligned, t_target):
    """Fit car parameters so the simulated speed trace matches the real one."""
    from scipy.optimize import least_squares

    theta0 = car_to_vector(car0)
    lower = np.array([BOUNDS[n][0] for n in PARAM_NAMES])
    upper = np.array([BOUNDS[n][1] for n in PARAM_NAMES])
    idx = np.arange(0, len(curvature), RESIDUAL_STEP)

    def residuals(theta):
        car = vector_to_car(theta)
        v, _, _, _ = simulate(car, curvature, ds)
        r_speed = (v[idx] - v_real_aligned[idx]) * 3.6
        r_time = (lap_time_from_speed(v, ds) - t_target) * TIME_WEIGHT
        r_prior = PRIOR_WEIGHT * np.log(theta / theta0)
        return np.concatenate((r_speed, [r_time], r_prior))

    result = least_squares(residuals, theta0, bounds=(lower, upper),
                           x_scale=np.abs(theta0), diff_step=1e-3, max_nfev=40)
    return vector_to_car(result.x)


def print_param_table(car_a, car_b):
    print(f"\n{'parameter':<10} {'initial':>10} {'calibrated':>12}")
    for n in PARAM_NAMES:
        print(f"{n:<10} {getattr(car_a, n):>10.4f} {getattr(car_b, n):>12.4f}")


# ============================================================
# 8. PLOTS AND ANIMATION
# ============================================================
def make_plots(s, x, y, v, v_limit, lines, title_extra):
    """lines: list of (label, speed array in m/s, style kwargs)."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

    ax[0].plot(s, v_limit * 3.6, "--", color="gray", linewidth=0.8, label="Corner speed limit")
    for label, vel, style in lines:
        ax[0].plot(s, vel * 3.6, linewidth=1.0, label=label, **style)
    ax[0].set_ylim(0, v.max() * 3.6 * 1.1)
    ax[0].set_xlabel("Distance along track (m)")
    ax[0].set_ylabel("Speed (km/h)")
    ax[0].set_title(f"Silverstone speed profile{title_extra}")
    ax[0].legend()
    ax[0].grid(True)

    sc = ax[1].scatter(x, y, c=v * 3.6, s=4, cmap="turbo")
    ax[1].set_aspect("equal", adjustable="box")
    ax[1].set_xlabel("x (m)")
    ax[1].set_ylabel("y (m)")
    ax[1].set_title("Track coloured by calculated speed")
    fig.colorbar(sc, ax=ax[1], label="Speed (km/h)")

    plt.tight_layout()
    out = SCRIPT_DIR / "lap_silverstone.png"
    plt.savefig(out, dpi=150)
    print(f"Plot saved to: {out}")


def animate_lap(x, y, s, v_sim, ds, v_real=None, gif_path=None):
    """Markers driving around the track in real (scaled) time.

    Red = simulation, blue = real telemetry ("ghost"). A marker that finishes
    its lap waits at the start/finish line.
    """
    def time_axis(v):
        dt = ds / ((v + np.roll(v, -1)) / 2.0)
        return np.concatenate(([0.0], np.cumsum(dt)[:-1])), float(np.sum(dt))

    t_sim, T_sim = time_axis(v_sim)
    runs = [("Simulation", "tab:red", v_sim, t_sim, T_sim)]
    if v_real is not None:
        t_r, T_r = time_axis(np.maximum(v_real, 1.0))
        runs.append(("Real telemetry", "tab:blue", np.maximum(v_real, 1.0), t_r, T_r))

    t_end = max(r[4] for r in runs)
    t_frames = np.arange(int(t_end / ANIM_SPEEDUP * ANIM_FPS) + 1) * ANIM_SPEEDUP / ANIM_FPS

    fig, (ax_map, ax_v) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    ax_map.plot(x, y, color="lightgray", linewidth=3, zorder=1)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_title("Lap replay")
    ax_map.axis("off")

    for _, color, vel, _, _ in runs:
        ax_v.plot(s, vel * 3.6, color=color, linewidth=0.9, alpha=0.7)
    ax_v.set_xlabel("Distance along track (m)")
    ax_v.set_ylabel("Speed (km/h)")
    ax_v.grid(True)

    dots, cursors = [], []
    for name, color, _, _, _ in runs:
        dot, = ax_map.plot([], [], "o", color=color, markersize=11, zorder=3, label=name)
        cur = ax_v.axvline(0, color=color, linewidth=1.2)
        dots.append(dot)
        cursors.append(cur)
    ax_map.legend(loc="upper right")
    info = ax_map.text(0.02, 0.02, "", transform=ax_map.transAxes, family="monospace", fontsize=9)

    def index_at(t, t_arr, total):
        return int(np.clip(np.searchsorted(t_arr, min(t, total), side="right") - 1, 0, len(t_arr) - 1))

    def update(frame):
        t = t_frames[frame]
        text = [f"t = {t:6.1f} s"]
        for (name, _, vel, t_arr, total), dot, cur in zip(runs, dots, cursors):
            i = index_at(t, t_arr, total)
            dot.set_data([x[i]], [y[i]])
            cur.set_xdata([s[i], s[i]])
            text.append(f"{name[:5]:<5} {vel[i] * 3.6:5.0f} km/h")
        info.set_text("\n".join(text))
        return dots + cursors + [info]

    anim = FuncAnimation(fig, update, frames=len(t_frames), interval=1000 / ANIM_FPS, blit=False)

    if gif_path is not None:
        anim.save(gif_path, writer=PillowWriter(fps=ANIM_FPS), dpi=80)
        print(f"Animation saved to: {gif_path}")
    return anim  # keep a reference, otherwise it gets garbage-collected


# ============================================================
# 8b. CORNER ANALYSIS: zoom on one corner + GG diagram
# ============================================================
def find_corners(curvature, v, ds):
    """Corners = peaks of |curvature|. Returns a list sorted along the lap."""
    from scipy.signal import find_peaks

    k = np.abs(curvature)
    n = len(k)
    peaks, _ = find_peaks(np.tile(k, 3), height=1.0 / CORNER_MAX_RADIUS,
                          distance=max(1, int(80 / ds)), prominence=0.002)
    half = int(40 / ds)
    corners = []
    for p in peaks:
        if not (n <= p < 2 * n):        # keep the middle copy only
            continue
        i = p - n
        window = (np.arange(i - half, i + half + 1)) % n
        corners.append({"i": int(i), "s": i * ds, "radius": 1.0 / k[i],
                        "v_min": float(v[window].min())})
    return corners


def plot_corner_overview(x, y, corners, chosen):
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(x, y, color="lightgray", linewidth=4, zorder=1)
    for number, c in enumerate(corners, start=1):
        is_chosen = number == chosen
        ax.plot(x[c["i"]], y[c["i"]], "o", markersize=15 if is_chosen else 11,
                color="tab:red" if is_chosen else "tab:blue", zorder=3)
        ax.text(x[c["i"]], y[c["i"]], str(number), color="white", ha="center",
                va="center", fontsize=8, fontweight="bold", zorder=4)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title("Corners (red = analysed)")
    out = SCRIPT_DIR / "corners_overview.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Corner overview saved to: {out}")


def gg_limits(v, car):
    """Grip limits at speed v, in g: (lateral, braking, max acceleration at zero lateral)."""
    down = G + car.c_down * v * v
    lateral = car.mu * down / G
    braking = (car.mu_brake * down + car.cd_spec * v * v) / G
    drive = (min(car.mu_trac * down, car.p_spec / max(v, 1.0)) - car.cd_spec * v * v) / G
    return lateral, braking, max(drive, 0.0)


def gg_envelope(v, car, count=121):
    """Boundary of the model's friction ellipse at speed v (lateral g, longitudinal g)."""
    lateral_max = car.mu * (G + car.c_down * v * v)
    lat = np.linspace(-lateral_max, lateral_max, count)
    f = np.sqrt(np.maximum(0.0, 1.0 - (lat / lateral_max) ** 2))
    down = G + car.c_down * v * v
    drag = car.cd_spec * v * v
    top = np.maximum(np.minimum(car.mu_trac * down * f, car.p_spec / max(v, 1.0)) - drag, 0.0)
    bottom = -(car.mu_brake * down * f + drag)
    xs = np.concatenate((lat, lat[::-1])) / G
    ys = np.concatenate((top, bottom[::-1])) / G
    return xs, ys


def accelerations(v, curvature, ds):
    """Lateral (signed, left>0) and longitudinal acceleration in g along the lap."""
    a_lat = v * v * curvature / G
    a_long = (np.roll(v, -1) ** 2 - np.roll(v, 1) ** 2) / (4.0 * ds) / G
    return a_lat, a_long


def grip_usage(a_lat, a_long, v, car):
    """Tyre grip usage, %: friction-ellipse combination of lateral and longitudinal
    TYRE force (drag and the engine power limit are not tyre forces)."""
    down = (G + car.c_down * v * v) / G           # in g
    drag = car.cd_spec * v * v / G                # in g
    lateral_limit = car.mu * down
    if a_long < 0:
        tyre_long = max(-a_long - drag, 0.0) / (car.mu_brake * down)
    else:
        tyre_long = (a_long + drag) / (car.mu_trac * down)
    return 100.0 * math.hypot(a_lat / lateral_limit, tyre_long)


def corner_analysis(x, y, s, v_sim, v_real, curvature, ds, car, corners, number, show_gif=True):
    n = len(v_sim)
    c = corners[number - 1]
    half = int(CORNER_WINDOW_M / ds)
    idx = (c["i"] - half + np.arange(2 * half + 1)) % n
    d = (np.arange(2 * half + 1) - half) * ds          # distance from apex, m

    sets = [("Simulation", "tab:red", v_sim)]
    if v_real is not None:
        sets.append(("Real", "tab:blue", np.maximum(v_real, 1.0)))

    data = []
    for name, color, vel in sets:
        a_lat, a_long = accelerations(smooth_circular(vel, 15) if name == "Real" else vel, curvature, ds)
        vs = vel[idx]
        dt = ds / ((vs + np.roll(vs, -1)) / 2.0)
        t = np.concatenate(([0.0], np.cumsum(dt[:-1])))
        data.append({"name": name, "color": color, "v": vs, "t": t, "T": float(t[-1]),
                     "lat": a_lat[idx], "long": a_long[idx]})

    t_end = max(r["T"] for r in data)
    frame_dt = CORNER_SLOWMO / ANIM_FPS
    t_frames = np.arange(int(t_end / frame_dt) + 1) * frame_dt

    # ---- figure
    fig = plt.figure(figsize=(14, 7.5))
    gs = GridSpec(2, 2, width_ratios=[1.05, 1.0], figure=fig)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_v = fig.add_subplot(gs[0, 1])
    ax_gg = fig.add_subplot(gs[1, 1])

    # map: whole track faint, zoom on the corner
    ax_map.plot(x, y, color="#dddddd", linewidth=8, solid_capstyle="round", zorder=1)
    seg_x, seg_y = x[idx], y[idx]
    ax_map.scatter(seg_x, seg_y, c=v_sim[idx] * 3.6, s=14, cmap="turbo", zorder=2)
    cx, cy = (seg_x.max() + seg_x.min()) / 2, (seg_y.max() + seg_y.min()) / 2
    half_size = 0.62 * max(np.ptp(seg_x), np.ptp(seg_y), 60.0)
    ax_map.set_xlim(cx - half_size, cx + half_size)
    ax_map.set_ylim(cy - half_size, cy + half_size)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.axis("off")
    ax_map.set_title(f"Corner {number}: apex at {c['s']:.0f} m, radius {c['radius']:.0f} m")
    ax_map.plot(x[c["i"]], y[c["i"]], "x", color="black", markersize=9, zorder=3)

    # speed trace
    for r in data:
        ax_v.plot(d, r["v"] * 3.6, color=r["color"], linewidth=1.2, label=r["name"])
    ax_v.axvline(0, color="gray", linestyle=":", linewidth=0.8)
    v_all = np.concatenate([r["v"] for r in data]) * 3.6
    ax_v.set_ylim(max(0.0, v_all.min() - 15), v_all.max() + 15)
    ax_v.set_xlabel("Distance from apex (m)")
    ax_v.set_ylabel("Speed (km/h)")
    ax_v.grid(True, alpha=0.4)
    ax_v.legend(loc="lower right")

    # GG diagram: classify telemetry into the driving phases shown in the reference.
    # Sign convention: lateral > 0 is left cornering; longitudinal > 0 is acceleration.
    LAT_DEADZONE = 0.25       # g: near-zero lateral acceleration
    LONG_DEADZONE = 0.20      # g: separate coasting/cornering from drive and braking
    gg_regions = [
        ("Combined acceleration\nout of a right turn", ("lat_neg", "long_pos"), "#d7191c"),
        ("Combined acceleration\nout of a left turn",  ("lat_pos", "long_pos"), "#1a9850"),
        ("Pure right cornering", ("lat_neg", "long_zero"), "#fdae61"),
        ("Pure left cornering",  ("lat_pos", "long_zero"), "#2c7fb8"),
        ("Trail braking\ninto a right corner", ("lat_neg", "long_neg"), "#2450b2"),
        ("Trail braking\ninto a left corner",  ("lat_pos", "long_neg"), "#f0c419"),
        ("Pure acceleration", ("lat_zero", "long_pos"), "#762a83"),
        ("Pure braking",      ("lat_zero", "long_neg"), "#8c510a"),
    ]

    all_lat = np.concatenate([r["lat"] for r in data])
    all_long = np.concatenate([r["long"] for r in data])
    lat_data = max(float(np.abs(all_lat).max()), 1.0)
    long_min = min(float(all_long.min()), -1.0)
    long_max = max(float(all_long.max()), 1.0)

    # Plot every telemetry set by phase. Simulation and real data remain distinguishable
    # by marker shape while the colour communicates the driving phase.
    for r_index, r in enumerate(data):
        lat = np.asarray(r["lat"])
        longitudinal = np.asarray(r["long"])
        lat_zero = np.abs(lat) < LAT_DEADZONE
        long_zero = np.abs(longitudinal) < LONG_DEADZONE
        masks = [
            (~lat_zero & (lat < 0) & (longitudinal >= LONG_DEADZONE)),
            (~lat_zero & (lat > 0) & (longitudinal >= LONG_DEADZONE)),
            ((lat < -LAT_DEADZONE) & long_zero),
            ((lat > LAT_DEADZONE) & long_zero),
            ((lat < -LAT_DEADZONE) & (longitudinal <= -LONG_DEADZONE)),
            ((lat > LAT_DEADZONE) & (longitudinal <= -LONG_DEADZONE)),
            (lat_zero & (longitudinal >= LONG_DEADZONE)),
            (lat_zero & (longitudinal <= -LONG_DEADZONE)),
        ]
        marker = "." if r_index == 0 else "x"
        for (_, _, color), mask in zip(gg_regions, masks):
            if np.any(mask):
                ax_gg.scatter(lat[mask], longitudinal[mask], s=8 if marker == "." else 12,
                              marker=marker, c=color, alpha=0.48 if marker == "." else 0.65,
                              linewidths=0.35, zorder=3)

    v_slow = float(data[0]["v"].min())
    ex, ey = gg_envelope(v_slow, car)
    ax_gg.plot(ex, ey, "--", color="#333333", linewidth=1.1,
               label="Grip limit at apex speed", zorder=2)
    env_line, = ax_gg.plot([], [], "-", color="black", linewidth=1.7,
                           label="Grip limit at current speed", zorder=4)
    ax_gg.axhline(0, color="#555555", linewidth=0.7)
    ax_gg.axvline(0, color="#555555", linewidth=0.7)
    lat_lim = max(lat_data * 1.18, 2.0)
    ax_gg.set_xlim(-lat_lim, lat_lim)
    ax_gg.set_ylim(min(long_min * 1.15, -1.5), max(long_max * 1.35, 1.2))
    ax_gg.set_aspect("auto")
    ax_gg.set_xlabel("Lateral acceleration (g)  |  right  ←     →  left")
    ax_gg.set_ylabel("Longitudinal acceleration (g)  |  braking − / acceleration +")
    ax_gg.set_title("GG diagram — driving phases", fontsize=10)
    ax_gg.grid(True, alpha=0.28)

    # Compact region labels, positioned in axes coordinates so they remain readable
    # regardless of the range of the selected corner's telemetry.
    region_labels = [
        ("Combined accel.\nout of right turn", 0.22, 0.91, "#d7191c"),
        ("Combined accel.\nout of left turn", 0.78, 0.91, "#1a9850"),
        ("Pure right\ncornering", 0.18, 0.57, "#d18a32"),
        ("Pure left\ncornering", 0.82, 0.57, "#2c7fb8"),
        ("Trail braking\ninto right", 0.20, 0.17, "#2450b2"),
        ("Trail braking\ninto left", 0.80, 0.17, "#b99a00"),
        ("Pure acceleration", 0.50, 0.96, "#762a83"),
        ("Pure braking", 0.50, 0.04, "#8c510a"),
    ]
    for label, x_pos, y_pos, color in region_labels:
        ax_gg.text(x_pos, y_pos, label, transform=ax_gg.transAxes,
                   ha="center", va="center", fontsize=6.5, color=color,
                   bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
                         "edgecolor": color, "alpha": 0.88}, zorder=6)

    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], marker=".", color="black", linestyle="None", label="Simulation"),
    ]
    if len(data) > 1:
        legend_items.append(Line2D([0], [0], marker="x", color="black", linestyle="None", label="Real telemetry"))
    legend_items.extend([
        Line2D([0], [0], color="#333333", linestyle="--", label="Grip limit at apex speed"),
        Line2D([0], [0], color="black", linestyle="-", label="Grip limit at current speed"),
    ])
    ax_gg.legend(handles=legend_items, loc="upper right", fontsize=6.5, framealpha=0.9)

    map_dots, cursors, gg_dots, trails = [], [], [], []
    for r in data:
        map_dots.append(ax_map.plot([], [], "o", color=r["color"], markersize=12,
                                    markeredgecolor="white", zorder=5)[0])
        cursors.append(ax_v.axvline(-half * ds, color=r["color"], linewidth=1.2))
        gg_dots.append(ax_gg.plot([], [], "o", color=r["color"], markersize=9,
                                  markeredgecolor="white", zorder=5)[0])
        trails.append(ax_gg.plot([], [], "-", color=r["color"], linewidth=1.5, alpha=0.7)[0])
    info = ax_map.text(0.02, 0.02, "", transform=ax_map.transAxes, family="monospace",
                       fontsize=9, va="bottom",
                       bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})

    def index_at(r, t):
        return int(np.clip(np.searchsorted(r["t"], min(t, r["T"]), side="right") - 1, 0, len(r["t"]) - 1))

    trail_len = int(0.6 / (ds / max(float(data[0]["v"].mean()), 1.0)))  # ~0.6 s of driving

    def update(frame):
        t = t_frames[frame]
        lines = [f"t = {t:5.2f} s"]
        positions = []
        for k, r in enumerate(data):
            i = index_at(r, t)
            positions.append(i)
            map_dots[k].set_data([seg_x[i]], [seg_y[i]])
            cursors[k].set_xdata([d[i], d[i]])
            gg_dots[k].set_data([r["lat"][i]], [r["long"][i]])
            lo = max(0, i - trail_len)
            trails[k].set_data(r["lat"][lo:i + 1], r["long"][lo:i + 1])
            use = grip_usage(r["lat"][i], r["long"][i], float(r["v"][i]), car)
            lines.append(f"{r['name']:<10}{r['v'][i] * 3.6:5.0f} km/h  "
                         f"lat {r['lat'][i]:+4.1f} g  long {r['long'][i]:+4.1f} g  grip {use:3.0f}%")
            if k == 0:
                ex, ey = gg_envelope(float(r["v"][i]), car)
                env_line.set_data(ex, ey)
        if len(data) > 1:
            gap = (positions[0] - positions[1]) * ds
            lines.append(f"Simulation is {abs(gap):.0f} m {'ahead of' if gap > 0 else 'behind'} the real lap")
        info.set_text("\n".join(lines))
        return map_dots + cursors + gg_dots + trails + [env_line, info]

    # static picture at the apex (for the README)
    apex_frame = int(np.searchsorted(t_frames, data[0]["t"][half]))
    update(min(apex_frame, len(t_frames) - 1))
    fig.tight_layout()
    png = SCRIPT_DIR / f"corner_{number}.png"
    fig.savefig(png, dpi=140)
    print(f"Corner picture saved to: {png}")

    anim = FuncAnimation(fig, update, frames=len(t_frames), interval=1000 / ANIM_FPS, blit=False)
    if show_gif:
        gif = SCRIPT_DIR / f"corner_{number}.gif"
        anim.save(gif, writer=PillowWriter(fps=ANIM_FPS), dpi=70)
        print(f"Corner animation saved to: {gif}")
    return anim


# ============================================================
# 9. MAIN
# ============================================================
def main():
    x, y, s, curvature, ds, total_length = load_track(CSV_PATH)
    car0 = Car()

    v0, v_limit0, iterations, converged = simulate(car0, curvature, ds)
    validate_profile(v0, curvature, ds, car0)
    lap0 = lap_time_from_speed(v0, ds)

    print(f"Track length: {total_length:.2f} m | samples: {len(s)} | step: {ds:.4f} m")
    print(f"Initial model lap time: {format_time(lap0)} "
          f"(max {v0.max() * 3.6:.1f} km/h, min {v0.min() * 3.6:.1f} km/h, "
          f"iterations {iterations}, converged {converged})")

    car, v, v_limit = car0, v0, v_limit0
    lines = [("Initial model", v0, {"color": "tab:orange", "linestyle": "-"})]
    v_real_cal = None
    title_extra = f" (sim {lap0:.2f} s)"

    if USE_TELEMETRY:
        try:
            source = make_source()
            drivers = source.ranked_drivers()
            cal_driver = CALIBRATION_DRIVER or drivers[0]
            hold_driver = HOLDOUT_DRIVER or next(d for d in drivers if d != cal_driver)

            real = source.lap_telemetry(cal_driver)
            grid = real_speed_on_grid(real, s, total_length)
            v_real_cal, flipped = align_real(v0, grid)
            m0 = metrics(v0, v_real_cal, ds)
            print(f"\nSource: {source.label}")
            print(f"Real lap: {cal_driver}, official {format_time(real['lap_time'])} "
                  f"(same-distance estimate {format_time(m0['t_real'])}), reversed: {flipped}")
            print(f"BEFORE calibration: dt {m0['dt']:+.3f} s, RMSE {m0['rmse_kmh']:.1f} km/h, "
                  f"bias {m0['bias_kmh']:+.1f} km/h")

            if CALIBRATE:
                for _ in range(2):  # 2nd round re-aligns the real lap with the better model
                    car = calibrate(car, curvature, ds, v_real_cal, m0["t_real"])
                    v, v_limit, _, _ = simulate(car, curvature, ds)
                    v_real_cal, _ = align_real(v, grid)
                    m0 = metrics(v0, v_real_cal, ds)
                validate_profile(v, curvature, ds, car)
                m1 = metrics(v, v_real_cal, ds)
                print(f"AFTER calibration:  dt {m1['dt']:+.3f} s, RMSE {m1['rmse_kmh']:.1f} km/h, "
                      f"bias {m1['bias_kmh']:+.1f} km/h")
                print_param_table(car0, car)

                # Holdout: a lap that was NOT used for fitting.
                real_h = source.lap_telemetry(hold_driver)
                v_h, _ = align_real(v, real_speed_on_grid(real_h, s, total_length))
                h0, h1 = metrics(v0, v_h, ds), metrics(v, v_h, ds)
                print(f"\nHOLDOUT lap ({hold_driver}, not used in fitting):")
                print(f"  initial model:    RMSE {h0['rmse_kmh']:.1f} km/h, dt {h0['dt']:+.3f} s")
                print(f"  calibrated model: RMSE {h1['rmse_kmh']:.1f} km/h, dt {h1['dt']:+.3f} s")
                lines.append(("Calibrated model", v, {"color": "tab:red"}))
                title_extra = f" (calibrated sim {lap_time_from_speed(v, ds):.2f} s)"

            lines.append((f"Real telemetry ({cal_driver})", v_real_cal,
                          {"color": "tab:blue", "linestyle": "-"}))
        except ImportError:
            print("\nSciPy not installed: run `pip install scipy`. "
                  "Continuing with the simulation only.")
        except Exception as exc:
            print(f"\nCould not use telemetry ({type(exc).__name__}: {exc}). "
                  "Continuing with the simulation only.")

    make_plots(s, x, y, v, v_limit, lines, title_extra)

    anim_corner = None
    if CORNER_ANALYSIS:
        corners = find_corners(curvature, v, ds)
        if corners:
            chosen = CORNER or (1 + int(np.argmin([c["v_min"] for c in corners])))
            print("\nDetected corners:")
            print(f"{'#':>3} {'distance, m':>12} {'radius, m':>10} {'min speed, km/h':>16}")
            for number, c in enumerate(corners, start=1):
                mark = "  <-- analysed" if number == chosen else ""
                print(f"{number:>3} {c['s']:>12.0f} {c['radius']:>10.0f} {c['v_min'] * 3.6:>16.0f}{mark}")
            plot_corner_overview(x, y, corners, chosen)
            anim_corner = corner_analysis(x, y, s, v, v_real_cal, curvature, ds, car,
                                          corners, chosen, show_gif=SAVE_GIF)
        else:
            print("\nNo corners detected: try a larger CORNER_MAX_RADIUS.")

    anim = None
    if ANIMATE:
        gif = SCRIPT_DIR / "lap_animation.gif" if SAVE_GIF else None
        anim = animate_lap(x, y, s, v, ds, v_real=v_real_cal, gif_path=gif)

    if SHOW_PLOTS:
        plt.show()
    return anim, anim_corner


if __name__ == "__main__":
    main()
