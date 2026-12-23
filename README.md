# Silverstone Telemetry Lap Simulator

A quasi-steady-state lap-time simulation of the Silverstone circuit. The car
is modelled as a point mass with a tyre friction ellipse. Its parameters are
calibrated against real Formula 1 telemetry from [OpenF1](https://openf1.org)
and then checked on a lap that was not used for fitting.

![Speed profile](lap_silverstone.png)

## Features

- **Track geometry** from a racing-line CSV: arc length and signed curvature.
- **Corner speed limits** from lateral grip and speed-dependent downforce.
- **Speed profile solver** with a forward/backward pass, which finds the
  latest braking point and the earliest acceleration point.
- **Friction ellipse**: braking and traction are reduced by cornering load.
- **OpenF1 integration**: downloads the fastest laps of a session, with
  on-disk caching, rate limiting and retries on HTTP 429.
- **Calibration** of six car parameters (lateral, traction and braking grip,
  downforce, power, drag) against a real lap.
- **Holdout check** on a second driver's lap that was not used for fitting.
- **Corner analysis**: zoomed map, speed trace and an animated **GG diagram**
  with the share of tyre grip used at each moment.

## How it works

```
Corner speed limit:    v^2 * k <= mu * (g + c_down * v^2)
Speed between points:  v_next^2 = v^2 + 2 * a * ds
Friction ellipse:      (a_lat / a_lat_max)^2 + (a_long / a_long_max)^2 <= 1
Lateral acceleration:  a_lat  = v^2 * k           (k = curvature, 1/m)
Longitudinal accel.:   a_long = v * dv/ds
Lap time:              T = sum(ds / v_average)
```

1. Load the track and resample it to a uniform step along its length.
2. Compute curvature and the maximum speed allowed in every corner.
3. Propagate speed forward (acceleration limit) and backward (braking limit)
   until the profile is consistent around the whole lap.
4. Compare with OpenF1 telemetry, fit the car parameters, and report the
   lap-time error and speed RMSE before and after calibration.

## Quick start

```bash
git clone https://github.com/polina-sorokoumova/silverstone-telemetry-lap-sim.git
cd silverstone-telemetry-lap-sim
pip install -r requirements.txt

# track data (not included in this repository)
git clone https://github.com/TUMFTM/racetrack-database.git

python main_silverstone_openf1.py
```

Settings (season, session, driver, corner number, calibration on/off) are at
the top of the script. By default it uses the 2024 British Grand Prix
qualifying session. The first run downloads data and stores it in `f1_cache/`;
later runs are much faster. Calibration can take several minutes.

## Output

| File | Content |
|---|---|
| `lap_silverstone.png` | Simulated vs real speed profile and the track coloured by speed |
| `corners_overview.png` | Numbered corners detected from curvature peaks |
| `corner_N.png` / `corner_N.gif` | Corner zoom with speed trace and GG diagram |

## Results

> Fill in after your own run:
> - Simulated lap time: `__` s, real lap time: `__` s
> - Speed RMSE before / after calibration: `__` / `__` km/h
> - Holdout lap RMSE: `__` km/h

## Limitations

- OpenF1 car data is sampled at only about 3.7 Hz (roughly 20 m between
  samples at 300 km/h), so sharp speed minima are smoothed out.
- Distance along the track is integrated from speed and rescaled to the CSV
  length, and the lap start is found by correlation. Treat the speed RMSE as
  indicative, not exact.
- Lateral acceleration of the real lap is an **estimate from track geometry**
  (`v^2 * k`), not a measurement. The CSV is an optimised racing line, not the
  driver's actual path.
- Calibrated parameters are fitted values of a simplified model, not real car
  specifications. Some of them can trade off against each other.
- The outer edge of the GG cloud shows what the model or the session reached,
  not the absolute grip limit of the tyres.

## Data and credits

- Telemetry: [OpenF1](https://openf1.org). This project is unofficial and not
  affiliated with Formula 1.
- Track: [TUMFTM/racetrack-database](https://github.com/TUMFTM/racetrack-database)
  (LGPL-3.0), derived from OpenStreetMap data. Not included in this repository.

## Tech stack

Python, NumPy, SciPy, Matplotlib, pandas.
