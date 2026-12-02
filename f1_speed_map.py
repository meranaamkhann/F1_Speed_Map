"""
F1 Circuit Mapping and Speed Visualisation
------------------------------------------
Maps a qualifying lap using FastF1 telemetry:
  * track coloured by speed
  * braking zones and top-speed point marked
  * speed-vs-distance trace
  * summary stats printed to the terminal

Usage:
    python f1_speed_map.py                          # Monza 2024, fastest Q lap
    python f1_speed_map.py --year 2023 --gp Silverstone --driver VER
"""
import argparse
from pathlib import Path

import fastf1
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


def fmt_laptime(td):
    total = td.total_seconds()
    return f"{int(total // 60)}:{total % 60:06.3f}"


def contiguous_runs(mask):
    """Return (start, end) index pairs for each run of True in a boolean array."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    return list(zip(starts, ends))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--gp", default="Monza")
    parser.add_argument("--session", default="Q")
    parser.add_argument("--driver", default=None, help="3-letter code, e.g. VER")
    parser.add_argument("--out", default="output")
    args = parser.parse_args()

    Path("cache").mkdir(exist_ok=True)
    Path(args.out).mkdir(exist_ok=True)
    fastf1.Cache.enable_cache("cache")

    session = fastf1.get_session(args.year, args.gp, args.session)
    session.load(telemetry=True, weather=False, messages=False)

    laps = session.laps
    if args.driver:
        laps = laps.pick_drivers(args.driver)
    lap = laps.pick_fastest()
    tel = lap.get_telemetry()

    x = tel["X"].to_numpy()
    y = tel["Y"].to_numpy()
    speed = tel["Speed"].to_numpy()
    dist = tel["Distance"].to_numpy()
    brake = tel["Brake"].to_numpy().astype(bool)

    driver = lap["Driver"]
    title = f"{driver} fastest lap | {session.event['EventName']} {args.year} ({args.session})"

    # ---------- Figure 1: speed-coloured track map ----------
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    fig, ax = plt.subplots(figsize=(10, 8))
    lc = LineCollection(segments, cmap="plasma", linewidth=5)
    lc.set_array(speed[:-1])
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    cbar = fig.colorbar(lc, ax=ax, shrink=0.8)
    cbar.set_label("Speed (km/h)")

    # braking zones: mark where each one begins, ignore tiny blips
    zones = [(s, e) for s, e in contiguous_runs(brake) if e - s >= 3]
    for s, _ in zones:
        ax.scatter(x[s], y[s], c="red", s=60, zorder=5, edgecolors="white")

    # top speed
    top = speed.argmax()
    ax.scatter(x[top], y[top], marker="*", c="gold", s=300, zorder=6, edgecolors="black")
    ax.annotate(
        f"Top speed {speed[top]:.0f} km/h",
        (x[top], y[top]),
        textcoords="offset points",
        xytext=(12, 12),
        fontsize=10,
        fontweight="bold",
    )

    # start/finish
    ax.scatter(x[0], y[0], marker="s", c="white", s=80, zorder=6, edgecolors="black")

    ax.scatter([], [], c="red", s=60, edgecolors="white", label="Braking zone start")
    ax.scatter([], [], marker="*", c="gold", s=150, edgecolors="black", label="Top speed")
    ax.scatter([], [], marker="s", c="white", s=60, edgecolors="black", label="Start/finish")
    ax.legend(loc="lower right")
    ax.set_title(title, fontsize=13)

    map_path = Path(args.out) / f"{args.gp}_{args.year}_{driver}_speed_map.png"
    fig.savefig(map_path, dpi=200, bbox_inches="tight")

    # ---------- Figure 2: speed vs distance ----------
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(dist, speed, color="tab:blue", linewidth=1.5)
    for s, e in zones:
        ax2.axvspan(dist[s], dist[e], color="red", alpha=0.25)
    ax2.set_xlabel("Distance (m)")
    ax2.set_ylabel("Speed (km/h)")
    ax2.set_title(f"Speed trace, shaded = braking | {title}")
    ax2.grid(alpha=0.3)
    trace_path = Path(args.out) / f"{args.gp}_{args.year}_{driver}_speed_trace.png"
    fig2.savefig(trace_path, dpi=200, bbox_inches="tight")

    # ---------- Summary ----------
    full_throttle = (tel["Throttle"] >= 99).mean() * 100
    print(f"\n{title}")
    print(f"Lap time:            {fmt_laptime(lap['LapTime'])}")
    print(f"Top speed:           {speed.max():.0f} km/h")
    print(f"Average speed:       {speed.mean():.0f} km/h")
    print(f"Minimum speed:       {speed.min():.0f} km/h")
    print(f"Full-throttle time:  {full_throttle:.0f}% of the lap")
    print(f"Braking zones:       {len(zones)}")
    print(f"\nSaved: {map_path}\n       {trace_path}")

    plt.show()


if __name__ == "__main__":
    main()
