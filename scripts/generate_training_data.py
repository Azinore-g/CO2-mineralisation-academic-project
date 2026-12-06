"""Pipeline 1: Generate training data by running GEM with varied actions.

Workflow:
1. Latin hypercube sample actions (STG, BHP, shutin_year)
2. For each action: build deck → run GEM → parse .sr3 → save .npz
3. Write manifest.json recording all runs and outcomes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure project root is on path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import ensure_dirs_exist
from deck.builder import make_deck
from results.parser import GEOCHEM_FIELDS
from simulator.runner import run_gem
from results.parser import parse_run_directory


# ──────────────────────────────────────────────────────────────────────────────
# Action Space Definition
# ──────────────────────────────────────────────────────────────────────────────

STG_RANGE = (2.0e5, 1.5e6)      # m³/day (SI units for gmghg006)
BHP_RANGE = (15000.0, 60000.0)  # kPa
SHUTIN_RANGE = (2010, 2025)     # year

DEFAULT_SCHEDULE = (
    [2001, 2002, 2003, 2004, 2005, 2010, 2015, 2020, 2025]
    + [2030, 2040, 2050, 2075, 2100, 2150, 2200, 2250, 2300, 2400, 2500]
    + [2750, 3000, 3250, 3500, 4000, 4500, 5000]
)


def latin_hypercube(n: int, dims: int, rng: np.random.Generator) -> np.ndarray:
    """Generate Latin hypercube samples in [0, 1]^dims."""
    cut = (np.arange(n)[:, None] + rng.random((n, dims))) / n
    return np.stack([rng.permutation(cut[:, d]) for d in range(dims)], axis=1)


def sample_actions(n: int, seed: int = 0) -> np.ndarray:
    """Sample n action vectors using Latin hypercube.

    Returns
    -------
    Array of shape (n, 3) with columns: [stg_rate, bhp, shutin_year]
    """
    rng = np.random.default_rng(seed)
    u = latin_hypercube(n, 3, rng)
    stg = STG_RANGE[0] + u[:, 0] * (STG_RANGE[1] - STG_RANGE[0])
    bhp = BHP_RANGE[0] + u[:, 1] * (BHP_RANGE[1] - BHP_RANGE[0])
    shutin = np.round(SHUTIN_RANGE[0] + u[:, 2] * (SHUTIN_RANGE[1] - SHUTIN_RANGE[0])).astype(int)
    return np.column_stack([stg, bhp, shutin])


# ──────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="Generate training data via GEM batch runs")
    ap.add_argument("--n", type=int, default=8, help="Number of runs to generate")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for sampling")
    ap.add_argument("--horizon", type=int, default=5000, help="Simulation horizon (years)")
    ap.add_argument("--template", default=None, help="Path to template .dat (default: CMG gmghg006)")
    ap.add_argument("--deck-dir", default=None, help="Output directory for generated decks")
    ap.add_argument("--run-dir", default=None, help="Output directory for GEM runs")
    ap.add_argument("--timeout", type=float, default=1800.0, help="Timeout per run (seconds)")
    ap.add_argument("--limit", type=int, default=0, help="Max new runs this call (0 = all)")
    args = ap.parse_args()

    ensure_dirs_exist()

    # Resolve template path
    if args.template is None:
        # Try to use CMG's gmghg006 from config
        from config.paths import GHG_TPL
        template_path = GHG_TPL / "gmghg006.dat"
    else:
        template_path = Path(args.template)

    if not template_path.exists():
        print(f"Template not found: {template_path}", file=sys.stderr)
        return 1

    # Output directories
    if args.deck_dir is None:
        args.deck_dir = f"models/geo_{args.horizon}"
    if args.run_dir is None:
        args.run_dir = f"runs/geo_{args.horizon}"

    deck_dir = Path(args.deck_dir)
    run_dir = Path(args.run_dir)
    deck_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Schedule: filter to horizon
    schedule = [y for y in DEFAULT_SCHEDULE if y <= args.horizon]
    if args.horizon not in schedule:
        schedule.append(args.horizon)

    # Manifest for tracking
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    done = {m["name"] for m in manifest if m.get("ok")}

    # Sample actions
    actions = sample_actions(args.n, seed=args.seed)
    started = 0

    for i, (stg, bhp, shutin) in enumerate(actions):
        name = f"g{i:03d}"
        if name in done:
            print(f"[skip] {name} already done")
            continue
        if args.limit and started >= args.limit:
            print(f"[stop] reached --limit {args.limit}")
            break
        started += 1

        # Build deck
        deck_path = deck_dir / f"{name}.dat"
        make_deck(
            template=template_path,
            out_path=deck_path,
            params={"stg_rate": float(stg), "bhp": float(bhp)},
            shutin_year=int(shutin),
            frequent_sr3=True,
            schedule_years=schedule,
            project_root=PROJECT_ROOT,
        )

        print(f"[run ] {name} stg={stg:.3g} bhp={bhp:.0f} shutin={shutin}")

        # Run GEM
        result = run_gem(deck_path, workdir=run_dir / name, timeout=args.timeout)

        entry = {
            "name": name,
            "ok": False,
            "stg": float(stg),
            "bhp": float(bhp),
            "shutin_year": int(shutin),
            "wall_seconds": result.wall_seconds,
            "errors": result.errors,
            "template": str(template_path),
            "seed": args.seed,
            "horizon": args.horizon,
            "schedule_years": schedule,
        }

        # Parse results if successful
        if result.ok and result.sr3_file:
            try:
                states, times = parse_run_directory(
                    run_dir / name,
                    fields=GEOCHEM_FIELDS,
                    grid_shape=(4, 9, 9),  # gmghg006 grid: 4 layers, 9x9
                )
                states = np.asarray(states, dtype=np.float32)
                times = np.asarray(times, dtype=np.float64)
                if states.ndim != 5 or states.shape[1:] != (5, 4, 9, 9):
                    raise ValueError(
                        f"Unexpected parsed state shape {states.shape}; "
                        "expected (T, 5, 4, 9, 9)"
                    )
                if not np.isfinite(states).all():
                    raise ValueError("Parsed states contain NaN or infinite values")
                if times.shape != (states.shape[0],):
                    raise ValueError(
                        f"Unexpected time shape {times.shape}; expected ({states.shape[0]},)"
                    )
                if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                    raise ValueError("Parsed times must be finite and strictly increasing")
                # Save compressed trajectory
                np.savez_compressed(
                    run_dir / f"{name}.npz",
                    states=states,
                    times=times,
                    action=np.array([stg, bhp, shutin], dtype=np.float64),
                )
                entry.update(
                    ok=True,
                    steps=int(len(times)),
                    calcite_final=float(states[-1, 2].sum()),
                    kaolinite_final=float(states[-1, 3].sum()),
                    anorthite_final=float(states[-1, 4].sum()),
                )
            except Exception as e:
                entry["errors"].append(f"parse failed: {e}")

        # Update manifest
        manifest = [m for m in manifest if m["name"] != name] + [entry]
        manifest.sort(key=lambda m: m["name"])
        manifest_path.write_text(json.dumps(manifest, indent=2))

        print(f"       -> ok={entry['ok']} steps={entry.get('steps')} wall={result.wall_seconds:.1f}s")

    good = sum(1 for m in manifest if m.get("ok"))
    print(f"done: {good}/{len(manifest)} runs good")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
