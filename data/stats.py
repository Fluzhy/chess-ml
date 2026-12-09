"""Print statistics for a processed dataset.

    python -m data.stats [data/processed]
"""
from __future__ import annotations

import json
import os
import sys


def _pct(part, whole):
    return f"{100 * part / whole:5.1f}%" if whole else "  -  "


def print_stats(s: dict):
    print("\n=== Dataset statistics ===")
    print(f"source:            {s['source']}  ({s['seconds']:.0f}s to process)")
    print(f"games scanned:     {s['games_scanned']:,}")
    print(f"games kept:        {s['games_kept']:,}  ({_pct(s['games_kept'], s['games_scanned']).strip()} of scanned)")
    print(f"  train / val:     {s['games_by_split'].get('train', 0):,} / {s['games_by_split'].get('val', 0):,}")
    print(f"positions:         {s['positions_total']:,}")
    print(f"  train / val:     {s['positions_by_split'].get('train', 0):,} / {s['positions_by_split'].get('val', 0):,}")
    g = s["result_games"]
    tot = sum(g.values())
    print("game results:      " + "   ".join(f"{k} {v:,} ({_pct(v, tot).strip()})"
                                         for k, v in (("1-0", g.get("1-0", 0)), ("1/2-1/2", g.get("1/2-1/2", 0)), ("0-1", g.get("0-1", 0)))))
    p = s["result_positions_side_to_move"]
    tot = sum(p.values())
    print("position labels:   " + "   ".join(f"{k} {p.get(k, 0):,} ({_pct(p.get(k, 0), tot).strip()})" for k in ("win", "draw", "loss"))
          + "   (side to move)")
    if s.get("plies"):
        print(f"game length:       mean {s['plies']['mean']:.1f} plies, median {s['plies']['median']:.0f}, max {s['plies']['max']}")
    if s.get("avg_elo"):
        print(f"average rating:    mean {s['avg_elo']['mean']:.0f}, median {s['avg_elo']['median']:.0f}")
    print("speed:             " + ", ".join(f"{k} {v:,}" for k, v in s["speed"].items()))
    print("termination:       " + ", ".join(f"{k} {v:,}" for k, v in s["termination"].items()))
    print("rejected games:")
    for k, v in s["rejected"].items():
        print(f"  {k:<30} {v:>10,}  ({_pct(v, s['games_scanned']).strip()})")


def main(argv=None):
    d = (argv or sys.argv[1:] or [os.path.join(os.path.dirname(__file__), "processed")])[0]
    with open(os.path.join(d, "stats.json")) as f:
        print_stats(json.load(f))


if __name__ == "__main__":
    main()
