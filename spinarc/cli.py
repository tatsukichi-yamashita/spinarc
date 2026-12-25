"""Spinarc CLI entry point (`spinarc info` / `spinarc encode` / `spinarc route`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import Router, __version__, default_base_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spinarc", description="Spinarc microsecond CPU tool & intent router")
    ap.add_argument("--version", action="version", version=f"spinarc {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Inspect a .spnx base table (and optional .spnd tenant overlay)")
    p_info.add_argument("--base", default=None, help="Path to .spnx base table (default: bundled 8.28 MiB model)")
    p_info.add_argument("--delta", help="Optional .spnd tenant delta table")

    p_enc = sub.add_parser("encode", help="Encode a UTF-8 query into a causal-decay unit vector")
    p_enc.add_argument("--base", default=None, help="Path to .spnx base table (default: bundled 8.28 MiB model)")
    p_enc.add_argument("--delta", help="Optional .spnd tenant delta table")
    p_enc.add_argument("--query", required=True, help="UTF-8 query to encode")

    p_route = sub.add_parser("route", help="Quick ad-hoc route against a .spnx table and tool descriptions")
    p_route.add_argument("--base", default=None, help="Path to .spnx base table (default: bundled 8.28 MiB model)")
    p_route.add_argument("--delta", help="Optional .spnd tenant delta table")
    p_route.add_argument("--gate", default="bonferroni", choices=("energy", "prototype", "bonferroni"))
    p_route.add_argument("--tools", nargs="+", required=True, help="Tool descriptions to register")
    p_route.add_argument("--query", required=True, help="UTF-8 query to route")

    args = ap.parse_args(argv)
    try:
        base_p = default_base_path() if args.base is None else Path(args.base)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not base_p.is_file():
        print(f"error: base file not found: {base_p}", file=sys.stderr)
        return 1

    if args.cmd == "info":
        with Router(base_p, args.delta) as router:
            pol = router.policy
            payload = {
                "base": str(base_p),
                "base_mib": round(base_p.stat().st_size / (1024.0 * 1024.0), 3),
                "delta": str(args.delta) if args.delta else None,
                "dim": router.dim,
                "gate_name": pol.gate_name,
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "encode":
        with Router(base_p, args.delta) as router:
            enc = router.encode(args.query)
            print(json.dumps({
                "dim": len(enc.z),
                "hits": enc.hits,
                "radius": round(enc.radius, 6),
                "z_head8": [round(v, 6) for v in enc.z[:8]],
            }, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "route":
        with Router(base_p, args.delta, scope_gate=args.gate) as router:
            router.register_tools_batch(args.tools)
            router.calibrate()
            dec = router.route(args.query)
            print(json.dumps({
                "action": dec.action,
                "tools": [{"id": t, "prob": round(p, 4), "desc": args.tools[t]} for t, p in zip(dec.tools, dec.probs)],
                "energy": round(dec.energy, 4),
                "radius": round(dec.radius, 4),
                "flags": dec.flags,
            }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
