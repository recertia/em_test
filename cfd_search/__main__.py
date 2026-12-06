"""M2 command line: run/restart with outputs (export-stl with STL work)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cfd_search.serialize.config import load_config_file
from cfd_search.serialize.driver import restart_with_checkpoint, run_with_outputs
from cfd_search.solver.exceptions import ConfigurationError

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_USAGE = 2


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns 0/1/2 (completed/failed/usage)."""
    parser = argparse.ArgumentParser(
        prog="cfd-search", description="Run a CFD design-search config (M2: run/restart)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    parser_run = sub.add_parser("run", help="Validate a config file and run it.")
    parser_run.add_argument("config", help="Path to a JSON run configuration.")
    parser_run.add_argument(
        "--restart",
        default=None,
        help="Restart from a checkpoint directory (S7.5 precedence).",
    )
    parser_stl = sub.add_parser("export-stl", help="Export a surface STL from fields.")
    parser_stl.add_argument("input", help="Snapshot fields.h5 or checkpoint directory.")
    parser_stl.add_argument("output", help="Output .stl path.")
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args.config, args.restart)
    if args.command == "export-stl":
        return _export_stl(args.input, args.output)
    return EXIT_USAGE


def _run(path: str, restart: str | None) -> int:
    try:
        validated = load_config_file(path)
    except ConfigurationError as exc:
        print(f"rejected_configuration: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except OSError as exc:
        print(f"cannot read config: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        if restart is None:
            result = run_with_outputs(validated)
        else:
            result = restart_with_checkpoint(validated, restart)
    except ConfigurationError as exc:
        print(f"rejected_configuration: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(
        f"{result.run_id} {result.outcome} steps={result.steps_taken} "
        f"t={result.state.t} steady={result.steady_reached} "
        f"events={len(result.events)}"
    )
    if result.outcome != "completed":
        print(f"failure_detail={result.failure_detail}")
        if result.traceback_str:
            print(result.traceback_str, file=sys.stderr)
    return EXIT_OK if result.outcome == "completed" else EXIT_RUN_FAILED


def _export_stl(source: str, output: str) -> int:
    import numpy as np

    from cfd_search.serialize import checkpoint, hdf5, stl

    fields = Path(source) / "fields.h5" if Path(source).is_dir() else Path(source)
    try:
        state, meta = hdf5.read_snapshot(fields)
    except (OSError, KeyError, ValueError) as exc:
        print(f"cannot read fields: {exc}", file=sys.stderr)
        return EXIT_USAGE
    import h5py  # type: ignore[import-untyped]

    try:
        with h5py.File(fields, "r") as handle:
            grid_group = handle["grid"]
            xf = np.array(grid_group["x_faces"], dtype=np.float64)
            yf = np.array(grid_group["y_faces"], dtype=np.float64)
            zf = np.array(grid_group["z_faces"], dtype=np.float64)
    except (OSError, KeyError, ValueError) as exc:
        print(f"cannot read grid: {exc}", file=sys.stderr)
        return EXIT_USAGE
    shape = state.phi.shape if state.phi is not None else state.u.shape
    mask = checkpoint.read_solid_mask(fields)
    if mask is None:
        mask = np.zeros(shape, dtype=bool)
    origin = (float(xf[0]), float(yf[0]), float(zf[0]))
    spacing = (float(xf[1] - xf[0]), float(yf[1] - yf[0]), float(zf[1] - zf[0]))
    tris, _, _ = stl.extract_surface(mask, origin=origin, spacing=spacing)
    try:
        stl.write_stl(output, tris, source=str(source), geometry_tier=str(meta["geometry_tier"]))
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    print(f"wrote {output}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
