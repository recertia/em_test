"""HDF5 snapshots (SPEC S7.3): atomic gzip-4 float64 fields + grid."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np

from cfd_search.solver.grid import Grid
from cfd_search.solver.state import SimState

SCHEMA_VERSION = "1.1.0"


def fsync_file(path: Path) -> None:
    """Best-effort file fsync (no-op where unsupported)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def fsync_dir(path: Path) -> None:
    """Best-effort directory fsync (POSIX only)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_snapshot(
    path: str | Path,
    state: SimState,
    grid: Grid,
    *,
    run_id: str,
    geometry_tier: str,
    pressure_kind: str,
    units: str = "m^2/s^2",
) -> None:
    """Write ``/fields/{u,v,w,p}`` + ``/grid`` atomically (tmp + rename).

    Pressure ``p`` is the kinematic potential (``phi``); a missing phi
    fails closed. Any write failure removes the temp file and propagates,
    leaving any prior snapshot intact.
    """
    if state.phi is None:
        raise ValueError("cannot snapshot a state without phi")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / (target.name + ".tmp")
    try:
        with h5py.File(tmp, "w") as handle:
            handle.attrs["schema_version"] = SCHEMA_VERSION
            handle.attrs["geometry_tier"] = geometry_tier
            handle.attrs["run_id"] = run_id
            fields = handle.create_group("fields")
            fields.attrs["step"] = state.step
            fields.attrs["sim_time"] = state.t
            opts: dict[str, Any] = {"compression": "gzip", "compression_opts": 4}
            fields.create_dataset("u", data=np.ascontiguousarray(state.u), **opts)
            fields.create_dataset("v", data=np.ascontiguousarray(state.v), **opts)
            fields.create_dataset("w", data=np.ascontiguousarray(state.w), **opts)
            press = fields.create_dataset("p", data=np.ascontiguousarray(state.phi), **opts)
            press.attrs["pressure_kind"] = pressure_kind
            press.attrs["units"] = units
            layout = handle.create_group("grid")
            layout.create_dataset("x_centres", data=grid.x_centres, **opts)
            layout.create_dataset("y_centres", data=grid.y_centres, **opts)
            layout.create_dataset("z_centres", data=grid.z_centres, **opts)
            layout.create_dataset("x_faces", data=grid.x_faces, **opts)
            layout.create_dataset("y_faces", data=grid.y_faces, **opts)
            layout.create_dataset("z_faces", data=grid.z_faces, **opts)
            handle.flush()
        fsync_file(tmp)
        os.replace(tmp, target)
        fsync_dir(target.parent)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_snapshot(path: str | Path) -> tuple[SimState, dict[str, Any]]:
    """Read a snapshot back into a fresh state plus its file metadata."""
    target = Path(path)
    with h5py.File(target, "r") as handle:
        fields = handle["fields"]
        state = SimState(
            u=np.array(fields["u"], dtype=np.float64),
            v=np.array(fields["v"], dtype=np.float64),
            w=np.array(fields["w"], dtype=np.float64),
            phi=np.array(fields["p"], dtype=np.float64),
            t=float(fields.attrs["sim_time"]),
            step=int(fields.attrs["step"]),
        )
        meta = {
            "schema_version": str(handle.attrs["schema_version"]),
            "geometry_tier": str(handle.attrs["geometry_tier"]),
            "run_id": str(handle.attrs["run_id"]),
            "step": int(fields.attrs["step"]),
            "sim_time": float(fields.attrs["sim_time"]),
            "pressure_kind": str(fields["p"].attrs["pressure_kind"]),
            "units": str(fields["p"].attrs["units"]),
        }
    return state, meta
