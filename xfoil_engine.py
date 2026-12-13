"""Small, isolated XFOIL command-line interface for viscous single-point runs."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from aerofoil import AirfoilDesign, coordinates_as_text, naca4_coordinates


class XFoilError(RuntimeError):
    """Raised when XFOIL is unavailable or fails to return a valid polar point."""


@dataclass(frozen=True)
class AeroResult:
    cl: float
    cd: float
    ld: float
    alpha_deg: float
    raw_output: str = ""


def find_xfoil_executable() -> str | None:
    """Find XFOIL using XFOIL_PATH first, then the system PATH."""
    configured = os.environ.get("XFOIL_PATH", "").strip().strip('"')
    candidates: list[str] = []
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.is_dir():
            candidates.extend(
                str(configured_path / name)
                for name in ("xfoil.exe", "xfoil", "XFOIL.exe")
            )
        else:
            candidates.append(str(configured_path))

    for name in ("xfoil", "xfoil.exe", "XFOIL.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_file():
            return str(path.resolve())
    return None


def _parse_polar_file(text: str) -> tuple[float, float, float] | None:
    """Return alpha, CL and CD from the last numeric row in a polar file."""
    numeric_rows: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        fields = line.replace("D", "E").replace("d", "e").split()
        if len(fields) < 3:
            continue
        try:
            values = [float(value) for value in fields[:7]]
        except ValueError:
            continue
        if len(values) >= 3 and all(math.isfinite(value) for value in values[:3]):
            alpha, cl, cd = values[:3]
            if cd > 0.0:
                numeric_rows.append((alpha, cl, cd))
    return numeric_rows[-1] if numeric_rows else None


def evaluate_airfoil(
    design: AirfoilDesign,
    reynolds: float,
    mach: float,
    executable: str | None = None,
    iteration_limit: int = 250,
    timeout_seconds: float = 20.0,
) -> AeroResult:
    """Run a viscous XFOIL analysis for one design point.

    A fresh temporary working directory is used for every evaluation, avoiding
    stale polar files and filename-overwrite prompts between optimiser steps.
    """
    xfoil = executable or find_xfoil_executable()
    if not xfoil:
        raise XFoilError(
            "XFOIL was not found. Install XFOIL, then set XFOIL_PATH or choose "
            "the executable in the app sidebar."
        )
    executable_path = Path(xfoil).expanduser()
    if executable_path.is_file():
        xfoil = str(executable_path.resolve())
    else:
        located = shutil.which(xfoil)
        if located:
            xfoil = str(Path(located).resolve())
        else:
            raise XFoilError(f"The configured XFOIL executable does not exist: {xfoil}")
    if reynolds <= 0:
        raise ValueError("Reynolds number must be greater than zero.")
    if not (0.0 <= mach < 0.8):
        raise ValueError("This XFOIL setup is intended for subsonic Mach numbers below 0.8.")

    with tempfile.TemporaryDirectory(prefix="camber_") as temp_name:
        workdir = Path(temp_name)
        coordinate_path = workdir / "airfoil.dat"
        polar_path = workdir / "polar.txt"
        coordinate_path.write_text(
            coordinates_as_text(naca4_coordinates(design)), encoding="ascii"
        )

        # Disable plotting for reliable unattended/batch execution. PACC writes
        # the converged operating point to polar.txt; non-converged points are
        # omitted by XFOIL and are treated as failed evaluations here.
        commands = [
            "PLOP",
            "G",
            "",
            "LOAD airfoil.dat",
            "",
            "PANE",
            "OPER",
            f"VISC {reynolds:.8g}",
            f"MACH {mach:.6f}",
            f"ITER {int(iteration_limit)}",
            "PACC",
            "polar.txt",
            "",
            f"ALFA {design.alpha_deg:.5f}",
            "PACC",
            "QUIT",
            "",
        ]
        command_text = "\n".join(commands)

        try:
            completed = subprocess.run(
                [xfoil],
                input=command_text,
                cwd=workdir,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired as exc:
            raise XFoilError(
                f"XFOIL timed out after {timeout_seconds:g} seconds at "
                f"alpha={design.alpha_deg:.2f} degrees."
            ) from exc
        except OSError as exc:
            raise XFoilError(f"Could not launch XFOIL: {exc}") from exc

        output = completed.stdout or ""
        if not polar_path.exists():
            detail = output[-900:].strip() or "No diagnostic output was returned."
            raise XFoilError(f"XFOIL did not create a polar file. Output:\n{detail}")

        row = _parse_polar_file(polar_path.read_text(encoding="utf-8", errors="replace"))
        if row is None:
            detail = output[-900:].strip() or "The polar file contained no converged data row."
            raise XFoilError(f"XFOIL did not converge at this operating point.\n{detail}")

        alpha, cl, cd = row
        if cd <= 0.0 or cl <= 0.0:
            raise XFoilError(
                "The solver returned non-positive lift or drag. The search objective "
                "uses positive-lift L/D, so this point is excluded."
            )
        ld = cl / cd
        if not math.isfinite(ld):
            raise XFoilError("XFOIL returned a non-finite lift-to-drag ratio.")

        return AeroResult(
            cl=float(cl),
            cd=float(cd),
            ld=float(ld),
            alpha_deg=float(alpha),
            raw_output=output[-1200:],
        )
