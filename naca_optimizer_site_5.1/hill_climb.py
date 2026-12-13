"""Random-restart steepest-ascent optimiser for geometry over an AoA envelope."""
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Callable
from aerofoil import AirfoilDesign

PARAMETERS = ("camber_pct", "camber_position_pct", "thickness_pct")

@dataclass
class SearchConfig:
    bounds: dict[str, tuple[float, float]]
    initial_steps: dict[str, float]
    minimum_steps: dict[str, float]
    random_restarts: int = 3
    max_iterations: int = 30
    max_evaluations: int = 300
    step_reduction: float = 0.5
    improvement_tolerance: float = 1e-4
    random_seed: int = 42
    reference_alpha: float = 0.0
    angle_weights: list[float] | None = None
    variability_penalty: float = 0.0

@dataclass
class SearchResult:
    best_design: AirfoilDesign | None
    best_metrics: dict[str, float] | None
    evaluations: list[dict]
    path: list[dict]
    evaluation_count: int
    completed_restarts: int
    message: str

def _make_design(values: dict[str, float], reference_alpha: float) -> AirfoilDesign:
    return AirfoilDesign(round(values["camber_pct"], 4), round(values["camber_position_pct"], 4),
                         round(values["thickness_pct"], 4), round(reference_alpha, 4))

def _clamp(value: float, limits: tuple[float, float]) -> float:
    return min(max(value, limits[0]), limits[1])

def optimise(evaluator: Callable[[AirfoilDesign], object], config: SearchConfig,
             progress_callback: Callable[[int, int, str], None] | None = None) -> SearchResult:
    """Maximise the evaluator's aggregate objective for each candidate geometry."""
    rng = random.Random(config.random_seed)
    cache: dict[tuple[float, ...], dict] = {}
    evaluations: list[dict] = []
    path: list[dict] = []
    completed_restarts = 0
    budget = max(1, int(config.max_evaluations))

    def report(message: str) -> None:
        if progress_callback:
            progress_callback(len(evaluations), budget, message)

    def evaluate(design: AirfoilDesign, restart: int, iteration: int) -> dict | None:
        key = design.key()
        if key in cache:
            return cache[key]
        if len(evaluations) >= budget:
            return None
        row = {"evaluation": len(evaluations) + 1, "restart": restart + 1, "iteration": iteration,
               "Camber (% chord)": design.camber_pct,
               "Camber position (% chord)": design.camber_position_pct,
               "Thickness (% chord)": design.thickness_pct,
               "Reference AoA (deg)": design.alpha_deg,
               "mean_CL": None, "mean_CD": None, "mean_L/D": None,
               "weighted_mean_L/D": None, "weighted_std_L/D": None, "objective": None,
               "worst_L/D": None, "AoA points converged": 0, "status": "failed", "note": ""}
        try:
            result = evaluator(design)
            row.update({"mean_CL": float(result.cl), "mean_CD": float(result.cd),
                        "mean_L/D": float(result.ld),
                        "weighted_mean_L/D": float(getattr(result, "weighted_ld", result.ld)),
                        "weighted_std_L/D": float(getattr(result, "weighted_std", 0.0)),
                        "objective": float(getattr(result, "objective", result.ld)),
                        "worst_L/D": float(getattr(result, "worst_ld", result.ld)),
                        "AoA points converged": int(getattr(result, "points", 1)), "status": "converged"})
            if not (row["mean_L/D"] > 0 and row["mean_CD"] > 0):
                raise ValueError("Aggregate result was not positive.")
        except Exception as exc:
            row["note"] = str(exc).splitlines()[0][:300]
        evaluations.append(row)
        cache[key] = row
        report(f"Start {restart + 1}: geometry evaluation {len(evaluations)} / {budget}")
        return row

    global_best = None
    for restart in range(max(1, int(config.random_restarts))):
        if len(evaluations) >= budget:
            break
        values = {name: rng.uniform(*config.bounds[name]) for name in PARAMETERS}
        current_design = _make_design(values, config.reference_alpha)
        current = evaluate(current_design, restart, 0)
        retry = 0
        while (current is None or current["status"] != "converged") and retry < 3 and len(evaluations) < budget:
            values = {name: rng.uniform(*config.bounds[name]) for name in PARAMETERS}
            current_design = _make_design(values, config.reference_alpha)
            current = evaluate(current_design, restart, 0)
            retry += 1
        if current is None or current["status"] != "converged":
            continue
        completed_restarts += 1
        local_best = current
        path.append({**current, "path_event": "random start"})
        steps = {name: float(config.initial_steps[name]) for name in PARAMETERS}
        for iteration in range(1, int(config.max_iterations) + 1):
            if len(evaluations) >= budget:
                break
            candidates = []
            seen = set()
            for name in PARAMETERS:
                for direction in (-1.0, 1.0):
                    moved = {k: getattr(current_design, k) for k in PARAMETERS}
                    moved[name] = _clamp(moved[name] + direction * steps[name], config.bounds[name])
                    neighbour = _make_design(moved, config.reference_alpha)
                    if neighbour.key() == current_design.key() or neighbour.key() in seen:
                        continue
                    seen.add(neighbour.key())
                    row = evaluate(neighbour, restart, iteration)
                    if row is not None and row["status"] == "converged":
                        candidates.append(row)
                    if len(evaluations) >= budget:
                        break
                if len(evaluations) >= budget:
                    break
            if candidates:
                strongest = max(candidates, key=lambda r: float(r["objective"]))
                if float(strongest["objective"]) > float(current["objective"]) + config.improvement_tolerance:
                    current = strongest
                    current_design = _make_design({"camber_pct": current["Camber (% chord)"],
                        "camber_position_pct": current["Camber position (% chord)"],
                        "thickness_pct": current["Thickness (% chord)"]}, config.reference_alpha)
                    if float(current["objective"]) > float(local_best["objective"]):
                        local_best = current
                    path.append({**current, "path_event": "steepest ascent"})
                else:
                    steps = {k: v * config.step_reduction for k, v in steps.items()}
            else:
                steps = {k: v * config.step_reduction for k, v in steps.items()}
            if all(steps[k] < config.minimum_steps[k] for k in PARAMETERS):
                break
        if global_best is None or float(local_best["objective"]) > float(global_best["objective"]):
            global_best = local_best

    report("Search complete")
    if global_best is None:
        best_design = None; best_metrics = None
        message = "No geometry candidates converged across the requested angle range. Check XFOIL and the operating conditions."
    else:
        best_design = _make_design({"camber_pct": global_best["Camber (% chord)"],
            "camber_position_pct": global_best["Camber position (% chord)"],
            "thickness_pct": global_best["Thickness (% chord)"]}, config.reference_alpha)
        best_metrics = {"mean_CL": float(global_best["mean_CL"]), "mean_CD": float(global_best["mean_CD"]),
            "mean_L/D": float(global_best["mean_L/D"]),
            "weighted_mean_L/D": float(global_best["weighted_mean_L/D"]),
            "weighted_std_L/D": float(global_best["weighted_std_L/D"]),
            "objective": float(global_best["objective"]), "worst_L/D": float(global_best["worst_L/D"]),
            "AoA points converged": float(global_best["AoA points converged"])}
        # Empirical design-space plateau estimate from already-evaluated candidates.
        # This is a diagnostic, not a guaranteed global sensitivity analysis.
        best_vals = [global_best["Camber (% chord)"], global_best["Camber position (% chord)"], global_best["Thickness (% chord)"]]
        names = ["camber_pct", "camber_position_pct", "thickness_pct"]
        spans = [max(config.bounds[n][1] - config.bounds[n][0], 1e-9) for n in names]
        nearby = []
        for candidate in evaluations:
            if candidate["status"] != "converged":
                continue
            vals = [candidate["Camber (% chord)"], candidate["Camber position (% chord)"], candidate["Thickness (% chord)"]]
            distance = sum(((a-b)/span)**2 for a,b,span in zip(vals,best_vals,spans)) ** 0.5
            if distance <= 0.20:
                nearby.append(candidate)
        best_obj = float(global_best["objective"])
        plateau_tolerance = 0.02 * max(abs(best_obj), 1e-9)
        plateau = [r for r in nearby if float(r["objective"]) >= best_obj - plateau_tolerance]
        best_metrics["nearby_geometries"] = float(len(nearby))
        best_metrics["plateau_geometries"] = float(len(plateau))
        best_metrics["plateau_fraction"] = float(len(plateau) / len(nearby)) if nearby else 0.0
        best_metrics["nearby_mean_objective"] = float(sum(float(r["objective"]) for r in nearby) / len(nearby)) if nearby else best_obj
        message = "Completed. Geometry ranked by weighted mean L/D with a penalty for variation across the operating envelope."
    return SearchResult(best_design, best_metrics, evaluations, path, len(evaluations), completed_restarts, message)
