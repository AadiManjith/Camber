from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aerofoil import AirfoilDesign, coordinates_as_text, naca4_coordinates
from hill_climb import SearchConfig, optimise
from xfoil_engine import XFoilError, evaluate_airfoil, find_xfoil_executable


st.set_page_config(
    page_title="Camber | Airfoil Optimiser",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=IBM+Plex+Mono:wght@400;500;600&family=Source+Sans+3:wght@400;500;600;700&display=swap');

    :root {
      --ink: #203342; --blue: #173f63; --blue-deep: #12334f;
      --sage: #71877e; --accent: #c56d3f; --paper: #f4f3ee;
      --panel: #fbfaf6; --line: #d8d9d2; --muted: #68757a;
    }
    html, body, [class*="css"] { font-family: 'Source Sans 3', sans-serif; color: var(--ink); }
    .stApp { background: var(--paper); }
    .block-container { padding: 2rem clamp(1rem, 3vw, 3rem) 3rem; max-width: 1560px; }
    h1, h2, h3, h4 { font-family: 'Fraunces', Georgia, serif !important; color: var(--ink); letter-spacing: -.025em; }
    [data-testid="stSidebar"] { background: #eeeee8; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] > div { padding-top: 1.5rem; }
    [data-testid="stSidebar"] h2 { font-family: 'Fraunces', Georgia, serif; }
    .hero { border-top: 4px solid var(--blue); border-bottom: 1px solid var(--line); padding: 1.5rem 0 1.35rem; background: transparent; margin-bottom: 1.5rem; }
    .eyebrow, .section-kicker { color: var(--blue); font-family: 'IBM Plex Mono', monospace; font-size: .72rem; letter-spacing: .13em; text-transform: uppercase; margin-bottom: .55rem; }
    .hero h1 { font-family: 'Fraunces', Georgia, serif; font-size: clamp(2.2rem, 4.5vw, 3.7rem); line-height: 1.02; margin: 0; color: var(--ink); font-weight: 700; }
    .hero p { color: #53636b; font-size: 1.08rem; max-width: 820px; margin: .8rem 0 0; line-height: 1.55; }
    .chip-row { display:flex; gap:.45rem; flex-wrap:wrap; margin-top:1rem; }
    .chip { border:1px solid #cbd2d0; color:var(--blue-deep); background:#e9eeeb; padding:.25rem .55rem; border-radius:2px; font-size:.7rem; font-family:'IBM Plex Mono',monospace; }
    .section-title { font-family:'Fraunces', Georgia, serif; font-size:1.45rem; font-weight:700; letter-spacing:-.02em; margin:0 0 .35rem; color:var(--ink); }
    .muted { color:var(--muted); font-size:.92rem; line-height:1.55; }
    .metric-card { background:var(--panel); border:1px solid var(--line); border-top:2px solid var(--blue); border-radius:2px; padding:.85rem 1rem; min-height:104px; }
    .metric-label { color:#66747a; font-size:.72rem; font-family:'IBM Plex Mono',monospace; text-transform:uppercase; letter-spacing:.07em; }
    .metric-value { font-family:'Fraunces', Georgia, serif; font-size:1.8rem; font-weight:700; color:var(--ink); margin-top:.2rem; }
    .metric-note { color:var(--sage); font-size:.78rem; margin-top:.12rem; }
    .status-good { color:#39745f; font-weight:700; }
    .status-bad { color:#a34d37; font-weight:700; }
    div.stButton > button[kind="primary"] { border-radius:2px; padding:.62rem 1rem; background:var(--blue); border:1px solid var(--blue); color:white; font-weight:700; }
    div.stButton > button { border-radius:2px; }
    div[data-testid="stExpander"] { border:1px solid var(--line); border-radius:2px; background:var(--panel); }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:2px; overflow:hidden; }
    .small-mono { font-family:'IBM Plex Mono',monospace; font-size:.72rem; color:var(--muted); }
    [data-baseweb="tab-list"] { gap:1.1rem; border-bottom:1px solid var(--line); }
    [data-baseweb="tab"] { font-family:'Source Sans 3',sans-serif; font-weight:600; }
    [data-baseweb="tab-highlight"] { background:var(--accent); }
    input, textarea { border-radius:2px !important; }
    @media (max-width: 700px) {
      .block-container { padding: 1rem .85rem 2rem; }
      .hero { padding-top: 1rem; }
      .hero p { font-size: .98rem; }
      .chip-row { gap:.35rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def airfoil_figure(design: AirfoilDesign, title: str = "Section geometry") -> go.Figure:
    coords = naca4_coordinates(design)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=coords[:, 0], y=coords[:, 1], mode="lines",
            line=dict(width=3, color="#173f63"), name="Airfoil surface",
            fill="toself", fillcolor="rgba(49,92,120,.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 0], mode="lines",
            line=dict(color="#aeb8b4", dash="dot", width=1),
            name="Chord line",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        height=360,
        margin=dict(l=12, r=12, t=45, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#203342", family="Source Sans 3"),
        xaxis=dict(title="x / c", range=[-0.04, 1.04], showgrid=True,
                   gridcolor="#e0e1dc", zeroline=False),
        yaxis=dict(title="y / c", scaleanchor="x", scaleratio=1,
                   showgrid=True, gridcolor="#e0e1dc", zeroline=False),
        legend=dict(orientation="h", y=-.18),
    )
    return fig


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def csv_bytes(rows: list[dict]) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def show_sidebar() -> str:
    st.sidebar.markdown("## Camber")
    st.sidebar.markdown(
        '<div class="small-mono">AIRFOIL DESIGN AND ANALYSIS</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
    detected = find_xfoil_executable() or ""
    st.sidebar.markdown("### Solver connection")
    exe = st.sidebar.text_input(
        "XFOIL executable path",
        value=st.session_state.get("xfoil_executable", detected),
        placeholder=r"C:\\xfoil\\xfoil.exe",
        help="Choose the XFOIL executable. You can also set the XFOIL_PATH environment variable.",
        key="xfoil_path_input",
    ).strip().strip('"')
    st.session_state["xfoil_executable"] = exe
    if exe and (Path(exe).expanduser().is_file() or shutil.which(exe)):
        st.sidebar.markdown('<span class="status-good">● Executable located</span>', unsafe_allow_html=True)
    elif exe:
        st.sidebar.markdown('<span class="status-bad">● Path not found</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="status-bad">● XFOIL not configured</span>', unsafe_allow_html=True)
    st.sidebar.caption("This app uses XFOIL's viscous polar solver. It does not substitute an estimated drag model.")
    st.sidebar.divider()
    st.sidebar.markdown("### Workflow")
    st.sidebar.markdown(
        "1. Set the flow conditions.\n2. Define the design bounds.\n3. Run the random-start search.\n4. Inspect and export the best design.")
    st.sidebar.divider()
    st.sidebar.caption("Camber · Steepest-ascent optimiser · NACA-style 4-digit sections")
    return exe


xfoil_executable = show_sidebar()


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">CAMBER / AIRFOIL DESIGN</div>
      <h1>Airfoil geometry optimiser</h1>
      <p>Explore four-digit-style section geometries using a random-restart steepest-ascent search.
      Candidate geometries are assessed with XFOIL across a user-defined angle-of-attack envelope.</p>
      <div class="chip-row">
        <span class="chip">XFOIL solver</span>
        <span class="chip">3 geometry variables</span>
        <span class="chip">Steepest ascent / random restarts</span>
        <span class="chip">Live geometry preview</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


optimise_tab, geometry_tab, method_tab, physics_tab = st.tabs(
    ["Optimisation", "Geometry explorer", "Method & assumptions", "Maths & physics"]
)


# -----------------------------------------------------------------------------
# Optimisation tab
# -----------------------------------------------------------------------------
with optimise_tab:
    top_left, top_right = st.columns([1.35, 1], gap="large")

    with top_left:
        st.markdown('<div class="section-kicker">01 / Operating point</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Flow conditions</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">Each candidate geometry is assessed at every angle in the selected operating envelope.</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        reynolds_text = c1.text_input(
            "Reynolds number (–)",
            value="1,000,000",
            help="Enter a dimensionless Reynolds number. Commas are optional; based on chord length and freestream conditions.",
        )
        try:
            reynolds = int(reynolds_text.replace(",", "").replace(" ", ""))
            if not 10_000 <= reynolds <= 20_000_000:
                raise ValueError("Reynolds number must be between 10,000 and 20,000,000.")
            # Reformat on each rerun so groups of three digits remain easy to read.
            formatted_reynolds = f"{reynolds:,}"
            if reynolds_text != formatted_reynolds:
                c1.caption(f"Parsed value: {formatted_reynolds}")
        except ValueError:
            reynolds = 1_000_000
            c1.error("Enter a whole number from 10,000 to 20,000,000. The default value will be used until corrected.")
        mach = c2.number_input("Mach number (–)", min_value=0.0, max_value=0.79,
                               value=0.10, step=0.01, format="%.2f")
        iterations_xfoil = c3.number_input("XFOIL iterations (count)", min_value=50, max_value=1000,
                                           value=250, step=25)

    with top_right:
        st.markdown('<div class="section-kicker">02 / Search strategy</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Hill-climb controls</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">Set the number of random starts and the search limits for each start.</div>', unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        restarts = s1.number_input("Random starts (count)", min_value=1, max_value=10, value=2, step=1)
        max_iterations = s2.number_input("Iterations / start (count)", min_value=1, max_value=60, value=14, step=1)
        evaluation_budget = s3.number_input("Evaluation budget (geometries)", min_value=16, max_value=600, value=160, step=8, help="One geometry evaluation runs XFOIL once at every angle in the selected AoA range.")
        seed = st.number_input("Random seed (integer)", min_value=0, max_value=999_999, value=42, step=1)

    st.markdown("---")
    st.markdown('<div class="section-kicker">03 / Design space</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Choose the parameter bounds</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">The search samples random geometries within these limits, then tests positive and negative moves in each geometry variable. The AoA range is an operating envelope, not a geometry variable.</div>', unsafe_allow_html=True)

    b1, b2, b3, b4 = st.columns(4)
    camber_bounds = b1.slider("Camber (% chord)", 0.0, 9.0, (0.0, 6.0), 0.1)
    position_bounds = b2.slider("Camber position (% chord)", 10, 90, (20, 70), 1)
    thickness_bounds = b3.slider("Thickness (% chord)", 5.0, 25.0, (7.0, 20.0), 0.5)
    with b4:
        st.markdown("**Operating AoA range (°)**")
        alpha_min = st.number_input("Minimum AoA (°)", min_value=-10.0, max_value=10.0, value=-2.0, step=0.5)
        alpha_max = st.number_input("Maximum AoA (°)", min_value=-5.0, max_value=20.0, value=10.0, step=0.5)
        alpha_increment = st.number_input("AoA increment (°)", min_value=0.25, max_value=5.0, value=2.0, step=0.25)

    st.markdown("#### Operating-point weighting")
    weight_mode = st.radio("Weighting profile", ["Uniform", "Central AoA emphasis", "Custom"], horizontal=True,
                           help="Weights set the relative importance of each angle. They are normalised automatically.")
    variability_penalty = st.slider("Variation penalty (–)", 0.0, 1.0, 0.25, 0.05,
        help="Subtracts this fraction of the weighted standard deviation of L/D from the weighted mean. Higher values favour consistent performance across AoA.")
    import numpy as np
    _angles_for_weights = np.arange(float(alpha_min), float(alpha_max) + float(alpha_increment) * 0.25, float(alpha_increment))
    _angles_for_weights = [float(a) for a in _angles_for_weights if a <= float(alpha_max) + 1e-8]
    if not _angles_for_weights or abs(_angles_for_weights[-1] - float(alpha_max)) > 1e-6:
        _angles_for_weights.append(float(alpha_max))
    if weight_mode == "Uniform":
        angle_weights = [1.0] * len(_angles_for_weights)
    elif weight_mode == "Central AoA emphasis":
        centre = (float(alpha_min) + float(alpha_max)) / 2
        spread = max((float(alpha_max) - float(alpha_min)) / 3, 0.1)
        angle_weights = [float(np.exp(-0.5*((a-centre)/spread)**2)) for a in _angles_for_weights]
    else:
        st.caption("Set relative importance for each operating angle. A value of 2 gives that point twice the weight of a point set to 1.")
        weight_cols = st.columns(min(6, len(_angles_for_weights)))
        angle_weights = []
        for idx, angle in enumerate(_angles_for_weights):
            with weight_cols[idx % len(weight_cols)]:
                angle_weights.append(float(st.number_input(f"{angle:g}°", min_value=0.0, max_value=10.0, value=1.0, step=0.25, key=f"angle_weight_{idx}_{angle}")))
        if sum(angle_weights) <= 0:
            st.warning("At least one angle weight must be greater than zero; uniform weights will be used.")
            angle_weights = [1.0] * len(_angles_for_weights)

    with st.expander("Advanced search resolution", expanded=False):
        st.caption("Initial step sizes are reduced whenever no neighbouring move improves L/D. Search stops when all step sizes fall below their minimum values, the iteration limit is reached, or the evaluation budget is used.")
        q1, q2, q3 = st.columns(3)
        step_camber = q1.number_input("Camber step (% chord)", min_value=0.05, max_value=3.0, value=0.5, step=0.05)
        step_position = q2.number_input("Position step (% chord)", min_value=0.5, max_value=20.0, value=5.0, step=0.5)
        step_thickness = q3.number_input("Thickness step (% chord)", min_value=0.05, max_value=5.0, value=1.0, step=0.05)
        q5, q6, q7 = st.columns(3)
        min_camber = q5.number_input("Minimum camber step (% chord)", min_value=0.01, max_value=1.0, value=0.1, step=0.01)
        min_position = q6.number_input("Minimum position step (% chord)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
        min_thickness = q7.number_input("Minimum thickness step (% chord)", min_value=0.01, max_value=1.0, value=0.25, step=0.01)

    run_col, info_col = st.columns([1, 2.8])
    with run_col:
        run_clicked = st.button("Run optimisation", type="primary", use_container_width=True)
    with info_col:
        st.markdown(
            '<div class="muted">Each iteration compares up to six neighbouring geometries. The best improving neighbour is selected; if none improve, the step sizes contract.</div>',
            unsafe_allow_html=True,
        )

    if run_clicked:
        st.session_state.pop("search_result", None)
        if not xfoil_executable or not (Path(xfoil_executable).expanduser().is_file() or shutil.which(xfoil_executable)):
            st.error("Set a valid XFOIL executable path in the sidebar before starting the optimisation.")
        elif alpha_min >= alpha_max:
            st.error("Maximum AoA must be greater than minimum AoA.")
        elif camber_bounds[0] > camber_bounds[1] or position_bounds[0] > position_bounds[1]:
            st.error("Check the design bounds and try again.")
        else:
            bounds = {
                "camber_pct": tuple(map(float, camber_bounds)),
                "camber_position_pct": tuple(map(float, position_bounds)),
                "thickness_pct": tuple(map(float, thickness_bounds)),
            }
            search_config = SearchConfig(
                bounds=bounds,
                initial_steps={
                    "camber_pct": float(step_camber),
                    "camber_position_pct": float(step_position),
                    "thickness_pct": float(step_thickness),
                },
                minimum_steps={
                    "camber_pct": float(min_camber),
                    "camber_position_pct": float(min_position),
                    "thickness_pct": float(min_thickness),
                },
                random_restarts=int(restarts),
                max_iterations=int(max_iterations),
                max_evaluations=int(evaluation_budget),
                random_seed=int(seed),
                reference_alpha=(float(alpha_min) + float(alpha_max)) / 2.0,
                angle_weights=angle_weights,
                variability_penalty=float(variability_penalty),
            )

            progress = st.progress(0.0)
            progress_text = st.empty()

            def update_progress(done: int, total: int, message: str) -> None:
                progress.progress(min(done / max(total, 1), 1.0))
                progress_text.caption(f"{message} · {done}/{total} unique geometries")

            from types import SimpleNamespace
            import numpy as np
            operating_angles = np.arange(float(alpha_min), float(alpha_max) + float(alpha_increment) * 0.25,
                                         float(alpha_increment))
            operating_angles = [float(a) for a in operating_angles if a <= float(alpha_max) + 1e-8]
            if not operating_angles or abs(operating_angles[-1] - float(alpha_max)) > 1e-6:
                operating_angles.append(float(alpha_max))

            def evaluator(design: AirfoilDesign):
                points = []
                failures = []
                for alpha in operating_angles:
                    point_design = AirfoilDesign(design.camber_pct, design.camber_position_pct,
                                                 design.thickness_pct, alpha)
                    try:
                        points.append(evaluate_airfoil(point_design, float(reynolds), float(mach),
                            executable=xfoil_executable, iteration_limit=int(iterations_xfoil)))
                    except Exception as exc:
                        failures.append(f"{alpha:g}°: {str(exc).splitlines()[0]}")
                # A geometry must converge at every requested operating angle;
                # otherwise it is not compared on an incomplete envelope.
                if failures:
                    raise RuntimeError(f"{len(failures)} of {len(operating_angles)} AoA points failed. " + "; ".join(failures[:2]))
                ratios = np.asarray([p.ld for p in points], dtype=float)
                weights = np.asarray(angle_weights, dtype=float)
                weights = weights / weights.sum()
                weighted_mean = float(np.sum(weights * ratios))
                weighted_std = float(np.sqrt(np.sum(weights * (ratios - weighted_mean) ** 2)))
                objective = weighted_mean - float(variability_penalty) * weighted_std
                return SimpleNamespace(cl=float(np.mean([p.cl for p in points])),
                    cd=float(np.mean([p.cd for p in points])), ld=float(np.mean(ratios)),
                    weighted_ld=weighted_mean, weighted_std=weighted_std, objective=objective,
                    worst_ld=float(np.min(ratios)), points=len(points))

            try:
                with st.spinner("Running XFOIL analyses and searching the design space…"):
                    search_result = optimise(evaluator, search_config, update_progress)
                st.session_state["search_result"] = search_result
                st.session_state["search_conditions"] = {
                    "Reynolds number": int(reynolds),
                    "Mach number": float(mach),
                    "XFOIL iterations": int(iterations_xfoil),
                    "random starts": int(restarts),
                    "iterations per start": int(max_iterations),
                    "evaluation budget (geometries)": int(evaluation_budget),
                    "AoA range": f"{alpha_min:g}° to {alpha_max:g}°",
                    "AoA increment": float(alpha_increment),
                    "AoA points per geometry": len(operating_angles),
                    "weighting profile": weight_mode,
                    "angle weights": {f"{a:g} deg": w for a, w in zip(operating_angles, angle_weights)},
                    "variation penalty": float(variability_penalty),
                }
                progress.progress(1.0)
                progress_text.success(search_result.message)
            except Exception as exc:
                st.error(f"The optimisation could not complete: {exc}")

    result = st.session_state.get("search_result")
    if result is not None:
        st.markdown("---")
        st.markdown('<div class="section-kicker">04 / Search result</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Best converged design</div>', unsafe_allow_html=True)
        if result.best_design is None or result.best_metrics is None:
            st.warning(result.message)
        else:
            best = result.best_design
            metrics = result.best_metrics
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                metric_card("Weighted L/D", f"{metrics['weighted_mean_L/D']:.2f}", "Importance-weighted mean")
            with m2:
                metric_card("Robust objective", f"{metrics['objective']:.2f}", "Weighted mean − variation penalty")
            with m3:
                metric_card("L/D variation", f"{metrics['weighted_std_L/D']:.2f}", "Weighted standard deviation")
            with m4:
                metric_card("Evaluations", f"{result.evaluation_count}", f"{result.completed_restarts} completed starts")

            left, right = st.columns([1.05, 1.2], gap="large")
            with left:
                st.markdown("#### Optimised parameters")
                design_table = pd.DataFrame(
                    [
                        ["Camber", f"{best.camber_pct:.3f} % chord"],
                        ["Camber position", f"{best.camber_position_pct:.3f} % chord"],
                        ["Thickness", f"{best.thickness_pct:.3f} % chord"],
                        ["Optimised AoA envelope", st.session_state.get("search_conditions", {}).get("AoA range", "")],
                        ["Nearest NACA code", best.approximate_naca_code],
                    ], columns=["Parameter", "Best value"]
                )
                st.dataframe(design_table, hide_index=True, use_container_width=True)
                st.caption("The nearest NACA designation is a rounded label. The actual profile uses the continuous geometry values shown above.")
            with right:
                st.plotly_chart(airfoil_figure(best, "Optimised airfoil geometry"), use_container_width=True)

            st.markdown("#### Design-space robustness")
            r1, r2, r3 = st.columns(3)
            r1.metric("Nearby designs sampled", f"{int(metrics.get('nearby_geometries', 0))}")
            r2.metric("Within 2% of optimum", f"{int(metrics.get('plateau_geometries', 0))}")
            r3.metric("Plateau fraction", f"{100*metrics.get('plateau_fraction', 0):.1f}%")
            st.caption("A broad, forgiving peak has many nearby sampled geometries with objective values close to the best. This is an empirical indication only: the search history may not sample the neighbourhood evenly. Increase random starts or run a dedicated local perturbation study for stronger evidence.")

            st.markdown("#### Geometry search history")
            converged_rows = [row for row in result.evaluations if row["status"] == "converged"]
            if converged_rows:
                hist_df = pd.DataFrame(converged_rows)
                chart = px.scatter(
                    hist_df, x="evaluation", y="objective", color="restart",
                    hover_data=["Camber (% chord)", "Camber position (% chord)",
                                "Thickness (% chord)", "worst_L/D", "AoA points converged"],
                    labels={"evaluation": "Unique geometry evaluation", "objective": "Robust weighted objective", "restart": "Random start"},
                )
                chart.update_layout(
                    height=340, margin=dict(l=10, r=10, t=20, b=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#203342"),
                    xaxis=dict(gridcolor="#e0e1dc"),
                    yaxis=dict(gridcolor="#e0e1dc"),
                )
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("No converged evaluations were recorded.")

            all_df = pd.DataFrame(result.evaluations)
            with st.expander("View every evaluated candidate", expanded=False):
                st.dataframe(all_df, use_container_width=True, hide_index=True)

            export_col1, export_col2, export_col3 = st.columns(3)
            with export_col1:
                st.download_button(
                    "Download evaluation CSV",
                    data=csv_bytes(result.evaluations),
                    file_name="camber_evaluation_history.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with export_col2:
                coords = naca4_coordinates(best)
                st.download_button(
                    "Download best airfoil .dat",
                    data=coordinates_as_text(coords),
                    file_name=f"camber_best_{best.approximate_naca_code}.dat",
                    mime="text/plain",
                    use_container_width=True,
                )
            with export_col3:
                st.download_button(
                    "Download best design JSON",
                    data=pd.Series({**best.as_dict(), **metrics}).to_json(indent=2),
                    file_name="camber_best_design.json",
                    mime="application/json",
                    use_container_width=True,
                )


# -----------------------------------------------------------------------------
# Geometry explorer tab
# -----------------------------------------------------------------------------
with geometry_tab:
    st.markdown('<div class="section-kicker">LIVE DESIGN CANVAS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Build a section profile</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">Adjust the three geometric variables to inspect the resulting NACA-style section. Angle of attack is an operating condition, not a geometric property. This preview is geometric only; aerodynamic coefficients are calculated by XFOIL in the optimisation tab.</div>', unsafe_allow_html=True)

    stored_result = st.session_state.get("search_result")
    default_design = stored_result.best_design if stored_result and stored_result.best_design else AirfoilDesign(2.0, 40.0, 12.0, 4.0)
    gc1, gc2 = st.columns([1, 1.2], gap="large")
    with gc1:
        gm = st.slider("Camber (% chord) · geometry", 0.0, 9.0, float(default_design.camber_pct), 0.1, key="geom_camber")
        gp = st.slider("Camber position (% chord) · geometry", 10.0, 90.0, float(default_design.camber_position_pct), 1.0, key="geom_position")
        gt = st.slider("Thickness (% chord) · geometry", 5.0, 25.0, float(default_design.thickness_pct), 0.5, key="geom_thickness")
        ga = st.slider("Angle of attack (deg) · reference only", -5.0, 15.0, float(default_design.alpha_deg), 0.25, key="geom_alpha")
        geometry_design = AirfoilDesign(gm, gp, gt, ga)
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>Nearest four-digit label</div>"
            f"<div class='metric-value'>{geometry_design.approximate_naca_code}</div>"
            f"<div class='metric-note'>Continuous geometry · chord normalised to 1</div></div>",
            unsafe_allow_html=True,
        )
    with gc2:
        st.plotly_chart(airfoil_figure(geometry_design, "Live airfoil cross-section"), use_container_width=True)
        st.download_button(
            "Export current coordinates (.dat)",
            data=coordinates_as_text(naca4_coordinates(geometry_design)),
            file_name=f"camber_section_{geometry_design.approximate_naca_code}.dat",
            mime="text/plain",
        )


# -----------------------------------------------------------------------------
# Method tab
# -----------------------------------------------------------------------------
with method_tab:
    st.markdown('<div class="section-kicker">ALGORITHM NOTES</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">How the search works</div>', unsafe_allow_html=True)
    st.markdown(
        r"""
        **Objective:** maximise weighted mean pointwise \(L/D=C_L/C_D\), less a penalty proportional to its weighted standard deviation across the operating envelope.

        **1. Random initialisation.** Each restart begins at a random point inside
        the camber, camber-position and thickness bounds.

        **2. Neighbourhood evaluation.** For each geometry variable, the algorithm tests a positive and negative step while holding the other two fixed. That gives up to six neighbouring geometries per iteration. Each geometry is evaluated at every AoA in the selected envelope.

        **3. Steepest ascent.** If any neighbour improves \(L/D\), the algorithm
        moves to the neighbour with the greatest improvement. It does not simply
        take the first variable that improves.

        **4. Step contraction.** If no neighbour improves the objective, all step
        sizes are multiplied by the reduction factor. This lets the search move
        from broad exploration to finer local refinement.

        **5. Multiple starts.** The best converged result across the random starts
        is reported. This reduces, but does not eliminate, the risk of ending at a
        local maximum.
        """
    )
    st.markdown("---")
    st.markdown("#### Model and interpretation")
    st.markdown(
        r"""
        - **Geometry:** continuous NACA four-digit-style camber-line and thickness
          equations. Because the variables are continuous, the displayed nearest
          four-digit NACA code is only an approximate label.
        - **Aerodynamic solver:** XFOIL viscous analysis. Each candidate geometry is run at every requested angle of attack. The objective is the weighted mean L/D less a user-selected variability penalty. The weighted standard deviation penalises uneven performance across the AoA envelope. A separate plateau diagnostic counts nearby evaluated geometries within 2% of the optimum objective.
        - **Positive lift:** points with non-positive lift or drag are excluded
          from the maximisation objective.
        - **Convergence:** an XFOIL point that fails to converge is recorded as a
          failed evaluation and is not selected as the next step.

        **Important limitation:** XFOIL is a two-dimensional panel / boundary-layer
        method, not a substitute for validated CFD or wind-tunnel testing. Results
        are sensitive to Reynolds number, Mach number, transition assumptions,
        surface roughness and viscous convergence. Treat the optimum as a candidate
        for further validation rather than a verified real-world optimum. In
        particular, this app is configured for subsonic flow (Mach < 0.8); it is
        not a supersonic parachute or high-Mach analysis tool.
        """
    )
    st.info("To run this website locally, install the Python requirements and a separate XFOIL executable. See README.md in the project folder.")



# -----------------------------------------------------------------------------
# Maths and physics tab
# -----------------------------------------------------------------------------
with physics_tab:
    st.markdown('<div class="section-kicker">ENGINEERING PRINCIPLES</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Mathematics and aerodynamic physics</div>', unsafe_allow_html=True)
    st.markdown(
        "Camber searches for a two-dimensional aerofoil section that performs well over a specified operating range. Geometry is varied; flow conditions and the angle-of-attack schedule are held fixed during a search.")

    st.markdown("#### 1. Lift, drag and aerodynamic efficiency")
    st.latex(r"L = \frac{1}{2}\rho V^2 S C_L \qquad D = \frac{1}{2}\rho V^2 S C_D")
    st.markdown(r"Lift and drag are the aerodynamic forces normal and parallel to the freestream. The coefficients \(C_L\) and \(C_D\) express those forces in dimensionless form. For a fixed flow condition and reference area, their ratio measures aerodynamic efficiency:")
    st.latex(r"\frac{L}{D} = \frac{C_L}{C_D}")
    st.markdown("A high lift-to-drag ratio is useful, but a design that achieves it at only one narrow angle may be less useful across a real operating envelope.")

    st.markdown("#### 2. The weighted objective function")
    st.markdown("For each candidate geometry, XFOIL calculates pointwise lift and drag coefficients at each selected angle of attack. Camber combines those pointwise ratios using the user-defined importance weights:")
    st.latex(r"\mu_w = \sum_{i=1}^{n} w_i \left(\frac{C_{L,i}}{C_{D,i}}\right), \qquad \sum_{i=1}^{n} w_i = 1")
    st.markdown("The weighted standard deviation measures how much the L/D values vary around that weighted mean:")
    st.latex(r"\sigma_w = \sqrt{\sum_{i=1}^{n} w_i \left(\frac{C_{L,i}}{C_{D,i}}-\mu_w\right)^2}")
    st.markdown("The search maximises the robust objective:")
    st.latex(r"J = \mu_w - \lambda \sigma_w")
    st.markdown(r"Here, \(\lambda\) is the variation-penalty setting. At zero, the optimiser maximises weighted mean L/D alone. Increasing it makes variation across the angle range more costly. The weights are normalised before use, so their relative values matter rather than their absolute scale.")

    st.markdown("#### 3. Why angle of attack matters")
    st.markdown("Angle of attack is the angle between the aerofoil reference chord and the oncoming flow. Changing it changes the pressure distribution and circulation around the section, which changes lift and drag. At sufficiently high angles, boundary-layer separation can grow and lift may stop increasing; this is associated with stall. The precise behaviour depends on Reynolds number, surface condition, geometry and transition assumptions.")

    st.markdown("#### 4. What the geometry variables change")
    geometry_notes = pd.DataFrame([
        ["Camber", "Maximum displacement of the mean camber line from the chord", "Changes the pressure distribution and the lift produced at a given angle."],
        ["Camber position", "Chordwise location of maximum camber", "Changes where curvature is concentrated and influences the pressure recovery."],
        ["Thickness", "Maximum thickness as a percentage of chord", "Affects the section shape, pressure gradients, structural depth and viscous behaviour."],
    ], columns=["Variable", "Geometric meaning", "Aerodynamic relevance"])
    st.dataframe(geometry_notes, hide_index=True, use_container_width=True)

    st.markdown("#### 5. What the optimiser actually does")
    st.markdown(r"The random-restart steepest-ascent search starts from several random geometries. At each step it perturbs one geometry variable at a time in both directions, evaluates the resulting neighbours, and moves to the candidate with the greatest increase in \(J\). If none improves the objective, the step sizes are reduced. The process stops when its iteration, evaluation or minimum-step limit is reached.")
    st.info("The objective is a design criterion, not a universal measure of airfoil quality. Its usefulness depends on choosing an angle range, weighting profile, Reynolds number and Mach number that represent the intended application. XFOIL is a two-dimensional panel/boundary-layer method; results should be validated before being treated as real-world performance predictions.")


st.markdown(
    "<div style='text-align:center;color:#64748b;font-family:IBM Plex Mono,monospace;font-size:.7rem;margin-top:2.5rem;'>CAMBER · NUMERICAL DESIGN EXPLORATION · PYTHON + STREAMLIT + XFOIL</div>",
    unsafe_allow_html=True,
)
