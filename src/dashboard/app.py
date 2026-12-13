"""Streamlit dashboard for LegalBench Forge results.

Run with ``lbforge dashboard`` or ``streamlit run src/dashboard/app.py``.
Reads run files (``run_*.json``), calibration reports (``cal_*.json``) and contamination scans
(``scan_*.json``) from the results directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):  # executed by `streamlit run` as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluator.rubrics import DIMENSIONS  # noqa: E402

# Validated categorical order (reference palette). Colors follow the *model*, assigned in a
# fixed order by first appearance — never by rank — so filtering never repaints survivors.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
          "#ec4647"]
SEQUENTIAL_BLUE = ["#eaf3fd", "#bcd8f7", "#7fb3ee", "#3f8ce2", "#1d63b8", "#123f78"]
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


# ---------------------------------------------------------------------------
# Data loading (pure functions — unit-testable without Streamlit)
# ---------------------------------------------------------------------------

def load_runs(results_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (runs, results) frames from every ``run_*.json`` in ``results_dir``."""
    run_rows, result_rows = [], []
    for p in sorted(Path(results_dir).glob("run_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        run = data.get("run", {})
        meta = run.get("metadata", {})
        run_rows.append({
            "run_id": run.get("run_id"), "model_id": run.get("model_id"),
            "timestamp": pd.to_datetime(run.get("timestamp"), utc=True),
            "overall_score": run.get("overall_score"), "total_samples": run.get("total_samples"),
            "benchmark": meta.get("benchmark_id"), "grader": meta.get("grader"),
            "fingerprint": meta.get("eval_fingerprint"), "path": str(p),
            "clean_subset_score": meta.get("overall_score_clean_subset"),
        })
        for r in data.get("results", []):
            row = {"run_id": run.get("run_id"), "model_id": r["model_id"],
                   "sample_id": r["sample_id"], "task_name": r["task_name"],
                   "domain": r["domain"], "overall_score": r["overall_score"],
                   "overall_label": r["overall_label"], "response": r["model_response"]}
            for d in r.get("dimension_scores", []):
                row[d["dimension"]] = d["score"]
            result_rows.append(row)
    runs = pd.DataFrame(run_rows)
    if not runs.empty:
        runs = runs.sort_values("timestamp").reset_index(drop=True)
        runs["label"] = runs["model_id"] + " · " + runs["timestamp"].dt.strftime("%m-%d %H:%M")
    return runs, pd.DataFrame(result_rows)


def load_reports(results_dir: str | Path, prefix: str) -> list[dict]:
    out = []
    for p in sorted(Path(results_dir).glob(f"{prefix}_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            data["_path"] = str(p)
            out.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return out


def color_map(models: list[str]) -> dict[str, str]:
    """Fixed-order categorical assignment; beyond 8 models, fold to gray."""
    return {m: SERIES[i] if i < len(SERIES) else "#9c9c9c" for i, m in enumerate(models)}


def domain_scores(results: pd.DataFrame) -> pd.DataFrame:
    return (results.groupby(["model_id", "domain"], as_index=False)["overall_score"].mean()
            .rename(columns={"overall_score": "score"}))


def dimension_scores(results: pd.DataFrame) -> pd.DataFrame:
    dims = [d for d in DIMENSIONS if d in results.columns]
    long = results.melt(id_vars=["model_id"], value_vars=dims, var_name="dimension",
                        value_name="score")
    return long.groupby(["model_id", "dimension"], as_index=False)["score"].mean()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _style(fig, height: int = 380):
    fig.update_layout(
        template="plotly_white", height=height, margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend={"orientation": "h", "y": 1.08, "x": 0, "title": None},
        font={"size": 13}, bargap=0.25, bargroupgap=0.08,
        hoverlabel={"bgcolor": "white"},
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont={"color": TEXT_SECONDARY})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont={"color": TEXT_SECONDARY})
    fig.update_traces(marker_line_width=0, selector={"type": "bar"})
    return fig


def main() -> None:  # pragma: no cover - UI code
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="LegalBench Forge", layout="wide")
    st.title("LegalBench Forge")
    results_dir = st.sidebar.text_input("Results directory", "data/results")
    runs, results = load_runs(results_dir)
    if runs.empty:
        st.info(f"No runs in `{results_dir}`. Try `lbforge evaluate --models "
                "mock:weak,mock:strong --compare`.")
        return

    latest = runs.groupby("model_id").tail(1)
    chosen = st.sidebar.multiselect("Runs", runs["label"].tolist(),
                                    default=latest["label"].tolist())
    sel_runs = runs[runs["label"].isin(chosen)]
    res = results[results["run_id"].isin(sel_runs["run_id"])]
    domains = sorted(res["domain"].unique())
    dom_filter = st.sidebar.multiselect("Domains", domains, default=domains)
    res = res[res["domain"].isin(dom_filter)]
    if res.empty:
        st.warning("Nothing selected.")
        return
    models = list(dict.fromkeys(runs["model_id"]))  # stable order across the whole history
    cmap = color_map(models)

    tabs = st.tabs(["Overview", "Dimensions", "Distribution", "Calibration", "Contamination",
                    "History", "Samples"])

    with tabs[0]:
        cols = st.columns(min(4, len(sel_runs)) or 1)
        for i, (_, r) in enumerate(sel_runs.iterrows()):
            sub = res[res["run_id"] == r["run_id"]]
            cols[i % len(cols)].metric(r["model_id"], f"{sub['overall_score'].mean():.3f}",
                                       help=f"{len(sub)} samples · grader {r['grader']}")
        ds = domain_scores(res)
        fig = px.bar(ds, x="domain", y="score", color="model_id", barmode="group",
                     color_discrete_map=cmap, range_y=[0, 1],
                     labels={"score": "Mean score", "domain": "", "model_id": "Model"},
                     title="Mean score by legal domain")
        st.plotly_chart(_style(fig), width="stretch")
        ts = res.groupby(["task_name", "model_id"])["overall_score"].mean().unstack()
        st.caption("Mean score by task")
        st.dataframe(ts.style.format("{:.3f}"), width="stretch")

    with tabs[1]:
        dm = dimension_scores(res)
        fig = px.bar(dm, x="dimension", y="score", color="model_id", barmode="group",
                     color_discrete_map=cmap, range_y=[0, 1],
                     labels={"score": "Mean score", "dimension": "", "model_id": "Model"},
                     title="Rubric dimensions")
        st.plotly_chart(_style(fig), width="stretch")
        st.caption("Separate dimensions expose failure modes a single score hides — e.g. "
                   "correct conclusions with fabricated citations.")

    with tabs[2]:
        fig = px.box(res, x="model_id", y="overall_score", color="model_id",
                     color_discrete_map=cmap, points="all",
                     labels={"overall_score": "Overall score", "model_id": ""},
                     title="Per-sample score distribution")
        fig.update_traces(marker={"size": 8, "opacity": 0.55})
        st.plotly_chart(_style(fig), width="stretch")
        labels = (res.groupby(["model_id", "overall_label"]).size()
                  .unstack(fill_value=0).reindex(columns=["correct", "partial", "incorrect"],
                                                 fill_value=0))
        st.caption("Label counts")
        st.dataframe(labels, width="stretch")

    with tabs[3]:
        cals = load_reports(results_dir, "cal")
        if not cals:
            st.info("No calibration reports. Run `lbforge calibrate` or "
                    "`lbforge run --calibration-report`.")
        else:
            names = [f"{c['report_id']} · {c.get('domain', 'all')}" for c in cals]
            pick = st.selectbox("Report", names, index=len(names) - 1)
            cal = cals[names.index(pick)]
            if cal.get("simulated_annotations"):
                st.warning("Computed against SIMULATED expert annotations — demo only.")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Cohen's κ", f"{cal['kappa']:.2f}")
            c2.metric("Weighted κ", f"{cal['weighted_kappa']:.2f}")
            c3.metric("ICC(2,1)", f"{cal['icc_2_1']:.2f}")
            c4.metric("Bias (grader − expert)", f"{cal['mean_score_bias']:+.3f}")
            left, right = st.columns(2)
            dims = pd.DataFrame(cal.get("dimensions", []))
            if not dims.empty:
                fig = px.bar(dims, x="dimension", y="kappa", range_y=[0, 1],
                             color_discrete_sequence=[SERIES[0]],
                             labels={"kappa": "Cohen's κ", "dimension": ""},
                             title="Agreement by dimension", hover_data=["icc", "n", "status"])
                fig.add_hline(y=0.75, line_dash="dot", line_color=TEXT_SECONDARY,
                              annotation_text="good ≥ 0.75")
                left.plotly_chart(_style(fig), width="stretch")
            cm = cal.get("confusion", {})
            if cm:
                lab = [x.title() for x in cm["labels"]]
                fig = go.Figure(go.Heatmap(
                    z=cm["matrix"], x=lab, y=lab, colorscale=SEQUENTIAL_BLUE,
                    text=cm["matrix"], texttemplate="%{text}", xgap=2, ygap=2,
                    hovertemplate="Expert %{y} → Grader %{x}: %{z}<extra></extra>"))
                fig.update_layout(title="Expert (rows) × Grader (columns)")
                fig.update_yaxes(autorange="reversed")
                right.plotly_chart(_style(fig), width="stretch")
            for w in cal.get("warnings", []):
                st.markdown(f"⚠️ {w}")

    with tabs[4]:
        scans = load_reports(results_dir, "scan")
        if not scans:
            st.info("No contamination scans. Run `lbforge contaminate --train-data ...`.")
        else:
            s = scans[-1]
            rep = s["report"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Exact matches", rep["exact_matches"])
            c2.metric("N-gram flagged", f"{rep['ngram_overlap_pct']:.2f}%")
            c3.metric("High-similarity pairs", rep["high_similarity_pairs"])
            f = pd.DataFrame(s.get("findings", []))
            if not f.empty:
                f["flagged"] = f["reasons"].map(bool)
                fig = px.scatter(f, x="ngram_overlap", y="max_similarity", color="flagged",
                                 color_discrete_map={True: SERIES[1], False: SERIES[0]},
                                 hover_data=["sample_id"],
                                 labels={"ngram_overlap": "N-gram overlap",
                                         "max_similarity": "Max embedding similarity"},
                                 title=f"Contamination scan {rep['scan_id']}")
                fig.update_traces(marker={"size": 9, "line": {"width": 2, "color": "white"}})
                st.plotly_chart(_style(fig), width="stretch")
                st.dataframe(f[f["flagged"]], width="stretch")

    with tabs[5]:
        fig = px.line(runs, x="timestamp", y="overall_score", color="model_id", markers=True,
                      color_discrete_map=cmap, range_y=[0, 1], hover_data=["run_id", "grader"],
                      labels={"overall_score": "Overall score", "timestamp": "",
                              "model_id": "Model"},
                      title="Overall score across runs")
        fig.update_traces(line={"width": 2}, marker={"size": 8})
        st.plotly_chart(_style(fig), width="stretch")
        if runs["fingerprint"].nunique() > 1:
            st.warning("Runs used different eval sets (fingerprints differ) — scores are not "
                       "directly comparable.")
        st.dataframe(runs.drop(columns=["path", "label"]), width="stretch")

    with tabs[6]:
        task = st.selectbox("Task", sorted(res["task_name"].unique()))
        view = res[res["task_name"] == task].sort_values("overall_score")
        st.dataframe(view.drop(columns=["run_id"]), width="stretch")


if __name__ == "__main__":
    main()
