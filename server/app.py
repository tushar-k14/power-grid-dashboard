"""
Power Grid Anomaly Detection Dashboard
Uses UCI Household Electric Power Consumption dataset + IsolationForest
"""
import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, callback, ctx, dash_table, dcc, html
from sklearn.ensemble import IsolationForest
import plotly.graph_objects as go
import dash_bootstrap_components as dbc

# ── data + model ──────────────────────────────────────────────────────────────
# loaded once at startup; gunicorn --preload shares this across workers

DATA_FILE = os.environ.get("DATA_PATH", "household_power_consumption.txt")
FEATURES  = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity"]


def _load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    df = df.drop(columns=["Date", "Time"]).set_index("datetime")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.ffill()


def _fit_model(df: pd.DataFrame) -> pd.DataFrame:
    hourly = df[FEATURES].resample("h").mean().dropna()

    train_end = hourly.index[0] + pd.DateOffset(months=6)
    X_train   = hourly.loc[hourly.index < train_end, FEATURES].values
    X_all     = hourly[FEATURES].values

    iso = IsolationForest(
        contamination=0.02, random_state=42, n_estimators=100, n_jobs=-1
    )
    iso.fit(X_train)

    # negate so higher score = more anomalous
    hourly["anomaly_label"] = iso.predict(X_all)
    hourly["anomaly_score"]  = -iso.decision_function(X_all)
    return hourly


print("  Loading dataset…", file=sys.stderr)
try:
    _raw = _load_raw(DATA_FILE)
except FileNotFoundError:
    sys.exit(
        f"\nERROR: '{DATA_FILE}' not found.\n"
        "Place household_power_consumption.txt in the data/ folder (or set DATA_PATH).\n"
        "Download: https://archive.ics.uci.edu/dataset/235/"
        "individual+household+electric+power+consumption\n"
    )

print("  Training Isolation Forest…", file=sys.stderr)
DATA      = _fit_model(_raw)
THRESHOLD = float(np.percentile(DATA["anomaly_score"], 98))
DATE_MIN  = DATA.index.min().date()
DATE_MAX  = DATA.index.max().date()
_DEFAULT_START = (pd.Timestamp(DATE_MAX) - timedelta(days=30)).date()
print("  Ready!\n", file=sys.stderr)

# ── colour palette ────────────────────────────────────────────────────────────

C = dict(
    bg           = "#EFF4FF",
    card         = "#FFFFFF",
    blue         = "#1A56DB",
    blue_mid     = "#3B82F6",
    blue_light   = "#DBEAFE",
    blue_header  = "#1E3A8A",
    yellow       = "#FBBF24",
    yellow_dark  = "#D97706",
    yellow_pale  = "#FFFBEB",
    red          = "#EF4444",
    red_pale     = "#FEF2F2",
    green        = "#10B981",
    text         = "#1E293B",
    muted        = "#64748B",
    border       = "#CBD5E1",
    grid         = "#E2E8F0",
)

_FONT = '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'


def _base_layout(ytitle=None):
    """Return a fresh layout dict every call — avoids shared-reference mutations."""
    layout = {
        "plot_bgcolor":  C["card"],
        "paper_bgcolor": C["card"],
        "font":   {"family": _FONT, "color": C["text"], "size": 12},
        "margin": {"l": 12, "r": 16, "t": 18, "b": 12},
        "height": 295,
        "hovermode": "x unified",
        "xaxis": {
            "gridcolor": C["grid"], "gridwidth": 1,
            "showline": True, "linecolor": C["border"],
            "tickfont": {"size": 11}, "zeroline": False,
        },
        "yaxis": {
            "gridcolor": C["grid"], "gridwidth": 1,
            "showline": True, "linecolor": C["border"],
            "tickfont": {"size": 11}, "zeroline": False,
        },
        "legend": {
            "orientation": "h", "yanchor": "bottom", "y": 1.02,
            "xanchor": "right", "x": 1,
            "bgcolor": "rgba(255,255,255,0.88)",
            "bordercolor": C["border"], "borderwidth": 1,
            "font": {"size": 11},
        },
    }
    if ytitle:
        layout["yaxis"]["title"] = {"text": ytitle, "font": {"size": 11}}
    return layout


# ── ui helpers ────────────────────────────────────────────────────────────────

def _card(accent_color=None, extra=None):
    s = {
        "background"  : C["card"],
        "border"      : f'1px solid {C["border"]}',
        "borderRadius": "10px",
        "padding"     : "20px 22px",
        "boxShadow"   : "0 1px 4px rgba(0,0,0,0.06)",
    }
    if accent_color:
        s["borderTop"] = f"3px solid {accent_color}"
    if extra:
        s.update(extra)
    return s


def _metric_card(title, elem_id, icon, accent):
    return html.Div(style=_card(accent, {"flex": "1", "minWidth": "160px"}), children=[
        html.Div(style={
            "display": "flex", "alignItems": "center",
            "gap": "7px", "marginBottom": "10px",
        }, children=[
            html.Span(icon, style={"fontSize": "1.25rem", "lineHeight": "1"}),
            html.Span(title, style={
                "fontSize": "0.71rem", "fontWeight": "600",
                "textTransform": "uppercase", "letterSpacing": ".06em",
                "color": C["muted"],
            }),
        ]),
        html.Div(id=elem_id, children="—", style={
            "fontSize": "1.9rem", "fontWeight": "800",
            "color": accent, "lineHeight": "1",
        }),
    ])


def _section_head(title, sub=None):
    return html.Div(style={"marginBottom": "10px"}, children=[
        html.H3(title, style={
            "margin": "0 0 2px", "fontSize": "0.95rem",
            "fontWeight": "700", "color": C["text"],
        }),
        html.P(sub, style={
            "margin": "0", "fontSize": "0.77rem", "color": C["muted"],
        }) if sub else None,
    ])


def _quick_btn(label, btn_id):
    return html.Button(label, id=btn_id, n_clicks=0, className="quick-btn")


# ── app layout ────────────────────────────────────────────────────────────────

app = Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap",
    ],
    title="Power Grid Anomaly Monitor",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server  # gunicorn / Flask entry point

app.layout = html.Div(
    style={"background": C["bg"], "minHeight": "100vh", "fontFamily": _FONT},
    children=[

        # ── header ────────────────────────────────────────────────────────────
        html.Header(
            style={
                "background": f'linear-gradient(135deg, {C["blue"]} 0%, {C["blue_header"]} 100%)',
                "padding": "14px 0",
                "marginBottom": "24px",
            },
            children=[html.Div(
                style={
                    "maxWidth": "1360px", "margin": "0 auto", "padding": "0 24px",
                    "display": "flex", "justifyContent": "space-between", "alignItems": "center",
                },
                children=[
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "13px"},
                        children=[
                            html.Span("⚡", style={"fontSize": "1.75rem"}),
                            html.Div([
                                html.H1(
                                    "Power Grid Anomaly Monitor",
                                    style={
                                        "margin": "0", "fontSize": "1.25rem",
                                        "fontWeight": "800", "color": "#fff",
                                        "letterSpacing": "-.01em",
                                    },
                                ),
                                html.P(
                                    "Household Energy Surveillance · Isolation Forest",
                                    style={"margin": "0", "fontSize": "0.71rem",
                                           "color": "#93C5FD"},
                                ),
                            ]),
                        ],
                    ),
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "7px"},
                        children=[
                            html.Span("●", style={"color": C["green"], "fontSize": "0.65rem"}),
                            html.Span("Model active",
                                      style={"color": "#A7F3D0", "fontSize": "0.77rem",
                                             "fontWeight": "500"}),
                        ],
                    ),
                ],
            )],
        ),

        # ── main body ─────────────────────────────────────────────────────────
        html.Main(
            style={"maxWidth": "1360px", "margin": "0 auto", "padding": "0 24px 44px"},
            children=[

                # date controls
                html.Div(
                    style=_card(extra={
                        "marginBottom": "18px",
                        "display": "flex", "alignItems": "flex-end",
                        "gap": "28px", "flexWrap": "wrap",
                    }),
                    children=[
                        html.Div([
                            html.Label("Date range", className="ctrl-label"),
                            dcc.DatePickerRange(
                                id="date-picker",
                                min_date_allowed=DATE_MIN,
                                max_date_allowed=DATE_MAX,
                                start_date=_DEFAULT_START,
                                end_date=DATE_MAX,
                                display_format="MMM D, YYYY",
                                first_day_of_week=1,
                            ),
                        ]),
                        html.Div([
                            html.Label("Quick select", className="ctrl-label"),
                            html.Div(
                                style={"display": "flex", "gap": "6px"},
                                children=[
                                    _quick_btn("7 d",  "btn-7d"),
                                    _quick_btn("30 d", "btn-30d"),
                                    _quick_btn("90 d", "btn-90d"),
                                    _quick_btn("All",  "btn-all"),
                                ],
                            ),
                        ]),
                    ],
                ),

                # metric cards
                html.Div(
                    style={"display": "flex", "gap": "14px",
                           "marginBottom": "18px", "flexWrap": "wrap"},
                    children=[
                        _metric_card("Total Anomalies",        "m-total",  "🚨", C["red"]),
                        _metric_card("Worst Day",              "m-worst",  "📅", C["yellow_dark"]),
                        _metric_card("Avg Daily Consumption",  "m-avgkwh", "⚡", C["blue"]),
                        _metric_card("Anomaly Rate",           "m-rate",   "📊", C["blue_mid"]),
                    ],
                ),

                # power chart
                html.Div(
                    style=_card(extra={"marginBottom": "14px"}),
                    children=[
                        _section_head(
                            "Global Active Power (kW)",
                            "Hourly mean — red dots are detected anomalies",
                        ),
                        dcc.Graph(
                            id="chart-power",
                            config={"displayModeBar": False, "responsive": True},
                        ),
                    ],
                ),

                # anomaly score chart
                html.Div(
                    style=_card(extra={"marginBottom": "14px"}),
                    children=[
                        _section_head(
                            "Anomaly Score over Time",
                            "Higher value = further from normal. Dashed line = 98th-percentile threshold.",
                        ),
                        dcc.Graph(
                            id="chart-score",
                            config={"displayModeBar": False, "responsive": True},
                        ),
                    ],
                ),

                # top-20 table + export
                html.Div(
                    style=_card(),
                    children=[
                        html.Div(
                            style={
                                "display": "flex", "justifyContent": "space-between",
                                "alignItems": "flex-start", "marginBottom": "14px",
                            },
                            children=[
                                _section_head(
                                    "Top 20 Anomaly Events",
                                    "Most severe detections in the selected window, sorted by score",
                                ),
                                html.Button(
                                    "↓  Export CSV",
                                    id="btn-download",
                                    n_clicks=0,
                                    className="export-btn",
                                ),
                            ],
                        ),
                        dcc.Download(id="dl-csv"),
                        dash_table.DataTable(
                            id="tbl-events",
                            columns=[
                                {"name": "Timestamp",         "id": "ts"},
                                {"name": "Active Power (kW)", "id": "ap"},
                                {"name": "Anomaly Score",     "id": "sc"},
                                {"name": "Severity",          "id": "sv"},
                            ],
                            style_table={"overflowX": "auto"},
                            style_cell={
                                "fontFamily": _FONT,
                                "fontSize": "0.84rem",
                                "padding": "9px 14px",
                                "border": f'1px solid {C["border"]}',
                                "color": C["text"],
                                "textAlign": "left",
                            },
                            style_header={
                                "background": C["blue_light"],
                                "color": C["blue"],
                                "fontWeight": "700",
                                "fontSize": "0.71rem",
                                "textTransform": "uppercase",
                                "letterSpacing": ".06em",
                                "border": f'1px solid {C["border"]}',
                            },
                            style_data_conditional=[
                                {
                                    "if": {"filter_query": '{sv} = "High"'},
                                    "background": C["red_pale"],
                                    "color": "#991B1B",
                                    "fontWeight": "600",
                                },
                                {
                                    "if": {"filter_query": '{sv} = "Medium"'},
                                    "background": C["yellow_pale"],
                                    "color": "#78350F",
                                },
                                {
                                    "if": {"row_index": "odd"},
                                    "background": "#F8FAFC",
                                },
                            ],
                            sort_action="native",
                            page_size=20,
                        ),
                    ],
                ),

                # footer
                html.Footer(
                    style={"textAlign": "center", "padding": "26px 0 4px"},
                    children=[html.P(
                        style={"color": C["muted"], "fontSize": "0.72rem", "margin": "0"},
                        children=(
                            "Data: UCI ML Repository · Individual Household Electric Power Consumption"
                            "  ·  Model: IsolationForest (contamination=2 %, "
                            "trained on first 6 months)"
                        ),
                    )],
                ),
            ],
        ),
    ],
)


# ── callbacks ─────────────────────────────────────────────────────────────────

@callback(
    Output("date-picker", "start_date"),
    Output("date-picker", "end_date"),
    Input("btn-7d",  "n_clicks"),
    Input("btn-30d", "n_clicks"),
    Input("btn-90d", "n_clicks"),
    Input("btn-all", "n_clicks"),
    prevent_initial_call=True,
)
def _quick_range(*_):
    offsets = {"btn-7d": 7, "btn-30d": 30, "btn-90d": 90}
    if ctx.triggered_id == "btn-all":
        return DATE_MIN, DATE_MAX
    days = offsets.get(ctx.triggered_id, 30)
    return (pd.Timestamp(DATE_MAX) - timedelta(days=days)).date(), DATE_MAX


@callback(
    Output("chart-power",  "figure"),
    Output("chart-score",  "figure"),
    Output("m-total",      "children"),
    Output("m-worst",      "children"),
    Output("m-avgkwh",     "children"),
    Output("m-rate",       "children"),
    Output("tbl-events",   "data"),
    Input("date-picker", "start_date"),
    Input("date-picker", "end_date"),
)
def _refresh(start, end):
    _empty = go.Figure(layout=_base_layout())
    if not start or not end:
        return _empty, _empty, "—", "—", "—", "—", []

    dff  = DATA.loc[str(start):str(end)]
    if dff.empty:
        return _empty, _empty, "0", "—", "—", "0.00%", []

    anom = dff[dff["anomaly_label"] == -1]

    # power chart
    pfig = go.Figure(layout=_base_layout("Active Power (kW)"))
    pfig.add_trace(go.Scatter(
        x=dff.index, y=dff["Global_active_power"],
        mode="lines", name="Active power",
        line=dict(color=C["blue"], width=1.5),
        hovertemplate="%{x|%b %d, %H:%M}<br><b>%{y:.3f} kW</b><extra></extra>",
    ))
    if not anom.empty:
        pfig.add_trace(go.Scatter(
            x=anom.index, y=anom["Global_active_power"],
            mode="markers", name="Anomaly",
            marker=dict(color=C["red"], size=9, symbol="circle",
                        line=dict(color="#fff", width=1.5)),
            hovertemplate=(
                "<b>⚠ Anomaly</b><br>%{x|%b %d, %H:%M}<br>%{y:.3f} kW<extra></extra>"
            ),
        ))

    # score chart
    sfig = go.Figure(layout=_base_layout("Anomaly score"))
    sfig.add_trace(go.Scatter(
        x=dff.index, y=dff["anomaly_score"],
        mode="lines", name="Score",
        line=dict(color=C["yellow_dark"], width=1.3),
        fill="tozeroy", fillcolor="rgba(251,191,36,0.10)",
        hovertemplate="%{x|%b %d, %H:%M}<br>Score: <b>%{y:.4f}</b><extra></extra>",
    ))
    sfig.add_hline(
        y=THRESHOLD,
        line=dict(dash="dash", color=C["red"], width=1.8),
        annotation_text="Threshold (98th pct)",
        annotation_position="top right",
        annotation=dict(font=dict(color=C["red"], size=10)),
    )

    # metrics
    total   = len(anom)
    avg_kwh = dff["Global_active_power"].mean() * 24
    rate    = total / len(dff) * 100

    if not anom.empty:
        by_day = anom.groupby(anom.index.date)["anomaly_score"].sum()
        worst  = pd.Timestamp(by_day.idxmax()).strftime("%b %d, %Y")
    else:
        worst = "—"

    # table
    if not anom.empty:
        top = anom.nlargest(20, "anomaly_score").copy()
        q75 = anom["anomaly_score"].quantile(0.75)
        top["sv"] = np.where(top["anomaly_score"] >= q75, "High", "Medium")
        rows = [
            {
                "ts": r.Index.strftime("%Y-%m-%d %H:%M"),
                "ap": f"{r.Global_active_power:.3f}",
                "sc": f"{r.anomaly_score:.4f}",
                "sv": r.sv,
            }
            for r in top.itertuples()
        ]
    else:
        rows = []

    return (
        pfig, sfig,
        f"{total:,}",
        worst,
        f"{avg_kwh:.1f} kWh",
        f"{rate:.2f}%",
        rows,
    )


@callback(
    Output("dl-csv", "data"),
    Input("btn-download", "n_clicks"),
    State("date-picker", "start_date"),
    State("date-picker", "end_date"),
    prevent_initial_call=True,
)
def _export(_, start, end):
    dff  = DATA.loc[str(start):str(end)]
    anom = dff[dff["anomaly_label"] == -1].copy()
    if anom.empty:
        return dcc.send_string("No anomalies in the selected date range.\n",
                               "no_anomalies.txt")
    q75  = anom["anomaly_score"].quantile(0.75)
    anom["severity"] = np.where(anom["anomaly_score"] >= q75, "High", "Medium")
    out  = anom[FEATURES + ["anomaly_score", "severity"]].copy()
    out.index.name = "timestamp"
    return dcc.send_data_frame(
        out.reset_index().to_csv, "anomaly_events.csv", index=False
    )


if __name__ == "__main__":
    _debug = os.environ.get("DASH_DEBUG", "false").lower() == "true"
    _port  = int(os.environ.get("PORT", "8050"))
    app.run(debug=_debug, host="0.0.0.0", port=_port)
