"""Run with streamlit run app.py."""
import hashlib
import html
import importlib
import inspect
from pathlib import Path
from typing import Any, NamedTuple
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

import branding
import export
import forecasting

# After an update, the hosted app can keep an old version of a module in memory. Load it again if its file has changed.
for module in (branding, export, forecasting):
    if getattr(module, "LOADED", None) != Path(module.__file__).stat().st_mtime_ns:
        importlib.reload(module)

from branding import BANNER, STYLES, NAVY, BLUE
from export import eastern_time, new_session_id, workbook
from forecasting import (ALPHAS, ARIMA_MODELS, FAMILIES, FLEXIBILITIES, FORMULAS, LEVEL, MAX_SEASON, MODELS, NOTES, SEASON_ONLY,
                         SIMULATED, SMOOTHING, Settings, backtest,
                         best_alpha, binary_columns, combine, default_target, difference, fill_zeros, forecast,
                         forecast_range,
                         future_dates, missing_dates, prepare, scores, ses, simulate, smoothing_parameters,
                         suggest_season, tune_arima, tune_prophet)

ROOT = Path(__file__).parent
st.set_page_config(page_title="TimeSeriesPractice", page_icon="📈", layout="wide")
st.html(STYLES)
st.html(BANNER)
state = st.session_state
SES = "Simple exponential smoothing"
DEFAULT_METHODS = [*FAMILIES["Simple methods"], SES, "Holt-Winters", "ARIMA"]
AUTOMATIC, MANUAL = "Automatic", "Set them myself"
# The smallest and largest value, the step and the first value of each slider.
SLIDERS = {"α": (0.05, 1.0, 0.05, 0.4), "β": (0.0, 1.0, 0.05, 0.1), "φ": (0.8, 0.98, 0.02, 0.9), "γ": (0.0, 1.0, 0.05, 0.1)}
# The simple methods and simple exponential smoothing are computed by this app, so their cards link to the code too.
OWN_CODE = [*FAMILIES["Simple methods"], SES]
BOOK = "https://otexts.com/fpp3"
STATSMODELS = "https://www.statsmodels.org/stable/generated/statsmodels.tsa"
LINKS = {
    **{name: {"Explanation": f"{BOOK}/simple-methods.html"} for name in FAMILIES["Simple methods"]},
    SES: {"Explanation": f"{BOOK}/ses.html"},
    **{name: {"Documentation": f"{STATSMODELS}.holtwinters.ExponentialSmoothing.html", "Explanation": f"{BOOK}/{page}.html"}
       for name, page in {"Holt": "holt", "Holt with damped trend": "holt", "Holt-Winters": "holt-winters"}.items()},
    **{name: {"Documentation": f"{STATSMODELS}.arima.model.ARIMA.html", "Explanation": f"{BOOK}/{page}.html"}
       for name, page in {"AR": "AR", "MA": "MA", "ARMA": "non-seasonal-arima", "ARIMA": "non-seasonal-arima",
                          "SARIMA": "seasonal-arima", "SARIMAX": "regarima"}.items()},
    "Prophet": {"Documentation": "https://meta.github.io/prophet/docs/quick_start.html", "Explanation": f"{BOOK}/prophet.html"},
}
PALETTE = [BLUE, "#D57A00", "#008678", "#9345BC", "#B33F62", "#5F6B7A", "#7A4B14", "#2E9E2E"]
# The colors of the training, validation and test sets in the slides.
SETS = {"Training": "#8FCF9B", "Validation": "#FFD82B", "Final test": "#8C8C8C"}
RETAIL = "E-retailer sales (Lecture 3)"
EXAMPLES = {
    "Daily demand": ("daily_demand.csv", "365 simulated days of unit sales. Try SARIMAX with the planned promotion flag."),
    "Airline passengers": ("airline_passengers.csv", "The example from the lecture: monthly passengers in thousands, 1949 to 1960."),
    RETAIL: ("eretailer_sales.csv", "Weekly sales of 44 products over 100 weeks. Choose a product with the filter below."),
}
SIMULATION = "Simulated ARIMA series"
UPLOAD = "Upload CSV or Excel"
COMPARE, TEST = "4 · Compare methods", "5 · Final test"
STAGES = ["1 · Choose a series", "2 · Split the data", "3 · Analyze the series", COMPARE, TEST, "6 · Forecast the future"]
NO_SEASON, HAS_SEASON = "No season", "Repeats every m periods"
REPOSITORY = "https://github.com/ymac344/app-practice-ts/blob/main"
# Shown behind the question mark next to each dataset.
ABOUT = {
    "Daily demand": f"""**Daily demand**

Simulated daily unit sales in 2025 (365 days), with a rising trend, a weekly season and three-day promotions.

- **Columns:** `date`, `units`, `promotion` (1 on promotion days)
- **Source:** simulated for this course, not real sales. [How it was made]({REPOSITORY}/data/README.md#daily-demand)""",
    "Airline passengers": """**Airline passengers**

Monthly totals of international airline passengers, in thousands, from January 1949 to December 1960 (144 months). \
It has a clear trend and a yearly season. This is the example from the lecture.

- **Columns:** `month`, `passengers`
- **Source:** Box, Jenkins and Reinsel, *Time Series Analysis, Forecasting and Control*, series G. \
[Dataset page](https://search.r-project.org/R/refmans/datasets/html/AirPassengers.html)""",
    RETAIL: """**E-retailer sales (Lecture 3)**

Weekly sales of 44 products (SKUs) of an online retailer of tech gadgets, from October 2016 to September 2018. \
There are 4,400 rows, one per product and week, sorted by product and then by week. \
The app starts with product 25, the one plotted in the lecture. Choose another `sku`, or clear the filter to add up all the products.

- **Columns:** `week`, `sku`, `weekly_sales` (units), `feat_main_page` (whether the product was featured on the main page), \
`color`, `price`, `vendor`, `functionality` (product category), `weekly_revenue` (`weekly_sales` × `price`, added for this course)
- **Source:** [Demand Prediction in Retail: dataset page](https://demandprediction.github.io/dataset.html), raw dataset
- **Reference:** Cohen, M. C., Gras, P.-E., Pentecoste, A., & Zhang, R. (2022). [*Demand Prediction in Retail: A Practical \
Guide to Leverage Data and Predictive Analytics*](https://doi.org/10.1007/978-3-030-85855-1). Springer Series in Supply Chain Management 14.""",
    SIMULATION: f"""**Simulated ARIMA series**

Series of 100 periods drawn from the models on the lecture's ARIMA family slides: AR, MA, ARMA, ARIMA and SARIMA. \
You know the true model, so you can check whether the plots point to it.

- **Columns:** `week` or `month`, `sales`
- **Source:** simulated by this app, not real sales. [How they are made]({REPOSITORY}/README.md#simulated-arima-series)
- **The models:** [Hyndman and Athanasopoulos, chapter 9](https://otexts.com/fpp3/arima.html)""",
}
HELP = {
    "windows": """A window is a block of **h** consecutive periods that we forecast at once.

- **One window**, as in the lecture: train on the past, validate on the next h periods, and test on the last h.
- **More windows** give temporal cross-validation. The model is refitted before each window, using only past data. \
The comparison depends less on one unusual period, but the first training set is shorter.

The last window is always the final test. It isn't counted here.""",
    "horizon": """**h** is the number of periods in each validation window and in the final test.

All h periods are forecast from the same starting point, without seeing the actual values in between. \
This is why simple exponential smoothing gives a flat line.""",
    "season": """**m** is the number of periods until the pattern repeats.

The app suggests the usual season for the dates, if the training data has at least two full seasons:

- **7** for daily data (a week), **5** for weekdays only
- **24** for hourly data (a day)
- **52** for weekly data, **12** for monthly data and **4** for quarterly data (a year)

Otherwise it suggests **No season**. The plots in step 3 help you check. You can come back and change it.

It doesn't change the split. Seasonal naive, Holt-Winters, SARIMA, SARIMAX and Prophet use it, and so do the plots. \
Without a season, seasonal naive, Holt-Winters and SARIMA are not available.""",
    "scores": """The error of each period is **forecast − actual**.

Example: actual sales are 100, 110 and 120, and the forecast is 105 each time. The errors are 5, −5 and −15.

- **MAE** = (5 + 5 + 15) / 3 = 8.3, the average size of an error. The table is sorted by it.
- **RMSE** = √((25 + 25 + 225) / 3) = 9.6. It penalizes large errors more.
- **Bias** = (5 − 5 − 15) / 3 = −5. Negative means that we forecast too low on average.

With several validation windows, the errors of all periods are pooled, and each score is computed once.""",
    "models": """- **AR**: autoregressive, uses past values
- **MA**: moving average, uses past errors
- **ARMA**: AR and MA together
- **ARIMA**: ARMA after taking differences. The I stands for integrated: the differences are added back up
- **SARIMA**: ARIMA with a season (S)
- **SARIMAX**: SARIMA with features (X, for exogenous variables)

The number in parentheses is how many terms the model uses. AR(1) uses one past value, and MA(2) uses two past errors. \
φ (phi) is the weight of a past value, and θ (theta) is the weight of a past error. c is a constant.""",
    "criteria": """They compare models fitted to the same data. **Lower is better**, and the value itself has no meaning.

- **AIC**: Akaike information criterion. It rewards a good fit and penalizes every extra term.
- **AICc**: AIC with a correction for short series, where the penalty is higher.
- **BIC**: Bayesian information criterion. Its penalty is usually higher than that of AIC, so it prefers simpler models.

Use them only between models with the same d and D.""",
    "estimates": """- **c**: the constant
- **φ** (phi): weights of past values. φ1 is for one period ago
- **θ** (theta): weights of past errors
- **Φ** and **Θ** (capital phi and theta): the same, for past seasons
- **β** (beta): effect of a feature, in SARIMAX

In SARIMA(1,1,1)(1,0,0), the first numbers are p, d, q and the next ones are P, D, Q. m is the number of periods in a season.""",
    "alpha": """**α** (alpha) is between 0 and 1. It is the weight of the most recent observation.

A high α reacts quickly to changes. A low α averages over more of the past.""",
    "smoothing": """The weights of the most recent data. Values close to 1 react quickly, and values close to 0 change slowly.

- **α** (alpha): for the level
- **β** (beta): for the trend
- **γ** (gamma): for the season
- **φ** (phi): not a weight, but how much of the trend remains after each period. With φ = 0.9, 90% remains""",
    "MAE": "Mean absolute error: the average size of an error, in the units of the series.",
    "RMSE": "Root mean squared error: like MAE, but large errors count more. It is in the units of the series.",
    "Bias": "The average of forecast minus actual. Positive means that the forecasts are too high on average.",
    "auto_arima": """The app looks for the orders, using **only the training data**:

1. **D** (SARIMA, SARIMAX): one seasonal difference if the season is strong.
2. **d**: differences until a test (KPSS) no longer finds a changing average.
3. **p, q, P and Q**: fit several models and keep the one with the lowest **AICc**. \
Like AIC, it rewards a good fit and penalizes extra terms, with a higher penalty in short series.

AR, MA and ARMA use d = 0. The search follows the ideas of auto.arima, a well-known function in R: \
[Hyndman and Athanasopoulos, Section 9.7](https://otexts.com/fpp3/arima-r.html).""",
    "auto_prophet": """**Trend flexibility** sets how much the trend can change its slope. Too low, and it misses real changes. \
Too high, and it follows the noise.

The app hides up to three blocks of h periods at the end of the **training data**, forecasts each from the periods before it, \
and keeps the value with the lowest MAE. This is temporal cross-validation inside the training set. \
[Prophet documentation](https://meta.github.io/prophet/docs/diagnostics.html)""",
    "range": f"""If the method describes the series well, about {LEVEL * 10:.0f} of 10 actual values fall inside the range \
(an {LEVEL:.0%} prediction interval).

- **Simple methods and exponential smoothing:** from the size of the past one-period-ahead errors, and how these errors add up over time \
([formulas](https://otexts.com/fpp3/prediction-intervals.html)).
- **ARIMA family and SARIMAX:** from the variance of the errors that the model estimates.
- **Prophet:** simulated, with noise and possible changes of the trend ([details](https://meta.github.io/prophet/docs/uncertainty_intervals.html)).

**What it leaves out:** the method or its parameters may be wrong, the future may differ from the past, and planned feature values \
may change. Except for Prophet's trend, errors are assumed to follow a normal distribution, so rare large peaks are not covered well. \
The range can also go below zero.""",
    "all_tests": """Every method that you compared was refitted on the training and validation data, and then forecast the last h periods.

The method with the lowest validation error is not always the best one in the test. The errors of one short period depend on chance.""",
    "final": """The last h periods stay hidden while you compare methods.

The method that you choose is refitted on everything before the test, including the validation data. \
It then forecasts the last h periods, and the scores are computed in the same way as for validation.""",
}
SYMBOLS = {  # Below the formula of each method.
    "Simple methods": "y: observations. ŷ: forecasts. T: last period in the training set. h: periods ahead. "
                      "m: periods in a season. For more than one season ahead, the last season repeats.",
    "Exponential smoothing": "y: observations. ŷ: forecasts. h: periods ahead. m: periods in a season. "
                             "ℓ, b and s: level, trend and season, each updated every period by exponential smoothing. "
                             "α, β and γ: their weights on the most recent data. φ: how much of the trend remains each period.",
    "The ARIMA family": "y: observations. c: a constant. φ: weights of past values. θ: weights of past errors. e: errors. "
                        "SARIMA adds the same terms in steps of a season.",
    "Time series with features": "y: observations. x: features. β: effect of each feature. n: what the features do not explain.",
    "Additional models": "g: trend. s: season. h: holidays, which this app does not use. ε: error.",
}
ORDERS = {  # Label, largest value, and the text behind the question mark.
    "p": ("Past values (p)", 4, "How many past values the model uses. With p = 2, it uses the last two values."),
    "d": ("Differences (d)", 2, "How many times to replace the series by its changes from period to period. "
                           "d = 1 removes a trend. d = 0 keeps the series as it is."),
    "q": ("Past errors (q)", 4, "How many past errors the model uses. With q = 1, it uses the error of the last forecast."),
    "P": ("Seasonal past values (P)", 4, "Like p, but in steps of a season. With P = 1 and m = 7, it uses the value of 7 periods ago."),
    "D": ("Seasonal differences (D)", 2, "Like d, but against the same period in the last season. With D = 1 and m = 12, "
                                    "each value is replaced by its change from 12 periods ago."),
    "Q": ("Seasonal past errors (Q)", 4, "Like q, but in steps of a season. With Q = 1 and m = 7, it uses the error of 7 periods ago."),
}
# What the frequency codes of pandas mean: how often, the unit for longer steps, and the date of each period.
FREQUENCIES = {
    "min": ("every minute", "minutes", ""), "h": ("hourly", "hours", ""), "D": ("daily", "days", ""),
    "B": ("weekdays only, Monday to Friday", "weekdays", ""), "W": ("weekly", "weeks", ""),
    "MS": ("monthly", "months", "dated on the first day of the month"),
    "ME": ("monthly", "months", "dated on the last day of the month"),
    "QS": ("quarterly", "quarters", "dated on the first day of the quarter"),
    "QE": ("quarterly", "quarters", "dated on the last day of the quarter"),
    "YS": ("yearly", "years", "dated on the first day of the year"),
    "YE": ("yearly", "years", "dated on the last day of the year"),
}
UPLOAD_EXAMPLE = """date,product,sales,promo
2027-01-04,A,120,0
2027-01-04,B,80,0
2027-01-11,A,135,1
2027-01-11,B,84,0
"""


class Series(NamedTuple):
    source: str
    label: str
    data: pd.DataFrame
    date: Any
    target: Any
    filter_column: Any
    combined: bool
    changed: bool  # Rows were combined, or zeros were added.
    y: pd.Series


class Split(NamedTuple):
    folds: int
    horizon: int
    season: int | None  # None: no season


class Setup(NamedTuple):
    signature: tuple
    x: pd.DataFrame | None
    settings: dict


def frequency_help(code):
    """What a frequency code such as W-MON means, followed by the other common codes."""
    base, _, anchor = code.partition("-")
    unit = base.lstrip("0123456789")
    steps = base.removesuffix(unit)
    if unit in FREQUENCIES:
        often, plural, dated = FREQUENCIES[unit]
        meaning = f"every {steps} {plural}" if steps else often
        if unit == "W":
            days = {"MON": "Mondays", "TUE": "Tuesdays", "WED": "Wednesdays", "THU": "Thursdays", "FRI": "Fridays",
                    "SAT": "Saturdays", "SUN": "Sundays"}
            dated = f"dated on {days[anchor]}" if anchor in days else ""
        elif anchor:  # The month that the quarters or years are counted from.
            month = pd.Timestamp(f"2000-{anchor.title()}-01").month_name()
            dated += f", with years that {'start' if unit.endswith('S') else 'end'} in {month}"
        meaning += f", {dated}" if dated else ""
    else:
        meaning = "the spacing that the app found between your dates"
    return f"""How often the series has a value. The app finds it from the dates.

**{code}**: {meaning}.

Common codes:

- **D**: daily. **B**: weekdays only (business days). **h**: hourly
- **W-MON**: weekly, dated on Mondays. W-SUN is dated on Sundays, and so on
- **MS** and **ME**: monthly, dated on the first (start) or last (end) day
- **QS** and **QE**: quarterly. **YS** and **YE**: yearly
- A number in front means a longer step: 2W-MON is every two weeks

These are the codes of [pandas](https://pandas.pydata.org/docs/user_guide/timeseries.html#offset-aliases), a Python package."""


def training_data():
    return state.series.y.iloc[:-(state.split.folds + 1) * state.split.horizon]


def validation_table():
    return pd.DataFrame({name: scores(state.series.y, run) for name, run in state.runs.items()}).T.sort_values("MAE")


def chart(actual, predictions=None, band=None):
    fig = go.Figure()
    if band is not None:
        fig.add_scatter(x=band.index, y=band.High, name="High", mode="lines", line=dict(width=0), showlegend=False)
        fig.add_scatter(x=band.index, y=band.Low, name="Low", mode="lines", line=dict(width=0), showlegend=False,
                        fill="tonexty", fillcolor="rgba(0,62,255,0.15)")
        fig.add_scatter(x=[None], y=[None], name=f"{LEVEL:.0%} range", mode="markers",
                        marker=dict(symbol="square", size=12, color="rgba(0,62,255,0.25)"))
    fig.add_scatter(x=actual.index, y=actual, name="Observed", line=dict(color=NAVY, width=2))
    for name, series in (predictions or {}).items():
        i = list(MODELS).index(name)
        fig.add_scatter(x=series.index, y=series, name=name,
                        line=dict(color=PALETTE[i % len(PALETTE)], dash="dash" if i >= len(PALETTE) else "solid"))
    fig.update_layout(height=330, hovermode="x unified", margin=dict(l=5, r=5, t=5, b=5),
                      legend=dict(orientation="h", y=-0.22, traceorder="normal"), yaxis_title=str(target))
    st.plotly_chart(fig, width="stretch")


def show(fig, height=330, **layout):
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=25, b=5), **layout)
    st.plotly_chart(fig, width="stretch")


def split_chart(training, y, horizon, folds):
    """The three sets on the time axis. Only training values are drawn."""
    fig = go.Figure()
    fig.add_scatter(x=training.index, y=training, name="Observed", line=dict(color=NAVY, width=2))
    starts = [y.index[0], *(y.index[-(i + 1) * horizon] for i in range(folds, 0, -1)), y.index[-horizon], y.index[-1]]
    names = ["Training", *["Validation"] * folds, "Final test"]
    for i, name in enumerate(names):
        label = f"Validation {i}" if name == "Validation" and folds > 1 else name
        fig.add_vrect(x0=starts[i], x1=starts[i + 1], fillcolor=SETS[name], opacity=0.35, layer="below",
                      line=dict(color="white", width=1))
        # Narrow neighboring sets get labels at alternating heights.
        fig.add_annotation(x=starts[i] + (starts[i + 1] - starts[i]) / 2, y=1.0 if i % 2 == 0 else 1.09,
                           yref="paper", yanchor="bottom", text=label, showarrow=False)
    fig.update_layout(height=330, margin=dict(l=5, r=5, t=55, b=5), showlegend=False, yaxis_title=str(target))
    st.plotly_chart(fig, width="stretch")


def score_diagram(y, horizon, folds):
    """One row per fit: the periods that the model is fitted on, and the periods that it forecasts."""
    n = len(y)
    rows = [(f"Validation {i + 1}" if folds > 1 else "Validation", n - (folds + 1 - i) * horizon) for i in range(folds)]
    rows.append(("Final test", n - horizon))
    # Cut most of the training periods, so that the forecasts are wide enough to see.
    left = max(0, n - int((folds + 1) * horizon * 2.2))
    fig = go.Figure()
    for name, end in rows:
        kind = "Final test" if name == "Final test" else "Validation"
        fig.add_bar(y=[name], x=[end - left], base=left, orientation="h", marker_color=SETS["Training"],
                    text=f"Fit on periods 1–{end}", textposition="inside", insidetextanchor="middle",
                    textfont_color=NAVY, showlegend=False,
                    hovertemplate=f"Fit: {y.index[0]:%Y-%m-%d} to {y.index[end - 1]:%Y-%m-%d}<extra></extra>")
        fig.add_bar(y=[name], x=[horizon], base=end, orientation="h", marker_color=SETS[kind], showlegend=False,
                    hovertemplate=f"Forecast: {y.index[end]:%Y-%m-%d} to {y.index[end + horizon - 1]:%Y-%m-%d}<extra></extra>")
        fig.add_annotation(x=end + horizon, y=name, xanchor="left", showarrow=False, xshift=6,
                           text=f"Forecast {end + 1}–{end + horizon} → {'test' if kind == 'Final test' else 'validation'} errors")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[left, n + (n - left) * 0.45], visible=False)  # The labels give the periods.
    show(fig, height=50 + 42 * len(rows), barmode="stack", bargap=0.35)


def date_labels(index):
    """Dates as text, with the time only when it matters."""
    return index.strftime("%Y-%m-%d %H:%M" if (index != index.normalize()).any() else "%Y-%m-%d")


def score_example(y, prediction, horizon):
    """The scores of one method, computed step by step from its errors."""
    actual = y.loc[prediction.index]
    errors = prediction - actual
    n = len(errors)
    rows = pd.DataFrame({"Actual": actual, "Forecast": prediction, "Error": errors, "|Error|": errors.abs(),
                         "Error²": errors ** 2})
    if n > horizon:
        rows.insert(0, "Window", np.arange(n) // horizon + 1)
    rows.index = date_labels(rows.index)
    st.dataframe(rows.style.format("{:.2f}", subset=rows.columns.drop("Window", errors="ignore")), width="stretch", height=250)
    total = {"abs": errors.abs().sum(), "square": (errors ** 2).sum(), "sum": errors.sum()}
    result = scores(y, prediction)
    for column, formula in zip(st.columns([5, 6, 5]), [
        rf"\text{{MAE}} = \frac{{\sum |e|}}{{n}} = \frac{{{total['abs']:.2f}}}{{{n}}} = {result['MAE']:.2f}",
        rf"\text{{RMSE}} = \sqrt{{\frac{{\sum e^2}}{{n}}}} = \sqrt{{\frac{{{total['square']:.2f}}}{{{n}}}}} = {result['RMSE']:.2f}",
        rf"\text{{Bias}} = \frac{{\sum e}}{{n}} = \frac{{{total['sum']:.2f}}}{{{n}}} = {result['Bias']:.2f}",
    ]):
        column.latex(r"\footnotesize " + formula)  # Small, so that large numbers fit too.


def seasonal_chart(training, season, freq):
    """The same data folded by season, with one line per season."""
    index = training.index
    if (freq, season) in (("D", 7), ("B", 5)):
        position, labels = index.day_of_week, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][:season]
    elif freq[0] == "M" and season == 12:
        position, labels = index.month - 1, ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    else:
        position, labels = np.arange(len(index)) % season, [str(i + 1) for i in range(season)]
    position = np.asarray(position)
    group = np.cumsum(np.r_[0, np.diff(position) < 0])
    fig = go.Figure()
    last = max(group[-1], 1)
    for k in range(group[-1] + 1):
        part = training[group == k]
        fig.add_scatter(x=position[group == k], y=part, mode="lines", showlegend=False,
                        name=f"from {part.index[0]:%Y-%m-%d}",
                        line=dict(color=BLUE, width=1.2), opacity=0.15 + 0.6 * k / last)
    average = training.groupby(position).mean()
    fig.add_scatter(x=average.index, y=average, name="Average", line=dict(color="#D57A00", width=3))
    if season <= 31:
        fig.update_xaxes(tickvals=list(range(season)), ticktext=labels)
    show(fig, yaxis_title=str(target), xaxis_title="Period in the season", legend=dict(orientation="h", y=1.12))


def autocorrelation_chart(series, season, height=330):
    lags = min(max((season or 1) * 2, 12), len(series) // 2, 120)
    values = acf(series, nlags=lags)[1:]
    x = np.arange(1, len(values) + 1)
    colors = ["#D57A00" if season and lag % season == 0 else BLUE for lag in x]
    fig = go.Figure(go.Bar(x=x, y=values, marker_color=colors, name="Autocorrelation"))
    bound = 1.96 / np.sqrt(len(series))
    for level in (bound, -bound):
        fig.add_hline(y=level, line=dict(color=NAVY, dash="dash", width=1))
    show(fig, height=height, xaxis_title="Lag k", yaxis_title="Autocorrelation",
         yaxis_range=[min(-0.55, values.min() - 0.05), 1])


def decomposition_chart(training, season):
    parts = seasonal_decompose(training, model="additive", period=season)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    for row, (name, values) in enumerate({"Observed": training, "Trend and cycle": parts.trend, "Season": parts.seasonal,
                                          "Remainder": parts.resid}.items(), 1):
        fig.add_scatter(x=values.index, y=values, name=name, line=dict(color=NAVY if row == 1 else BLUE, width=1.5),
                        row=row, col=1)
        fig.update_yaxes(title_text=name, row=row, col=1)
    show(fig, height=560, showlegend=False)


# The same search on the same data gives the same answer, so keep the latest ones.
@st.cache_data(max_entries=100, show_spinner=False)
def tune(y, name, cfg, horizon, x=None):
    """Settings chosen on the training data, and the table of alternatives."""
    return tune_prophet(y, horizon, cfg) if name == "Prophet" else tune_arima(y, name, cfg, x)


def settings_for(name):
    """The settings of a method: the ones that the app found, or the student's own."""
    return state.tuned[name][0] if name in state.tuned else state.setup.settings[name]


def download(label, frame, filename):
    st.download_button(label, frame.to_csv(), filename, "text/csv", on_click="ignore")


def other_columns(index):
    """The other numeric columns of the series on these dates, without those that never change."""
    data, date = state.series.data, state.series.date
    columns = [c for c in data.select_dtypes(include="number") if c not in (date, state.series.target, state.series.filter_column)]
    frame = data[columns].set_axis(pd.DatetimeIndex(pd.to_datetime(data[date], utc=True)).tz_localize(None)).reindex(index)
    return frame.loc[:, frame.nunique() > 1]


def with_dates(frame):
    """The dates of a table as its first column."""
    return frame.rename_axis("Date").reset_index()


def future_table():
    """The future forecast, with the ends of its range if there is one."""
    table = state.future.to_frame()
    if state.future_range is not None:
        table[[f"Low ({LEVEL:.0%})", f"High ({LEVEL:.0%})"]] = state.future_range[["Low", "High"]]
    return table


def results_sheets():
    """The tables of the export: the session, the settings and the results so far."""
    y, (folds, horizon, season) = state.series.y, state.split
    dataset = state.series.label
    fields = lambda rows: pd.DataFrame(rows, columns=["Field", "Value"])
    sheets = {
        "Session": fields([("App", "TimeSeriesPractice"), ("Session ID", state.session_id),
                           ("Session started", state.session_started), ("Exported at", None), ("Dataset", dataset)]),
        "Split": fields([
            ("Forecast target", state.series.target), ("First date", y.index[0]), ("Last date", y.index[-1]),
            ("Frequency", y.index.freqstr), ("Periods", len(y)), ("Training periods", len(training_data())),
            ("Validation windows", folds), ("Periods per window and in the final test (h)", horizon),
            ("Periods in a season (m)", season or NO_SEASON)]),
    }
    methods = []
    for name, (cfg, automatic) in state.setup.signature[0]:
        if name not in state.runs:
            continue
        row = {"Method": name, "Settings": "No parameters", "Model": name}
        if name in state.tuned or name == SES and cfg.alpha is None or name in SMOOTHING and cfg.smoothing is None:
            row["Settings"] = "Automatic"
        elif automatic:
            row["Settings"] = "Default (no automatic settings found)"
        elif name == SES or name in SMOOTHING or name in ARIMA_MODELS or name == "Prophet":
            row["Settings"] = "Set by hand"
        if name in state.parameters:
            row["Parameters"] = ", ".join(f"{label} = {value:.3f}" for label, value in state.parameters[name].items())
        elif name in state.arima:
            found = state.arima[name]
            row |= {"Model": found["Model"], "Parameters": found["Estimates"], "AIC": found["AIC"], "BIC": found["BIC"]}
        elif name == "Prophet":
            row["Parameters"] = f"trend flexibility = {settings_for(name).flexibility:g}"
        if name == "SARIMAX":
            row["Features"] = ", ".join(map(str, state.setup.x.columns))
        methods.append(row)
    sheets["Methods"] = pd.DataFrame(methods)
    sheets["Validation scores"] = validation_table().rename_axis("Method").reset_index()
    validation = y.loc[next(iter(state.runs.values())).index]
    forecasts = with_dates(pd.DataFrame({"Observed": validation, **state.runs}))
    forecasts.insert(0, "Window", [i + 1 for i in range(folds) for _ in range(horizon)])
    sheets["Validation forecasts"] = forecasts
    if state.final is not None:
        test = state.final
        sheets["Final test scores"] = pd.DataFrame(
            [{"Method": name, "Chosen": "Yes" if name == test.name else "No", **scores(y, run)} for name, run in state.tests.items()]
        ).sort_values("MAE", kind="stable")
        actual = y.loc[test.index]
        sheets["Final test forecasts"] = with_dates(pd.DataFrame({"Observed": actual, test.name: test, "Error": test - actual}))
    if state.future is not None:
        future = future_table()
        if state.future.name == "SARIMAX" and state.plan is not None:
            future = future.join(state.plan)  # The feature values that the student planned.
        sheets["Future forecast"] = with_dates(future)
    return sheets


def export_button(place):
    """Download the results so far. The file is built only when the student clicks."""
    ready = bool(state.runs)
    sheets = results_sheets() if ready else {}

    def build():
        session = sheets["Session"].copy()
        session.loc[session.Field == "Exported at", "Value"] = eastern_time()
        return workbook({**sheets, "Session": session})

    place.download_button(
        "Export results", build if ready else b"", f"timeseriespractice-results-{state.session_id}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="export", on_click="ignore",
        icon=":material/download:", width="stretch", disabled=not ready,
        help=("An Excel file with your settings, scores and forecasts so far. " if ready else
              "Available after you compare methods in step 4. ")
        + f"Your session ID is {state.session_id}. Refreshing the page starts a new session and clears the results.")


def keep(widget, label, *args, key, default, **options):
    """A widget that remembers its value when the student moves to another stage."""
    if key not in state:
        state[key] = default
    state.page_keys.append(key)
    return widget(label, *args, key=key, persist_state="page", **options)


def page_values():
    return {key: state.get(key) for key in state.get("page_keys", [])}


def open_stage(i):
    """Complete the current stage and open the next one."""
    state.reached = max(state.reached, i)
    state.next_stage = STAGES[i]
    st.rerun()


def clear_results():
    state.runs, state.issues, state.parameters, state.arima, state.tuned = {}, [], {}, {}, {}
    state.final = state.future = state.future_range = state.plan = None
    state.tests = {}
    state.reached = min(state.reached, STAGES.index(COMPARE))


def read_series():
    """The controls of the first stage. Returns None until they give a valid series."""
    with st.container(key="datasets"):
        # The question marks line up with the options: STYLES gives both the same row height.
        options, information = st.columns([6, 1], gap="small")
        with options:
            source = keep(st.radio, "Data source", [*EXAMPLES, SIMULATION, UPLOAD], key="source", default="Daily demand",
                          label_visibility="collapsed")
        for i, (name, text) in enumerate(ABOUT.items()):
            with information.popover("", icon=":material/help:", type="tertiary", help=f"About {name}", key=f"about{i}"):
                st.markdown(text)
    dataset = source
    if source in EXAMPLES:
        filename, description = EXAMPLES[source]
        data = pd.read_csv(ROOT / "data" / filename)
        st.caption(description)
        st.download_button("Download example", data.to_csv(index=False), filename)
    elif source == SIMULATION:
        left, right = st.columns(2)
        with left:
            kind = keep(st.selectbox, "Model", list(SIMULATED), key="simulated_model", default="AR(1)", help=HELP["models"],
                        format_func=lambda k: f"{k}: {SIMULATED[k]}")
        with right:
            seed = keep(st.number_input, "Series number", 1, 1000, key="simulated_number", default=93,
                        help="Each number gives a different series from the same model. Number 93 shows the typical "
                             "patterns clearly. With other numbers, chance can hide them.")
        data = simulate(kind, seed)
        dataset = kind
        st.caption("100 periods from a model on the ARIMA family slides. Look at the autocorrelation, before and after "
                   "differencing. Which model would you choose?")
        st.download_button("Download example", data.to_csv(index=False), "simulated_series.csv")
    else:
        st.markdown("**Example of the columns**")
        st.code(UPLOAD_EXAMPLE, language=None)
        st.caption("You need a date column and a numeric column to forecast, with at least 16 dates. If dates are missing, "
                   "you can add zeros. `product` is optional: use it to filter the rows. `promo` is optional too: SARIMAX "
                   "can use it. You can use other column names: you choose the columns after the upload.")
        file = st.file_uploader("Your file", type=["csv", "xlsx"])
        if file and state.get("upload_id") != file.file_id:
            try:
                data = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
            except Exception as exc:
                st.error(f"Could not read the file. {exc}")
                return None
            state.upload, state.upload_id = (file.name, data), file.file_id
        if not state.get("upload"):
            return None
        # The uploader is empty after a visit to another stage, but the data is still here.
        name, data = state.upload
        st.markdown(f"Using **{name}**, with {len(data):,} rows.")
        dataset = state.upload_id
    if len(data.columns) < 2:
        st.error("Include a date and a numeric target.")
        return None

    columns = st.columns(4)
    with columns[0]:
        date = keep(st.selectbox, "Timestamp", list(data.columns), key=f"date {dataset}", default=data.columns[0])
    targets = [c for c in data if c != date]
    with columns[1]:
        target = keep(st.selectbox, "Forecast target", targets, key=f"target {dataset} {date}",
                      default=default_target(data, date))
    filter_column = None
    if filters := [c for c in targets if c != target]:
        with columns[2]:
            filter_column = keep(st.selectbox, "Filter by (optional)", filters, key=f"filter {dataset} {date} {target}",
                                 default="sku" if source == RETAIL and "sku" in filters else None,
                                 index=None, placeholder="No filter: use all rows",
                                 help="Keep only the rows with one value of a column, for example one product.")
    if filter_column is not None:
        values = data[filter_column].dropna().unique().tolist()
        if not values:
            st.error(f"{filter_column} has no values.")
            return None
        try:
            values.sort()
        except TypeError:  # Mixed types, such as numbers and text.
            values.sort(key=str)
        with columns[3]:
            value = keep(st.selectbox, f"Value of {filter_column}", values, key=f"value {dataset} {filter_column}",
                         default=25 if source == RETAIL and filter_column == "sku" else values[0])
        data = data[data[filter_column] == value]
    rows = len(data)
    first = data.head(10)  # Not the last rows: the final test stays hidden.
    st.markdown(f"**Preview: first {len(first)} of the {rows:,} rows"
                + (f" with {filter_column} = {value}**" if filter_column is not None else "**, without a filter"))
    preview = first.astype({c: int for c in first.select_dtypes("bool")})
    for column in preview.select_dtypes("datetime"):
        preview[column] = date_labels(pd.DatetimeIndex(preview[column]))
    st.dataframe(preview, hide_index=True, width="stretch")
    flags = binary_columns(data)
    try:
        data = combine(data, date, target)
        combined = len(data) < rows
        if combined:
            st.caption(f"**{rows:,} rows were combined into {len(data):,} dates.** For each date, {target} is the total. "
                       "Other numeric columns, which SARIMAX can use, are simple averages.")
        missing, weekdays = missing_dates(data[date])
        if len(missing):
            count = f"{len(missing):,} {'weekday' if weekdays else 'date'}{'s' * (len(missing) > 1)}"
            first = ", ".join(f"{day:%Y-%m-%d}" for day in missing[:3]) + (", …" if len(missing) > 3 else "")
            if not keep(st.checkbox, "Add zeros for missing dates", key=f"zeros {dataset}", default=False,
                        help="Use this if a missing date means no sales. If the sales were not recorded, zeros are "
                             "wrong: correct the file instead."):
                st.warning(f"The dates are not evenly spaced: {count} missing ({first}). "
                           "Add zeros, or correct the file, to continue.")
                return None
            data = fill_zeros(data, date, target, missing, flags)
            st.caption(f"**Added {count} with {target} = 0** ({first}). On these dates, columns with only 0 and 1 get 0, "
                       "and other numeric columns, such as a price, keep their previous value."
                       + (" Weekends are not added, because the data has none." if weekdays else ""))
        y = prepare(data, date, target)
    except (ValueError, TypeError) as exc:
        st.error(str(exc) + (f" These checks use only the rows with {filter_column} = {value}." if filter_column is not None else ""))
        return None
    name = state.upload[0] if source == UPLOAD else f"{source}, {kind}" if source == SIMULATION else source
    label = f"{name} · {target}" + (f" · {filter_column} = {value}" if filter_column is not None else "")
    series = Series(source, label, data, date, str(target), filter_column, combined, combined or len(missing) > 0, y)
    # Everything that later stages use. The other numeric columns matter for SARIMAX.
    identity = hashlib.sha256((repr((source, label, date, filter_column)) + data.to_csv()).encode()).hexdigest()[:16]
    return identity, series


def series_page():
    result = read_series()
    identity = result[0] if result else None
    if state.get("series_id") != identity:
        state.series_id, state.series = result or (None, None)
        state.split = state.setup = None
        clear_results()
        if state.reached:
            state.reached = 0
            st.rerun()
    if not result:
        return
    y = state.series.y
    st.markdown(f"**{len(y):,} periods**, from {' to '.join(date_labels(y.index[[0, -1]]))} (frequency {y.index.freqstr})",
                help=frequency_help(y.index.freqstr))
    if state.series.changed:  # Otherwise, the preview above already shows the series.
        st.markdown("**First rows of the series**")
        first_rows = state.series.data.head()
        st.dataframe(first_rows.assign(**{str(state.series.date): date_labels(pd.DatetimeIndex(first_rows[state.series.date]))}), hide_index=True, width="stretch")
    st.caption("The plots come after the split, and use only the training data.")
    if st.button("Continue to the split", type="primary"):
        open_stage(1)


def split_page():
    y, freq = state.series.y, state.series.y.index.freqstr
    left, middle, right = st.columns(3, gap="large")
    with left:
        folds = keep(st.slider, "Validation windows", 1, 5, key="folds", default=1, help=HELP["windows"])
    limit = min(365, (len(y) - 8) // (folds + 1))
    if limit < 1:
        st.error("The series is too short for this many validation windows.")
        return
    usual = {"M": 12, "Q": 4}.get(freq[0], 14)
    key = f"horizon {state.series_id}"
    if key in state:
        state[key] = min(state[key], limit)
    with middle:
        horizon = keep(st.number_input, "Periods per window (h)", 1, limit, key=key, default=min(usual, limit),
                       help=HELP["horizon"])
    training = y.iloc[:-(folds + 1) * horizon]
    suggested, reason = suggest_season(training)
    if state.series.source == SIMULATION and not suggested:
        reason = "The model behind this simulated series has no season."
    key = f"{state.series_id} {suggested}"
    with right:
        season = None
        if keep(st.radio, "Season", [NO_SEASON, HAS_SEASON], key=f"has season {key}", horizontal=True,
                default=HAS_SEASON if suggested else NO_SEASON, help=HELP["season"]) == HAS_SEASON:
            season = keep(st.number_input, "Periods in a season (m)", 2, MAX_SEASON, key=f"season {key}",
                          default=suggested or 4)
    st.caption(f"**Suggested: {f'm = {suggested}' if suggested else 'no season'}.** {reason}")
    split = Split(folds, horizon, season)
    if state.split != split:
        state.split = split
        clear_results()
        if state.reached >= STAGES.index(COMPARE):
            st.rerun()
    a, b, c, d = st.columns(4)
    a.metric("Training", f"{len(training):,}")
    b.metric("Validation", f"{folds} × {horizon}" if folds > 1 else horizon)
    c.metric("Final test", horizon)
    d.metric("Frequency", freq, help=frequency_help(freq))
    split_chart(training, y, horizon, folds)
    st.caption("The split follows time: train on the past, validate and test on later periods."
               + (" After each validation window, its data joins the training set." if folds > 1 else "")
               + " The final test stays hidden while you compare methods. Changing these settings clears the results.")
    if st.button("Continue to the analysis", type="primary"):
        open_stage(2)


def analysis_page():
    season, freq = state.split.season, state.series.y.index.freqstr
    training = training_data()
    time_tab, season_tab, correlation_tab, parts_tab, difference_tab = st.tabs(
        ["Time plot", "Seasonal plot", "Autocorrelation", "Decomposition", "Differencing"])
    with time_tab:
        fig = go.Figure()
        details = other_columns(training.index)
        hover = "".join(f"<br>{html.escape(str(c)).replace('%{', '{')}: %{{customdata[{i}]:,.6~g}}" for i, c in enumerate(details))
        fig.add_scatter(x=training.index, y=training, name="Observed", line=dict(color=NAVY, width=1.5),
                        customdata=details.to_numpy(), hovertemplate="<b>%{y:,.6~g}</b>" + hover)
        smooth = season or 4
        fig.add_scatter(x=training.index, y=training.rolling(smooth).mean(), name=f"Average of the last {smooth} periods",
                        line=dict(color="#D57A00", width=2.5))
        show(fig, yaxis_title=str(target), legend=dict(orientation="h", y=1.12), hovermode="x unified",
             xaxis_hoverformat="%Y-%m-%d", hoverlabel_namelength=-1)
        st.caption("The values in the order they were observed. Always start here. Do you see a trend, seasonality or cycles? "
                   "Seasonality has a fixed and known period. Cycles do not. "
                   + ("Averaging over a full season cancels the seasonality." if season else
                      "The average only smooths the line, so that a trend is easier to see. It doesn't assume a season."))
        if len(details.columns):
            st.caption(f"**Point at a period** to also see {', '.join(map(str, details.columns))}. The plot shows every other numeric "
                       "column that changes in the training data" + (", as an average of the rows of each date." if state.series.combined else ".")
                       + " Most time series methods don't see these columns. SARIMAX can use some of them.")
    with season_tab:
        if season:
            seasonal_chart(training, season, freq)
            st.caption("The values by period of the season, with a separate line for each season. Recent seasons are darker. "
                       "Lines with a similar shape suggest seasonality.")
        else:
            st.info("This plot draws one line per season, and step 2 is set to no season. To test a possible season, "
                    "enter its length in step 2, and check whether the lines have a similar shape.")
    with correlation_tab:
        autocorrelation_chart(training, season)
        st.caption("Can the past predict the future? The bar at lag k is the correlation between the values and the values "
                   "k periods before. Bars outside the dashed lines are significantly different from zero. "
                   + ("Orange bars compare each period with the same period in past seasons." if season else
                      "With a season, the bars would rise again at regular lags."))
        with st.expander("What does the pattern suggest?"):
            st.markdown("""
    | Autocorrelation | Model to try |
    |---|---|
    | The bars shrink gradually: the memory fades | AR |
    | The first q bars are high, and the rest are close to zero | MA(q) |
    | A high first bar, and then the bars shrink gradually | ARMA. It is hard to tell from AR by eye |
    | All the bars are high and shrink very slowly: a sign of a trend | ARIMA: take a difference first |
    | The bars rise again around lags m, 2m, … | SARIMA |
    """, help=HELP["models"])
            st.markdown("These are hints. Compare candidates by AIC and BIC, and by their errors on new data.",
                        help=HELP["criteria"])
    with parts_tab:
        if not season:
            st.info("The decomposition separates the trend, the season and the remainder, and step 2 is set to no season. "
                    "To test a possible season, enter its length in step 2.")
        elif len(training) < 2 * season:
            st.info("The decomposition needs at least two full seasons of training data.")
        else:
            decomposition_chart(training, season)
            st.latex(r"y_t = T_t + S_t + R_t")
            st.caption("Classical decomposition. T is the trend and the cycle together: the average over a full season, which can "
                       "go up and down. The season is the average of "
                       "what remains for each period of the season, and the rest is the remainder. Compare the scales. "
                       "The average needs data on both sides, so the trend is missing at the two ends.")
            st.markdown("**Reference:** Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd edition, "
                        "[Section 3.4, Classical decomposition](https://otexts.com/fpp3/classical-decomposition.html). "
                        "It gives the steps that the app follows (the additive version).  \n"
                        "**Software:** [seasonal_decompose](https://www.statsmodels.org/stable/generated/"
                        "statsmodels.tsa.seasonal.seasonal_decompose.html) in the Python package statsmodels.")

    with difference_tab:
        d_shown = keep(st.radio, "Differences (d)", [1, 2], key="differences", default=1, horizontal=True,
                       help=ORDERS["d"][2])
        changes = difference(training, d_shown)
        for column, title, series in zip(st.columns(2), ["Original series, y(t)", f"After {d_shown} difference{'s' * (d_shown > 1)}, y′(t)"],
                                         [training, changes]):
            with column:
                st.markdown(f"**{title}**")
                show(go.Figure(go.Scatter(x=series.index, y=series, line=dict(color=NAVY, width=1.5))), height=230)
                autocorrelation_chart(series, season, height=260)
        st.latex(r"y'_t = y_t - y_{t-1}" if d_shown == 1 else r"y''_t = y'_t - y'_{t-1}")
        st.caption("With a trend, there is no constant average, and all the bars are high and shrink very slowly. The changes "
                   "from period to period often do have a constant average, so AR, MA or ARMA can fit them. Often d = 1 is enough. "
                   "This tab only shows the data. Set d for the models in step 4.")
    if st.button("Continue to the methods", type="primary"):
        open_stage(3)


def code_link(name):
    """The lines of this app that compute a method."""
    lines, first = inspect.getsourcelines(forecast)
    offset = next(i for i, line in enumerate(lines) if f'name == "{name}":' in line)
    return f"{REPOSITORY}/forecasting.py#L{first + offset}"


def method_details(name):
    """When to use a method, its formula and the symbols."""
    if name in NOTES:
        st.markdown(NOTES[name])
    if name in FORMULAS:
        st.latex(r"\small " + FORMULAS[name])
    family = next(f for f, names in FAMILIES.items() if name in names)
    st.markdown(SYMBOLS[family])
    if name == "ARIMA":
        st.markdown("**Compared to exponential smoothing:** some ARIMA models are methods we already know. With c = 0, "
                    "ARIMA(0,1,0) is the naive method, and ARIMA(0,1,1) with θ1 = α − 1 is simple exponential smoothing.")


def alpha_settings(training):
    """The settings of simple exponential smoothing. Returns α, or None for the automatic value."""
    automatic, alpha = best_alpha(training), None
    if keep(st.radio, "Choose α", [AUTOMATIC, "Set it myself"], key="alpha_choice", default=AUTOMATIC,
            horizontal=True, help=HELP["alpha"]) == AUTOMATIC:
        st.caption(f"The app keeps the α with the smallest squared errors on the training data: {automatic:.2f}.")
    else:
        alpha = keep(st.slider, "α", 0.05, 1.0, step=0.05, key="alpha", default=0.4)
    shown = automatic if alpha is None else alpha
    series = state.series
    # The filter, such as sku = 20, or else the name of the dataset.
    marker = f" · {series.filter_column} = "
    chosen = (marker.removeprefix(" · ") + series.label.split(marker, 1)[1] if series.filter_column is not None
              else series.label.removesuffix(f" · {series.target}"))
    with st.expander("How does α change the errors and the weights?"):
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Error for each α: {chosen}**", help=HELP["RMSE"])
            st.caption("RMSE, one period ahead, training data.")
            errors = ses(training, ALPHAS)[1]
            fig = go.Figure(go.Scatter(x=ALPHAS, y=errors, line=dict(color=BLUE), name="RMSE"))
            fig.add_scatter(x=[shown], y=ses(training, [shown])[1], mode="markers",
                            marker=dict(color="#D57A00", size=12), name=f"α = {shown:.2f}")
            show(fig, height=280, xaxis_title="α", yaxis_title="RMSE", legend=dict(orientation="h", y=1.15))
        with right:
            st.markdown("**Weight of each past observation**")
            st.caption("The weights depend only on α, not on the series.")
            weights = {f"α = {v:.2f}": [v * (1 - v) ** j for j in range(6)]
                       for v in sorted({0.2, 0.4, 0.6, 0.8, shown})}
            rows = ["y(T)", *[f"y(T−{j})" for j in range(1, 6)]]
            st.dataframe(pd.DataFrame(weights, index=rows).style.format("{:.4f}"), width="stretch")
        st.caption(f"The smallest error is at α = {automatic:.2f}. With α = 1 we get the naive method. "
                   "With α close to 0, the forecast barely moves. A high best α means that recent values matter most.")
        st.caption("Choosing α is like hyperparameter tuning, for example of the tree depth. Each prediction uses only past "
                   "data, so this is close to temporal cross-validation, one step ahead. The first prediction is the first observation.")
    return alpha


def smoothing_settings(name):
    """The settings of the other smoothing methods. Returns their parameters, or None for the automatic values."""
    letters = [label[0] for label in SMOOTHING[name].values()]
    listed = f"{', '.join(letters[:-1])} and {letters[-1]}"
    if keep(st.radio, f"Choose {listed}", [AUTOMATIC, MANUAL], key=f"{name} choice", default=AUTOMATIC,
            horizontal=True, help=HELP["smoothing"]) == AUTOMATIC:
        st.caption(f"The app keeps the {listed} with the smallest squared errors on the training data. It shows them with the results.")
        return None
    return tuple(keep(column.slider, label, low, high, step=step, key=f"{name} {label}", default=value)
                 for column, label in zip(st.columns(len(letters)), SMOOTHING[name].values())
                 for low, high, step, value in [SLIDERS[label[0]]])


def arima_settings(name, season):
    """The orders that the method uses. Returns whether to search for them, the orders, and whether to include c."""
    letters = {"AR": "p", "MA": "q", "ARMA": "pq", "ARIMA": "pdq"}.get(name, "pdqPDQ" if season else "pdq")
    listed = ", ".join(letters[:-1]) + (" and " if len(letters) > 1 else "") + letters[-1]
    manual = "Set it myself" if len(letters) == 1 else MANUAL
    automatic = keep(st.radio, f"Choose {listed}", [AUTOMATIC, manual], key=f"{name} choice", default=AUTOMATIC,
                     horizontal=True, help=HELP["auto_arima"]) == AUTOMATIC
    orders = {"p": 1, "d": 1, "q": 1, "P": int(bool(season)), "D": 0, "Q": 0}
    if automatic:
        st.caption(f"The app chooses {listed} on the training data, by AICc.")
    else:
        for start in range(0, len(letters), 3):
            for column, letter in zip(st.columns(3), letters[start:start + 3]):
                label, largest, text = ORDERS[letter]
                # AR, MA and ARMA need at least one of each of their terms.
                orders[letter] = keep(column.number_input, label, int(name in ("AR", "MA", "ARMA")), largest,
                                      key=f"{name} {letter}", default=orders[letter], help=text)
    constant = keep(st.checkbox, "Include the constant c", key=f"{name} constant", default=True,
                    help="After one difference, c is the average change per period, so the forecast can follow a trend. "
                         "With two or more differences in total, the app leaves c out.")
    return automatic, {"order": tuple(orders[k] for k in "pdq"), "seasonal": tuple(orders[k] for k in "PDQ"), "constant": constant}


def prophet_settings():
    if keep(st.radio, "Choose the trend flexibility", [AUTOMATIC, "Set it myself"], key="Prophet choice",
            default=AUTOMATIC, horizontal=True, help=HELP["auto_prophet"]) == AUTOMATIC:
        st.caption("The app chooses it by forecasting later parts of the training data.")
        return True, {}
    return False, {"flexibility": keep(st.select_slider, "Trend flexibility", FLEXIBILITIES, key="flexibility", default=0.05)}


def feature_settings():
    """The features of SARIMAX, by date. Returns None if there are none."""
    data, date = state.series.data, state.series.date
    available = [c for c in data.select_dtypes(include="number")
                 if c not in (date, state.series.target, state.series.filter_column)]
    constant = [c for c in available if data[c].nunique() < 2]
    # Revenue is sales times price, so either one gives the other away.
    leaks = [c for c in available if {c, state.series.target} == {"weekly_sales", "weekly_revenue"}]
    available = [c for c in available if c not in leaks and c not in constant]
    suggested = {"Daily demand": "promotion", RETAIL: "feat_main_page"}.get(state.series.source)
    predictors = keep(st.multiselect, "Features", available, key=f"features {state.series_id}",
                      default=[suggested] if suggested in available else [])
    if constant:
        st.caption(f"Not in the list, because the value never changes in this series: {', '.join(map(str, constant))}.")
    if leaks:
        st.caption(f"{leaks[0]} is not in the list, because it is computed from the same sales that we want to predict (data leakage).")
    st.caption("Use only features whose future values are known when you forecast, such as a planned promotion."
               + (" Each date has the average of its rows." if state.series.combined else ""))
    if not predictors:
        st.info("SARIMAX needs a numeric column in addition to the date and target. Other methods can run without it.")
        return None
    x = data[predictors].copy()
    x.index = pd.DatetimeIndex(pd.to_datetime(data[date], utc=True)).tz_localize(None)
    return x.sort_index()


def method_card(name, training, season):
    """One method: select it, read about it, and set its parameters. Returns None if it is not selected."""
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            unavailable = name in SEASON_ONLY and not season
            if unavailable:
                selected = st.checkbox(f"**{name}**", value=False, disabled=True, key=f"unavailable {name}")
            else:
                selected = keep(st.checkbox, f"**{name}**", key=f"use {name}", default=name in DEFAULT_METHODS)
            with st.popover("How it works", type="tertiary", key=f"details {name}"):
                method_details(name)
            links = {**LINKS[name], **({"Code": code_link(name)} if name in OWN_CODE else {})}
            st.caption(" · ".join(f"[{label}]({url})" for label, url in links.items()), width="content")
        st.markdown(MODELS[name])
        if unavailable:
            st.caption("**Not available:** this method needs a season, and step 2 is set to no season.")
        if not selected:
            return None
        automatic, values, x = False, {}, None
        if name == SES:
            values = {"alpha": alpha_settings(training)}
        elif name in SMOOTHING:
            values = {"smoothing": smoothing_settings(name)}
        elif name in ARIMA_MODELS:
            if name == "SARIMAX":
                x = feature_settings()
            automatic, values = arima_settings(name, season)
        elif name == "Prophet":
            automatic, values = prophet_settings()
        elif name != "Seasonal naive":
            st.caption("No parameters to set.")
        if name in ("Seasonal naive", "Holt-Winters", "SARIMA", "SARIMAX", "Prophet"):
            st.caption(f"It uses the season from step 2, m = {season}." if season else
                       "It has no seasonal terms, because step 2 is set to no season.")
        return Settings(season=season or 1, **values), automatic, x


def compare_page():
    y = state.series.y
    folds, horizon, season = state.split
    training = training_data()
    st.caption("Select the methods to compare. The simple methods are also good benchmarks. "
               "Each method has its own settings. Changing them clears the results.")
    chosen, x = {}, None
    for family, names in FAMILIES.items():
        st.markdown(f"#### {family}", help=HELP["models"] if family == "The ARIMA family" else None)
        for name in names:
            if card := method_card(name, training, season):
                chosen[name] = card[:2]
                x = card[2] if name == "SARIMAX" else x
    selected = list(chosen)
    signature = (tuple(chosen.items()), None if x is None else x.to_csv())
    if state.setup is None or state.setup.signature != signature:
        changed = state.setup is not None
        state.setup = Setup(signature, x, {name: cfg for name, (cfg, _) in chosen.items()})
        clear_results()
        if changed:
            st.rerun()

    if st.button("Compare on validation data", type="primary", disabled=not selected):
        clear_results()
        for name, (cfg, automatic) in chosen.items():
            with st.spinner(f"Fitting {name}…"), warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
                # Routine: statsmodels only reports which values its search started from.
                warnings.filterwarnings("ignore", message=".*starting.*parameters|.*starting seasonal")
                try:
                    if automatic:
                        try:
                            state.tuned[name] = tune(training, name, cfg, horizon, x if name == "SARIMAX" else None)
                        except ValueError as exc:  # Continue with the default settings.
                            state.issues.append(f"No automatic settings for {name}, so the app used the default ones. {exc}")
                    state.runs[name] = backtest(y, horizon, folds, name, settings_for(name), x)
                    if name in FAMILIES["Exponential smoothing"]:
                        state.parameters[name] = smoothing_parameters(training, name, cfg)
                    if name in ARIMA_MODELS:
                        state.arima[name] = state.runs[name].attrs["arima"]
                except Exception as exc:
                    state.issues.append(f"{name} failed. {exc}")
                state.issues.extend(dict.fromkeys(f"{name} · {note.message}" for note in notes))
        st.rerun()

    for issue in state.issues:
        st.warning(issue)
    if not state.runs:
        return
    st.markdown("**Validation scores**", help=HELP["scores"])
    table = validation_table()
    st.dataframe(table.style.format("{:.2f}"), width="stretch",
                 column_config={"_index": st.column_config.Column("Method", width=240)})
    st.caption("Lower MAE means smaller typical absolute errors. RMSE penalizes large misses more. Positive bias means overforecasting.")
    simple = [name for name in table.index if name in FAMILIES["Simple methods"]]
    others = [name for name in table.index if name not in simple]
    if simple and others:
        st.markdown(f"**Benchmark:** the best simple method is {simple[0]}, with MAE {table.MAE[simple[0]]:.2f}. "
                    f"The best other method is {others[0]}, with MAE {table.MAE[others[0]]:.2f}.")
    if tuned := {name: state.tuned[name] for name in state.runs if name in state.tuned}:
        with st.expander("Automatic settings: what did the app choose?", expanded=True):
            st.markdown("  \n".join(
                f"**{name}:** trend flexibility {found.flexibility:g}" if name == "Prophet" else
                f"**{options.Model[0]}**" for name, (found, options) in tuned.items()))
            st.caption("Chosen on the training data only"
                       + (", before the first validation window. The same settings are used for every window" if folds > 1 else "")
                       + ". The final test and the forecast keep these settings and estimate the parameters again. "
                       "The best settings on the training data are not always the best on the validation data.")
            detail = keep(st.selectbox, "Show the alternatives for", list(tuned), key="tuned " + " ".join(tuned),
                          default=next(iter(tuned)), help=HELP["criteria"] + "\n\nProphet is compared by MAE instead.")
            options = tuned[detail][1]
            if detail == "Prophet":
                st.dataframe(options.style.format({"Trend flexibility": "{:g}", "MAE": "{:.2f}"}), hide_index=True)
                windows = options.attrs["windows"]
                st.caption(f"MAE when forecasting {windows} block{'s' * (windows > 1)} of {horizon} periods inside the training data.")
            else:
                st.dataframe(options.head(5).style.format({"AICc": "{:.1f}"}), hide_index=True)
                st.caption(f"The {min(5, len(options))} models with the lowest AICc, of the {len(options)} that the search kept. "
                           "It skips models that are close to being unstable. "
                           "All have the same d and D, so AICc can compare them. "
                           "A difference of less than about 2 is small, so the simpler model is also reasonable.")
    with st.expander("How are the scores computed?", expanded=True):
        score_diagram(y, horizon, folds)
        pooled = f"all {folds} × {horizon} = {folds * horizon}" if folds > 1 else f"the {horizon}"
        st.markdown(f"""
    1. **Fit** the method on the green periods. This estimates its parameters, such as α, φ and θ. Each row is a new fit.
    2. **Forecast** the next {horizon} periods from one starting point, without seeing their actual values.
    3. **Compare** with the actual values. The validation scores use {pooled} validation errors. \
    The test scores use the {horizon} test errors, only for the method that you choose in step 5.
    """)
        st.caption("The app does not report training scores. In exponential smoothing and ARIMA, the errors on the training data "
                   "are one period ahead, and they are used to estimate the parameters. They are usually smaller than "
                   f"errors up to {horizon} periods ahead, so the two are not comparable.")
        st.markdown("**Example with your data**")
        example_name = keep(st.selectbox, "Show the calculation for", list(table.index),
                            key="example " + " ".join(table.index), default=table.index[0])
        score_example(y, state.runs[example_name], horizon)
    validation = y.loc[next(iter(state.runs.values())).index]
    chart(validation, state.runs)
    comparison = pd.DataFrame({"Observed": validation, **state.runs})
    comparison.insert(0, "Window", [i + 1 for i in range(folds) for _ in range(horizon)])
    if state.parameters:
        with st.expander("Estimated smoothing parameters"):
            st.dataframe(pd.DataFrame(state.parameters).T.style.format("{:.3f}", na_rep=""), width="stretch",
                         column_config={"_index": st.column_config.Column("Method", width=240)})
            st.caption("Estimated on the training data. The software keeps the values with the smallest squared errors, "
                       "unless you set them yourself.")
    if state.arima:
        with st.expander("ARIMA models: AIC, BIC and estimates"):
            left, right = st.columns(2)
            left.markdown("**What are AIC and BIC?**", help=HELP["criteria"])
            right.markdown("**What do the symbols mean?**", help=HELP["estimates"])
            st.dataframe(pd.DataFrame(state.arima.values()).set_index("Model").sort_values("AIC").style.format(
                {"AIC": "{:.1f}", "BIC": "{:.1f}"}), width="stretch",
                column_config={"_index": st.column_config.Column("Model", width=240),
                               "Estimates": st.column_config.Column(width="large")})
            st.caption("Estimated on the training data. Lower AIC and BIC are better: both reward a good fit and penalize extra terms. "
                       "Use them only to compare models with the same d and D. Φ and Θ are the seasonal terms.")
    download("Download validation predictions", comparison, "validation.csv")
    if st.button("Continue to the final test", type="primary"):
        open_stage(4)


def test_page():
    y, horizon = state.series.y, state.split.horizon
    table = validation_table()
    chosen = keep(st.selectbox, "Method to take forward", list(table.index), key="chosen " + " ".join(table.index),
                  default=table.index[0], disabled=state.final is not None)
    if state.final is None:
        st.caption("Choose one method using the validation errors. It is refitted on the training and validation data, then tested once.")
        if st.button("Reveal final test", type="primary"):
            try:
                state.final = forecast(y.iloc[:-horizon], horizon, chosen, settings_for(chosen), state.setup.x)
            except Exception as exc:
                st.error(f"Final fit failed. {exc}")
                return
            state.tests, state.test_issues = {chosen: state.final}, []
            with st.spinner("Testing the other methods too…"):
                for name in table.index.drop(chosen):
                    try:
                        state.tests[name] = forecast(y.iloc[:-horizon], horizon, name, settings_for(name), state.setup.x)
                    except Exception as exc:
                        state.test_issues.append(f"{name} has no test scores. {exc}")
            st.rerun()
        return
    test = state.final
    metrics = scores(y, test)
    for col, (label, value) in zip(st.columns(3), metrics.items()):
        col.metric("Test " + label, f"{value:.2f}", help=HELP[label])
    st.caption(f"Validation MAE was {table.MAE[test.name]:.2f}. Is the test error similar? If not, examine the data: did something change?")
    chart(y.iloc[-horizon:], {test.name: test})
    st.markdown("**Test scores of all methods**", help=HELP["all_tests"])
    results = pd.DataFrame([{"Method": name, "Your choice": "✓" if name == test.name else "", "Validation MAE": table.MAE[name],
                             **{f"Test {label}": value for label, value in scores(y, run).items()}}
                            for name, run in state.tests.items()]).sort_values("Test MAE", kind="stable")
    st.dataframe(results.style.format("{:.2f}", subset=results.columns[2:]), hide_index=True, width="stretch",
                 column_config={"Method": st.column_config.Column(width=240)})
    for issue in state.test_issues:
        st.warning(issue)
    st.caption("These scores are for learning, not for choosing again, so your choice stays. If we chose the method by its test "
               "error, the test would no longer tell us how well the method predicts new data.")
    with st.expander("How are the test scores computed?"):
        st.markdown(f"{test.name} was refitted on periods 1–{len(y) - horizon}. It then forecast periods "
                    f"{len(y) - horizon + 1}–{len(y)}.")
        score_example(y, test, horizon)
    download("Download test results", pd.DataFrame({"Observed": y.loc[test.index], test.name: test,
             "Error": test - y.loc[test.index]}), "test.csv")
    if st.button("Continue to the forecast", type="primary"):
        open_stage(5)


def future_page():
    y, season, horizon = state.series.y, state.split.season, state.split.horizon
    x, method = state.setup.x, state.final.name
    cfg = settings_for(method)
    steps = keep(st.number_input, "Future periods", 1, 365, key=f"steps {state.series_id} {horizon}", default=horizon)
    st.caption(f"{method} will refit on all {len(y)} observations, including the final test.")
    scenario = None
    if method == "SARIMAX":
        st.markdown("**Future feature values**")
        example = state.series.source == "Daily demand"
        st.caption("Edit the promotion plan below. Zero means no promotion." if example else
                   "Enter or paste one row of known feature values per future date.")
        plan = pd.DataFrame(0.0 if example else float("nan"), index=future_dates(y, steps), columns=x.columns)
        # The table forgets its edits when the student leaves this stage, so start again from the last ones.
        if entered or state.get("plan_steps") != steps:
            state.plan_start = plan if state.plan is None else state.plan.reindex(plan.index).fillna(plan)
            state.plan_steps, state.plan_visit = steps, state.get("plan_visit", 0) + 1
        edited = st.data_editor(state.plan_start, disabled=["_index"], width="stretch", key=f"plan {state.plan_visit}")
        scenario = pd.concat([x, edited])
        if state.plan is None or not state.plan.equals(edited):
            if state.plan is not None and not state.plan.equals(edited.reindex(state.plan.index)):
                state.future = state.future_range = None
            state.plan = edited
    if st.button("Forecast future periods", type="primary"):
        try:
            state.future = forecast(y, steps, method, cfg, scenario)
        except Exception as exc:
            st.error(f"Forecast failed. {exc}")
            return
        try:
            state.future_range, state.range_issue = forecast_range(y, steps, method, cfg, scenario), None
        except Exception as exc:
            state.future_range, state.range_issue = None, str(exc)
        st.rerun()
    if state.future is not None and len(state.future) == steps:
        future = state.future
        band = state.future_range
        chart(y.tail(max(3 * (season or 4), steps)), {method: future}, band)
        if band is None:
            st.info(f"There is no range for this forecast. {state.range_issue}")
        else:
            st.markdown(f"**The shaded area is an {LEVEL:.0%} range.** If {method} describes the series well, about "
                        f"{LEVEL * 10:.0f} of 10 actual values will fall inside it.", help=HELP["range"])
            st.caption("The range does not cover everything: the method may be wrong, or the future may differ from the past."
                       + (" Here it goes below zero, because the method does not know that sales can't be negative."
                          if band.Low.min() < 0 <= y.min() else ""))
        st.dataframe(future_table().set_axis(date_labels(future.index)).style.format("{:.2f}"), width="stretch")
        download("Download forecast", future_table(), "forecast.csv")


for name, value in {"reached": 0, "series_id": None, "series": None, "split": None, "setup": None}.items():
    state.setdefault(name, value)
if "session_id" not in state:
    state.session_id, state.session_started = new_session_id(), eastern_time()
if "runs" not in state:
    clear_results()
if "next_stage" in state:
    state.stage = state.pop("next_stage")
elif state.get("visible", STAGES[0]) != state.get("stage", STAGES[0]) and page_values() != state.get("page_values"):
    # A last edit arrived together with the click on another stage. Apply the edit first.
    state.stage = state.visible
available = STAGES[:state.reached + 1]
if state.get("stage") not in available:
    state.stage = available[-1]

with st.sidebar:
    st.image(ROOT / "static/urochester-simon-white.svg", width=224)
    st.markdown("### Time Series Workflow", help="Complete each step to reveal the next one. ✓ means complete.")
    done = state.reached + (state.future is not None)
    stage = st.radio("Stages", available, key="stage", label_visibility="collapsed",
                     format_func=lambda name: name + (" ✓" if STAGES.index(name) < done else ""))
    summary = st.empty()
    export_place = st.empty()
    with st.expander("About the app", icon=":material/info:", key="app_about"):
        st.markdown("**TimeSeriesPractice**")
        st.caption("An interactive lab for exploring time series and comparing forecasting methods. "
                   "Its companion, [MLPractice](https://practice-ml.streamlit.app/), covers machine learning models.")
        st.markdown("**OMG411 · Supply Chain Analytics**")
        st.markdown("[University of Rochester](https://www.rochester.edu/)  \n[Simon Business School](https://simon.rochester.edu/)")
        st.markdown("**Instructor**  \n[Yaron Shaposhnik](https://yaronshap.github.io/)")
        st.markdown("**Licensing**")
        st.caption(f"TimeSeriesPractice is released under the [MIT License]({REPOSITORY}/LICENSE). The university logo and the "
                   f"[e-retailer sales dataset]({REPOSITORY}/data/README.md#e-retailer-sales-lecture-3) are excluded. "
                   "Third-party components retain their own licenses.")
        st.markdown(f"[Source code]({REPOSITORY.removesuffix('/blob/main')})")

entered = state.get("visible") != stage
state.visible, state.page_keys = stage, []
target = state.series.target if state.series else ""
st.header(stage, help=HELP["final"] if stage == TEST else None)
[series_page, split_page, analysis_page, compare_page, test_page, future_page][STAGES.index(stage)]()
state.page_values = page_values()

# After the page, so that it shows the latest choices.
if state.series:
    text = f"**Series:** {state.series.label}"
    if state.split:
        folds, horizon, season = state.split
        text += (f"  \n**Split:** {len(training_data())} training, {f'{folds} × ' if folds > 1 else ''}{horizon} validation, "
                 f"{horizon} test  \n**Season:** {f'm = {season}' if season else 'none'}")
    summary.caption(text, help=HELP["season"] if state.split else None)
export_button(export_place)
if entered:
    # Streamlit keeps the scroll position, so a new stage could open in the middle.
    st.html(f"""<script>/* {stage} */ document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0)</script>""",
            unsafe_allow_javascript=True)
