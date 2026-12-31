"""Single-series forecasts. Each origin receives only its training prefix."""
from dataclasses import dataclass, replace
from itertools import product
from statistics import NormalDist
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import kpss

LOADED = __import__("os").stat(__file__).st_mtime_ns  # app.py loads this module again when the file changes.

# Lecture 3 order.
FAMILIES = {
    "Simple methods": ["Mean", "Naive", "Seasonal naive", "Drift"],
    "Exponential smoothing": ["Simple exponential smoothing", "Holt", "Holt with damped trend", "Holt-Winters"],
    "The ARIMA family": ["AR", "MA", "ARMA", "ARIMA", "SARIMA"],
    "Time series with features": ["SARIMAX"],
    "Additional models": ["Prophet"],
}
ARIMA_MODELS = [*FAMILIES["The ARIMA family"], "SARIMAX"]

MODELS = {
    "Mean": "The average of all past values.",
    "Naive": "Repeats the last value.",
    "Seasonal naive": "Repeats the last value of the same season.",
    "Drift": "The last value plus the average change per period: a line through the first and last points.",
    "Simple exponential smoothing": "Averages past observations, with higher weights on more recent ones. The forecast is flat.",
    "Holt": "Adds a trend to exponential smoothing.",
    "Holt with damped trend": "Adds a trend that fades over time.",
    "Holt-Winters": "Adds a trend and a season.",
    "AR": "A linear regression on the last p values of the same series. After a jump, the series returns to its average little by little.",
    "MA": "Uses the last q errors. A surprise affects the next q periods, and then it is gone.",
    "ARMA": "Past values and past errors together. A surprise has an extra effect in the next period, and then fades little by little.",
    "ARIMA": "ARMA on the changes: takes d differences to remove the trend, predicts them, and then adds them back up.",
    "SARIMA": "Adds seasonality to ARIMA: also uses the values of the same season in the past.",
    "SARIMAX": "A regression on features, such as a promotion. SARIMA models what is left. The forecast needs the future values of the features.",
    "Prophet": "Decomposes the series into a trend, seasonality and holidays. This app fits the trend and one season, without holidays.",
}

NOTES = {
    "Mean": "**Strength:** stable, the noise cancels out. **Limitation:** slow to react; ignores trend and seasonality.",
    "Naive": "**Strength:** reacts right away. **Limitation:** follows the noise; ignores trend and seasonality.",
    "Seasonal naive": "**Strength:** captures seasonality. **Limitation:** ignores the trend; repeats an unusual season.",
    "Drift": "**Strength:** captures a trend. **Limitation:** uses only two points; ignores seasonality.",
    "AR": "**Use when** high and low periods come in runs, and there is no trend or season.",
    "MA": "**Use when** one-time events have a short effect, and there is no trend or season.",
    "ARMA": "**Use when** AR or MA alone needs many terms, and there is no trend or season.",
    "ARIMA": "**Use when** sales grow or decline over time, without a season.",
    "SARIMA": "**Use when** the season has a known length, and there are several full seasons of data.",
}

FORMULAS = {
    "Mean": r"\hat{y}_{T+h} = \frac{y_1 + \cdots + y_T}{T}",
    "Naive": r"\hat{y}_{T+h} = y_T",
    "Seasonal naive": r"\hat{y}_{T+h} = y_{T+h-m} \quad (h \le m)",
    "Drift": r"\hat{y}_{T+h} = y_T + h\,\frac{y_T - y_1}{T-1}",
    "Simple exponential smoothing": r"\hat{y}_{t+1} = \alpha\, y_t + (1-\alpha)\,\hat{y}_t",
    "Holt": r"\hat{y}_{t+h} = \ell_t + h\, b_t",
    "Holt with damped trend": r"\hat{y}_{t+h} = \ell_t + (\phi + \phi^2 + \cdots + \phi^h)\, b_t, \quad 0 < \phi < 1",
    "Holt-Winters": r"\hat{y}_{t+h} = \ell_t + h\, b_t + s_{t+h-m} \quad (h \le m)",
    "AR": r"y_t = c + \phi_1 y_{t-1} + \cdots + \phi_p y_{t-p} + e_t",
    "MA": r"y_t = c + \theta_1 e_{t-1} + \cdots + \theta_q e_{t-q} + e_t",
    "ARMA": r"y_t = c + \phi_1 y_{t-1} + \cdots + \phi_p y_{t-p} + \theta_1 e_{t-1} + \cdots + \theta_q e_{t-q} + e_t",
    "ARIMA": r"y'_t = c + \phi_1 y'_{t-1} + \cdots + \phi_p y'_{t-p} + \theta_1 e_{t-1} + \cdots + \theta_q e_{t-q} + e_t, "
             r"\quad y'_t = y_t - y_{t-1} \text{ for } d=1",
    "SARIMAX": r"y_t = \underbrace{\beta_1 x_{1,t} + \cdots + \beta_k x_{k,t}}_{\text{features}} + \underbrace{n_t}_{\text{SARIMA}}",
    "Prophet": r"y(t) = g(t) + s(t) + h(t) + \varepsilon_t",
}

# Working methods that Lecture 3 does not cover. The app does not offer them.
HIDDEN_MODELS = {
    "Moving average": "Use the mean of the most recent window as a level forecast.",
    "Ridge regression": "Learn a regularized linear combination of recent observations.",
    "Random forest": "Average decision trees trained on past demand.",
    "Gradient boosting": "Fit successive trees to correct errors in lag-based predictions.",
}

SEASON_ONLY = ("Seasonal naive", "Holt-Winters", "SARIMA")  # Without a season, these are other methods.
ALPHAS = np.arange(1, 101) / 100
LEVEL = 0.8  # The probability of the range around the forecast.
FLEXIBILITIES = (0.001, 0.01, 0.05, 0.1, 0.5)
LONG_SEASON = 24  # Longer seasons, such as 52 weeks, make SARIMA slow, so the search tries fewer seasonal terms.
MAX_LAGS = 120  # The longest seasonal memory that SARIMA can fit in reasonable time.


# The parameters of the smoothing methods that statsmodels fits, and their names in the lecture.
SMOOTHING = {
    "Holt": {"smoothing_level": "α (level)", "smoothing_trend": "β (trend)"},
    "Holt with damped trend": {"smoothing_level": "α (level)", "smoothing_trend": "β (trend)", "damping_trend": "φ (damping)"},
    "Holt-Winters": {"smoothing_level": "α (level)", "smoothing_trend": "β (trend)", "smoothing_seasonal": "γ (season)"},
}


@dataclass(frozen=True)
class Settings:
    season: int = 7  # 1: no season
    window: int = 7
    order: tuple = (1, 1, 1)
    seasonal: tuple = (1, 0, 0)
    constant: bool = True  # c in the ARIMA equations
    flexibility: float = 0.05
    alpha: float | None = None  # None: keep the value with the smallest squared errors
    smoothing: tuple | None = None  # The same for the other smoothing methods, in the order of SMOOTHING


def parse(frame, date, target):
    """Dates and target values, checked."""
    if date == target or pd.api.types.is_numeric_dtype(frame[date]):
        raise ValueError("Choose a calendar date column and a separate numeric target.")
    index = pd.DatetimeIndex(pd.to_datetime(frame[date], errors="coerce", utc=True)).tz_localize(None)
    values = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    if index.hasnans or not np.isfinite(values).all():
        raise ValueError("Correct missing or invalid dates and target values before fitting.")
    return index, values


def default_target(frame, date):
    """The first numeric column that does not look like an identifier, such as a product number."""
    numeric = [c for c in frame.select_dtypes(include="number") if c != date]
    if frame[date].duplicated().any():
        most = frame[date].value_counts().max()
        for c in numeric:
            # An identifier never repeats within a date, and the same values come back on every date.
            if frame.duplicated([date, c]).any() or frame[c].nunique() > most:
                return c
    return numeric[0] if numeric else next(c for c in frame if c != date)


def combine(frame, date, target):
    """One row per date: the target is added up, and the other numeric columns are averaged."""
    index, values = parse(frame, date, target)
    others = frame.select_dtypes(include=["number", "bool"]).drop(columns=[date, target], errors="ignore")
    groups = others.astype(float).set_axis(index).groupby(level=0)
    result = groups.mean()
    result.insert(0, target, pd.Series(values, index=index).groupby(level=0).sum())
    return result.rename_axis(date).reset_index()


def infer_frequency(index):
    if len(index) < 3:
        return None
    with pd.option_context("future.infer_freq_returns_offset", True):
        return pd.infer_freq(index)


# The usual season of each frequency: its length in periods, and how to say it.
USUAL_SEASONS = {
    **dict.fromkeys(["MS", "ME", "BMS", "BME", "WOM"], (12, "year", "Monthly data")),
    **dict.fromkeys(["QS", "QE", "BQS", "BQE"], (4, "year", "Quarterly data")),
    "W": (52, "year", "Weekly data"), "D": (7, "week", "Daily data"), "B": (5, "week", "Data for weekdays only"),
    "h": (24, "day", "Hourly data"), "min": (1440, "day", "Data by the minute"),
}
MAX_SEASON = 365


def suggest_season(training):
    """The season to start with, or None for no season, and the reason. It looks only at the training data."""
    base = training.index.freqstr.partition("-")[0]
    unit = base.lstrip("0123456789")
    steps = int(base.removesuffix(unit) or 1)
    length, cycle, data = USUAL_SEASONS.get(unit, (1, "", ""))
    season = length // steps
    if season < 2 or length % steps:
        return None, "Data with this frequency has no usual season."
    if season > MAX_SEASON:
        return None, f"A season of one {cycle} would have {season:,} periods, which is too long for these methods."
    if len(training) < 2 * season:
        return None, (f"{data} often repeats every {cycle}, but a season of one {cycle} needs at least two full {cycle}s of "
                      f"training data ({2 * season} periods). Here there are {len(training)}.")
    return season, f"{data} often repeats every {cycle}, and the training data has at least two full {cycle}s."


def missing_dates(index):
    """Dates that an evenly spaced series would have between the first and the last one, and whether it skips weekends."""
    index = pd.DatetimeIndex(index).unique().sort_values()
    if len(index) < 3 or infer_frequency(index):
        return index[:0], False
    daily = (index == index.normalize()).all()
    months = np.gcd.reduce(np.diff(index.year * 12 + index.month))
    weekdays = False
    if daily and (index.day == 1).all():
        step = pd.offsets.MonthBegin(int(months))
    elif daily and index.is_month_end.all():
        step = pd.offsets.MonthEnd(int(months))
    else:
        # The largest step that reaches every date.
        gap = pd.Timedelta(int(np.gcd.reduce(np.diff(index.as_unit("ns").asi8))), unit="ns")
        # No weekend dates at all: the business is closed on weekends, so they are not missing.
        weekdays = bool(daily and gap == pd.Timedelta(days=1) and (index.day_of_week < 5).all())
        if (index[-1] - index[0]) / gap > 20_000:
            raise ValueError("The dates are too irregular to fill. Aggregate them into days, weeks or months first.")
        step = pd.offsets.BDay() if weekdays else gap
    return pd.date_range(index[0], index[-1], freq=step).difference(index), weekdays


def binary_columns(frame):
    """Columns with only 0 and 1, such as a promotion flag."""
    numeric = frame.select_dtypes(include=["number", "bool"])
    return [c for c in numeric if numeric[c].dropna().isin([0, 1]).all()]


def fill_zeros(frame, date, target, missing, flags):
    """Add the missing dates with a target of zero. Flags become 0, and other columns keep their previous value."""
    filled = frame.set_index(date)
    filled = filled.reindex(filled.index.union(missing))
    added = filled.index.isin(missing)
    others = [c for c in filled if c != target]
    zeros = [target, *(c for c in others if c in flags)]
    filled.loc[added, zeros] = 0.0
    previous = filled.ffill()
    for c in others:
        if c not in flags:
            filled.loc[added, c] = previous.loc[added, c]
    return filled.rename_axis(date).reset_index()


def prepare(frame, date, target):
    index, values = parse(frame, date, target)
    if index.has_duplicates:
        raise ValueError("Use one row per timestamp. Filter to one series or aggregate duplicates.")
    series = pd.Series(values, index=index, name="actual").sort_index()
    if len(series) < 16:
        raise ValueError("Provide at least 16 observations.")
    freq = infer_frequency(series.index)
    if not freq:
        raise ValueError("Dates must be evenly spaced. Check for missing periods or mixed frequencies.")
    return series.asfreq(freq).rename_axis("date")


def future_dates(y, n):
    return pd.date_range(y.index[-1], periods=n + 1, freq=y.index.freq, name="date")[1:]


def prophet_fit(y, dates, cfg, level=None):
    """The forecast, or the lower and upper end of the range if a level is given."""
    from prophet import Prophet

    model = Prophet(yearly_seasonality=False, weekly_seasonality=False,
                    daily_seasonality=False, uncertainty_samples=2000 if level else 0, interval_width=level or 0.8,
                    changepoint_prior_scale=cfg.flexibility)
    # A Fourier cycle in observation steps also works for business days and months.
    def design(index, start):
        frame = pd.DataFrame({"ds": index})
        phase = 2 * np.pi * np.arange(start, start + len(index)) / cfg.season
        for k in range(1, min(3, cfg.season // 2) + 1):
            frame[f"cos{k}"] = np.cos(k * phase)
            if 2 * k != cfg.season:
                frame[f"sin{k}"] = np.sin(k * phase)
        return frame

    train = design(y.index, 0)
    for column in train.columns[1:]:
        model.add_regressor(column, standardize=False)
    model.fit(train.assign(y=y.values))
    if level:
        # Prophet simulates the range with numpy's global generator. A fixed seed gives everyone the same range.
        previous = np.random.get_state()
        np.random.seed(411)
        try:
            return model.predict(design(dates, len(y)))[["yhat_lower", "yhat_upper"]].values.T
        finally:
            np.random.set_state(previous)
    return model.predict(design(dates, len(y)))["yhat"].values


def recursive(y, n, name, window):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    models = {"Ridge regression": Ridge(), "Random forest": RandomForestRegressor(random_state=411),
              "Gradient boosting": GradientBoostingRegressor(random_state=411)}
    rows = np.lib.stride_tricks.sliding_window_view(y.values, window + 1)
    model = models[name].fit(rows[:, :-1], rows[:, -1])
    history = y.tolist()
    for _ in range(n):
        history.append(model.predict([history[-window:]])[0])
    return history[-n:]


def ses(y, alphas):
    """Next forecast and one-step RMSE for each alpha, starting from the first observation."""
    alphas = np.asarray(alphas, dtype=float)
    values = np.asarray(y, dtype=float)
    prediction = np.full(len(alphas), values[0])
    squared = np.zeros(len(alphas))
    for i, value in enumerate(values):
        if i:  # The first forecast is the starting value, so it has no error to count.
            squared += (value - prediction) ** 2
        prediction = alphas * value + (1 - alphas) * prediction
    return prediction, np.sqrt(squared / max(len(values) - 1, 1))


def best_alpha(y):
    return float(ALPHAS[np.argmin(ses(y, ALPHAS)[1])])


def smoothing_fit(y, name, cfg):
    """Fit by least squares. Parameters that the student sets stay fixed, and only the starting values are estimated."""
    season = cfg.season
    fixed = {} if cfg.smoothing is None else dict(zip(SMOOTHING[name], cfg.smoothing, strict=True))
    return ExponentialSmoothing(y, trend="add", damped_trend=name == "Holt with damped trend",
                                seasonal="add" if name == "Holt-Winters" else None,
                                seasonal_periods=season if name == "Holt-Winters" else None).fit(**fixed)


def smoothing_parameters(y, name, cfg):
    """Smoothing parameters in the lecture's notation."""
    if name == "Simple exponential smoothing":
        return {"α (level)": cfg.alpha if cfg.alpha is not None else best_alpha(y)}
    params = smoothing_fit(y, name, cfg).params
    return {label: params[key] for key, label in SMOOTHING[name].items()}


def arimax_inputs(x, history, dates):
    if x is None or x.empty:
        raise ValueError("Select at least one predictor known in advance.")
    aligned = x.reindex(history.append(dates)).astype(float)
    if not np.isfinite(aligned.values).all():
        raise ValueError("Provide a finite numeric value for each predictor on every training and forecast date.")
    train = aligned.iloc[:len(history)]
    if (train.nunique() < 2).any():
        raise ValueError("Each predictor must vary in the training window.")
    return train, aligned.iloc[len(history):]


def arima_orders(name, cfg):
    """Regular and seasonal orders. The simpler members of the family set some of them to zero."""
    p, d, q = cfg.order
    if name in ("AR", "ARMA") and not p:
        raise ValueError("Set p to at least 1.")
    if name in ("MA", "ARMA") and not q:
        raise ValueError("Set q to at least 1.")
    if name == "SARIMA" and not any(cfg.seasonal):
        raise ValueError("Choose a seasonal term or use ARIMA.")
    order = {"AR": (p, 0, 0), "MA": (0, 0, q), "ARMA": (p, 0, q)}.get(name, (p, d, q))
    seasonal = cfg.seasonal if name in ("SARIMA", "SARIMAX") else (0, 0, 0)
    return order, seasonal


def arima_label(name, cfg):
    (p, d, q), seasonal = arima_orders(name, cfg)
    inside = {"AR": f"{p}", "MA": f"{q}", "ARMA": f"{p},{q}"}.get(name, f"{p},{d},{q}")
    return f"{name}({inside})" + ("({},{},{})".format(*seasonal) + f", m={cfg.season}" if any(seasonal) else "")


def arima_fit(y, name, cfg, train_x=None):
    order, seasonal = arima_orders(name, cfg)
    s = cfg.season
    if any(seasonal):
        ar, diff, ma = seasonal
        if len(y) < 2 * s:
            raise ValueError("Use at least two full seasons in the first training window.")
        if (max(ar, ma) + diff) * s > MAX_LAGS:
            raise ValueError("Reduce the seasonal order or use Prophet for long cycles.")
    # After one difference, a constant is a linear trend in the original series.
    # With two or more, a constant would give a quadratic trend, so leave it out.
    differences = order[1] + seasonal[1]
    trend = {0: "c", 1: "t"}.get(differences, "n") if cfg.constant else "n"
    return ARIMA(y, exog=train_x, order=order, seasonal_order=(*seasonal, s) if any(seasonal) else (0, 0, 0, 0),
                 trend=trend).fit(low_memory=True, method_kwargs={"maxiter": 200})


def seasonal_strength(y, season):
    """Between 0 (no season) and 1: how much of the variation left after removing the trend is seasonal."""
    parts = STL(y.values, period=season, robust=False).fit()
    total = np.var(parts.seasonal + parts.resid)
    return max(0.0, 1 - np.var(parts.resid) / total) if total > 1e-12 else 0.0


def has_changing_level(y):
    """KPSS test at the 5% level, with the same number of lags as auto.arima in R."""
    if np.ptp(y) < 1e-12:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The p-value table ends at 1% and 10%.
        return kpss(y, regression="c", nlags=int(3 * np.sqrt(len(y)) / 13))[1] < 0.05


def choose_differences(y, name, season):
    """D from the strength of the season, then d from repeated KPSS tests. AR, MA and ARMA take no differences."""
    if name in ("AR", "MA", "ARMA"):
        return 0, 0
    D = 0
    if name in ("SARIMA", "SARIMAX") and season > 1:
        D = int(seasonal_strength(y, season) >= 0.64)
    values = y.values[season:] - y.values[:-season] if D else y.values
    d = 0
    while d < 2 - D and has_changing_level(values):
        values, d = np.diff(values), d + 1
    return d, D


def tune_arima(y, name, cfg, x=None):
    """Orders with the lowest AICc on the training data, in the spirit of auto.arima.

    Returns the settings and a table of the models tried. All of them share d and D, so their AICc values are comparable.
    """
    m = cfg.season
    if name == "SARIMA" and m < 2:
        raise ValueError("SARIMA needs a season.")
    seasonal_model = name in ("SARIMA", "SARIMAX") and m > 1
    if seasonal_model and len(y) < 2 * m:
        raise ValueError("Use at least two full seasons in the first training window.")
    base = y
    if name == "SARIMAX":
        x, _ = arimax_inputs(x, y.index, y.index[:0])
        # Look for trend and season in what the features do not explain.
        design = np.column_stack([np.ones(len(y)), x.values])
        base = y - design @ np.linalg.lstsq(design, y.values, rcond=None)[0]
    d, D = choose_differences(base, name, m)

    # Differencing first gives the same comparison as the full model, and is much faster for long seasons.
    values, features = y.values, None if x is None or name != "SARIMAX" else x.values
    def change(v):
        v = v[m:] - v[:-m] if D else v
        return np.diff(v, d, axis=0)
    values, features = change(values), None if features is None else change(features)
    constant = cfg.constant and d + D <= 1

    ps = {"MA": [0], "AR": range(1, 5), "ARMA": range(1, 4)}.get(name, range(4))
    qs = {"AR": [0], "MA": range(1, 5), "ARMA": range(1, 4)}.get(name, range(4))
    seasonals = [(0, 0)]
    if seasonal_model:
        if m <= LONG_SEASON:
            seasonals = list(product(range(2), range(2)))
        else:
            seasonals = [(0, 0), (0, 1) if D else (1, 0)]
        seasonals = [s for s in seasonals if (max(s) + D) * m <= MAX_LAGS]
        if name == "SARIMA" and not D:
            seasonals = [s for s in seasonals if any(s)]  # Without a seasonal term it would be ARIMA.
        if not seasonals:
            raise ValueError("The season is too long for SARIMA. Use Prophet for long cycles.")
    allowed = [(p, q, P, Q) for p in ps for q in qs for P, Q in seasonals]
    terms_besides = 2 + (0 if features is None else features.shape[1])  # The constant, the variance and the features.
    allowed = [t for t in allowed if sum(t) + terms_besides + 1 < len(values)]
    if not allowed:
        raise ValueError("The training data is too short for the search. Set the orders yourself.")
    tried, unstable = {}, {}

    def aicc(terms):
        if terms not in tried:
            p, q, P, Q = terms
            tried[terms] = np.inf
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = ARIMA(values, exog=features, order=(p, 0, q),
                                seasonal_order=(P, 0, Q, m) if P or Q else (0, 0, 0, 0),
                                trend="c" if constant else "n").fit(low_memory=True, method_kwargs={"maxiter": 50})
                roots = np.abs(np.concatenate([fit.arroots, fit.maroots]))
                # As in auto.arima, skip models at the edge of being unstable.
                if np.isfinite(fit.aicc):
                    (unstable if (roots < 1.01).any() else tried)[terms] = float(fit.aicc)
            except (ValueError, np.linalg.LinAlgError):
                pass
        return tried[terms]

    if len(allowed) <= 16:
        best = min(allowed, key=aicc)
    else:
        # Start from a few models, and move to a better neighbor until there is none.
        rich = max(seasonals)
        starts = [t for t in [(2, 2, *rich), (0, 0, *seasonals[0]), (1, 0, *max(seasonals, key=lambda s: (s[0], -s[1]))),
                  (0, 1, *max(seasonals, key=lambda s: (s[1], -s[0])))] if t in allowed] or allowed[:1]
        best = min(starts, key=aicc)
        while True:
            near = [t for t in allowed if t != best and max(abs(t[0] - best[0]), abs(t[1] - best[1])) <= 1
                    and ((t[:2] == best[:2]) or (t[2:] == best[2:]))]
            better = next((t for t in near if aicc(t) < aicc(best)), None)
            if better is None:
                break
            best = better
    if not np.isfinite(tried[best]):
        if not unstable:
            raise ValueError("The search found no model that fits. Set the orders yourself.")
        # Every model is at the edge, for example MA on a series with a trend. Keep the best one anyway.
        tried = unstable
        best = min(tried, key=tried.get)

    def settings(terms):
        p, q, P, Q = terms
        return replace(cfg, order=(p, d, q), seasonal=(P, D, Q))
    ranking = sorted((t for t in tried if np.isfinite(tried[t])), key=tried.get)
    table = pd.DataFrame({"Model": [arima_label(name, settings(t)) for t in ranking],
                          "AICc": [tried[t] for t in ranking]})
    return settings(best), table


def tune_prophet(y, horizon, cfg):
    """Trend flexibility with the lowest MAE when forecasting up to three later parts of the training data."""
    windows = min(3, (len(y) - max(2 * cfg.season, 8)) // horizon)
    if windows < 1:
        raise ValueError("The training data is too short to tune the trend flexibility. Set it yourself.")
    errors = []
    for flexibility in FLEXIBILITIES:
        candidate = replace(cfg, flexibility=flexibility)
        parts = []
        for i in range(windows, 0, -1):
            end = len(y) - i * horizon
            parts.append(np.abs(forecast(y.iloc[:end], horizon, "Prophet", candidate).values
                                - y.values[end:end + horizon]))
        errors.append(float(np.mean(parts)))
    table = pd.DataFrame({"Trend flexibility": FLEXIBILITIES, "MAE": errors}).sort_values("MAE", kind="stable")
    table.attrs["windows"] = windows
    return replace(cfg, flexibility=float(table.iloc[0, 0])), table.reset_index(drop=True)


def arima_summary(fit, name, cfg, features=()):
    """AIC, BIC and the estimates in the lecture's notation."""
    _, seasonal = arima_orders(name, cfg)
    params = np.asarray(fit.params)
    groups = [("φ", fit.arparams), ("θ", fit.maparams), ("Φ", fit.seasonalarparams), ("Θ", fit.seasonalmaparams)]
    trend_terms = len(params) - len(features) - sum(len(v) for _, v in groups) - 1  # The last one is the variance.
    parts = []
    if trend_terms:
        # statsmodels reports the average (or the slope); the lecture's c is the intercept of the equation.
        c = params[0] * (1 - fit.arparams.sum()) * (1 - fit.seasonalarparams.sum())
        parts.append(f"c = {c * (cfg.season if seasonal[1] else 1):.2f}")
    parts += [f"{symbol}{i} = {value:.2f}" for symbol, values in groups for i, value in enumerate(values, 1)]
    parts += [f"β({name}) = {value:.2f}" for name, value in zip(features, params[trend_terms:])]
    return {"Model": arima_label(name, cfg), "AIC": fit.aic, "BIC": fit.bic, "Estimates": ", ".join(parts)}


def difference(y, d):
    """The series after d differences."""
    for _ in range(d):
        y = y.diff().iloc[1:]
    return y


SIMULATED = {
    "AR(1)": "φ1 = 0.8",
    "MA(2)": "θ1 = θ2 = 0.8",
    "ARMA(1,1)": "φ1 = 0.7, θ1 = 0.8",
    "ARIMA(1,1,0)": "φ1 = 0.5, c > 0",
    "SARIMA": "season of 12 months",
}


def simulate(model, seed, n=100):
    """One series from a model on the lecture's ARIMA family slides, with the same parameters."""
    rng = np.random.default_rng(seed)

    def arma(ar, ma, size, burn=200):
        e = rng.normal(size=size + burn)
        values = np.zeros(size + burn)
        for t in range(size + burn):
            values[t] = (e[t] + sum(c * values[t - i] for i, c in enumerate(ar, 1) if t >= i)
                         + sum(c * e[t - i] for i, c in enumerate(ma, 1) if t >= i))
        return values[-size:]

    if model == "SARIMA":  # (0,1,1)(0,1,1) with m = 12
        a, b = -0.4, -0.6
        e = rng.normal(size=n + 13)
        values = np.zeros(n + 13)
        start = np.arange(13)
        values[:13] = 8 * np.sin(2 * np.pi * start / 12) + 0.35 * start
        for t in range(13, n + 13):
            values[t] = (values[t - 1] + values[t - 12] - values[t - 13]
                         + e[t] + a * e[t - 1] + b * e[t - 12] + a * b * e[t - 13])
        values = values[-n:]
        name, dates = "month", pd.date_range("2018-01-01", periods=n, freq="MS")
    else:
        if model == "ARIMA(1,1,0)":
            values = np.cumsum(0.35 + arma([0.5], [], n))
        else:
            values = arma(*{"AR(1)": ([0.8], []), "MA(2)": ([], [0.8, 0.8]), "ARMA(1,1)": ([0.7], [0.8])}[model], n)
        name, dates = "week", pd.date_range("2025-01-06", periods=n, freq="W-MON")
    # Scaling and shifting keep the pattern and make the values look like sales.
    sales = 100 + 5 * values
    sales += max(0, 10 - sales.min())
    return pd.DataFrame({name: dates.strftime("%Y-%m-%d"), "sales": sales.round(1)})


def forecast(y, n, name, cfg, x=None):
    dates = future_dates(y, n)
    s = cfg.season
    if name in SEASON_ONLY and s < 2:
        raise ValueError(f"{name} needs a season.")
    if name in ("Seasonal naive", "Holt-Winters", "Prophet") and len(y) < 2 * s:
        raise ValueError("Use at least two full seasons in the first training window.")
    if name in ("Moving average", "Ridge regression", "Random forest", "Gradient boosting") and cfg.window >= len(y):
        raise ValueError("Shorten the lag window to less than the training length.")
    if name == "Mean":
        result = np.repeat(y.mean(), n)
    elif name == "Naive":
        result = np.repeat(y.iloc[-1], n)
    elif name == "Seasonal naive":
        result = np.resize(y.values[-s:], n)
    elif name == "Drift":
        result = y.iloc[-1] + np.arange(1, n + 1) * (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
    elif name == "Moving average":
        result = np.repeat(y.tail(cfg.window).mean(), n)
    elif name == "Simple exponential smoothing":
        alpha = cfg.alpha if cfg.alpha is not None else best_alpha(y)
        result = np.repeat(ses(y, [alpha])[0], n)
    elif name in ("Holt", "Holt with damped trend", "Holt-Winters"):
        result = smoothing_fit(y, name, cfg).forecast(n)
    elif name in ARIMA_MODELS:
        train_x, future_x = arimax_inputs(x, y.index, dates) if name == "SARIMAX" else (None, None)
        fit = arima_fit(y, name, cfg, train_x)
        result = fit.forecast(n, exog=future_x)
        summary = arima_summary(fit, name, cfg, () if train_x is None else train_x.columns)
    elif name == "Prophet":
        result = prophet_fit(y, dates, cfg)
    else:
        result = recursive(y, n, name, cfg.window)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite forecast. Try simpler settings.")
    output = pd.Series(np.asarray(result), index=dates, name=name)
    if name in ARIMA_MODELS:
        output.attrs["arima"] = summary
    return output


def error_spread(y, n, name, cfg):
    """The standard deviation of the forecast error 1 to n periods ahead, for the simple and smoothing methods.

    It is the standard deviation of the one-period-ahead errors, times a factor that grows with the horizon.
    Formulas from Hyndman and Athanasopoulos, Sections 5.5 and 8.7.
    """
    values, size, m = y.to_numpy(dtype=float), len(y), cfg.season
    ahead = np.arange(1, n + 1)
    if name == "Mean":
        errors, estimated, growth = values - values.mean(), 1, np.full(n, 1 + 1 / size)
    elif name == "Naive":
        errors, estimated, growth = np.diff(values), 0, ahead
    elif name == "Seasonal naive":
        errors, estimated, growth = values[m:] - values[:-m], 0, (ahead - 1) // m + 1
    elif name == "Drift":
        changes = np.diff(values)
        errors, estimated, growth = changes - changes.mean(), 1, ahead * (1 + ahead / (size - 1))
    else:
        if name == "Simple exponential smoothing":
            alpha = cfg.alpha if cfg.alpha is not None else best_alpha(y)
            errors = np.full(size - 1, ses(y, [alpha])[1][0])  # Same sum of squares as the one-period-ahead errors.
            estimated, weights = int(cfg.alpha is None), np.full(n, alpha)
        else:
            fit = smoothing_fit(y, name, cfg)
            errors, params = np.asarray(fit.resid), fit.params
            alpha, beta = params["smoothing_level"], params["smoothing_trend"]
            damping = params["damping_trend"] if name == "Holt with damped trend" else 1.0
            estimated = 2 + (0 if cfg.smoothing is not None else len(SMOOTHING[name])) + (m - 1 if name == "Holt-Winters" else 0)
            # How much an error in one period changes the forecast j periods later.
            weights = alpha * (1 + beta * np.cumsum(damping ** ahead))
            if name == "Holt-Winters":
                weights = weights + params["smoothing_seasonal"] * (ahead % m == 0)
        growth = 1 + np.concatenate([[0], np.cumsum(weights ** 2)[:-1]])
    if len(errors) - estimated < 2:
        raise ValueError("The series is too short to estimate a range.")
    return np.sqrt((errors ** 2).sum() / (len(errors) - estimated) * growth)


def forecast_range(y, n, name, cfg, x=None, level=LEVEL):
    """The range around the forecast that should hold the actual value with this probability, if the method is right."""
    dates = future_dates(y, n)
    if name in ARIMA_MODELS:
        train_x, future_x = arimax_inputs(x, y.index, dates) if name == "SARIMAX" else (None, None)
        fit = arima_fit(y, name, cfg, train_x)
        # The saved memory of the fit is not enough for a range, so run the same model once more in full.
        fit.model.ssm.memory_conserve = 0
        result = fit.model.filter(fit.params).get_forecast(n, exog=future_x).conf_int(alpha=1 - level)
        low, high = np.asarray(result).T
    elif name == "Prophet":
        low, high = prophet_fit(y, dates, cfg, level)
    elif name in FAMILIES["Simple methods"] or name in FAMILIES["Exponential smoothing"]:
        center = forecast(y, n, name, cfg)
        margin = NormalDist().inv_cdf((1 + level) / 2) * error_spread(y, n, name, cfg)
        low, high = center - margin, center + margin
    else:
        raise ValueError(f"There is no range for {name}.")
    result = pd.DataFrame({"Low": np.asarray(low), "High": np.asarray(high)}, index=dates)
    if not np.isfinite(result).all(axis=None):
        raise ValueError("The range is not finite.")
    return result


def backtest(y, horizon, folds, name, cfg, x=None):
    if len(y) - (folds + 1) * horizon < 8:
        raise ValueError("Leave at least eight observations before validation and test.")
    predictions = []
    for i in range(folds, 0, -1):
        end = len(y) - (i + 1) * horizon
        predictions.append(forecast(y.iloc[:end], horizon, name, cfg, x))
    result = pd.concat(predictions)
    result.attrs = predictions[0].attrs  # The ARIMA summary of the first training window.
    return result


def scores(actual, prediction):
    errors = prediction - actual.loc[prediction.index]
    return {"MAE": errors.abs().mean(), "RMSE": np.sqrt((errors ** 2).mean()),
            "Bias": errors.mean()}
