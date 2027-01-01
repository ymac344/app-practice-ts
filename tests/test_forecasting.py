import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from export import new_session_id, workbook
from forecasting import (error_spread, forecast_range, FAMILIES, FORMULAS, HIDDEN_MODELS, MODELS, NOTES, SEASON_ONLY, SIMULATED, Settings, arima_fit, arima_label, backtest,
                         best_alpha, binary_columns, combine, default_target, difference, fill_zeros,
                         forecast, missing_dates, prepare, scores, ses, simulate, smoothing_parameters, suggest_season,
                         tune_arima, tune_prophet)

ROOT = Path(__file__).resolve().parents[1]


def start(source=None):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    return app.radio(key="source").set_value(source).run() if source else app


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception and not app.error
    return app


def choose(app, names):
    """Select these methods and no others."""
    for name in MODELS:
        try:
            box = app.checkbox(key=f"use {name}")
        except KeyError:
            assert name not in names  # Not available without a season.
            continue
        if box.value != (name in names):
            box.set_value(name in names).run()
    assert not app.exception and not app.error


CONTINUE = ["Continue to the split", "Continue to the analysis", "Continue to the methods"]


def stage(app, number):
    return app.radio(key="stage").set_value(app.radio(key="stage").options[number - 1].removesuffix(" ✓")).run()


@pytest.fixture
def series():
    return prepare(pd.read_csv(ROOT / "data/daily_demand.csv").iloc[:100], "date", "units")


@pytest.mark.parametrize("name", MODELS | HIDDEN_MODELS)
def test_forecasts(series, name):
    x = pd.read_csv(ROOT / "data/daily_demand.csv", parse_dates=["date"], index_col="date")[["promotion"]]
    result = forecast(series, 10, name, Settings(), x)
    assert np.isfinite(result).all()
    assert result.index.equals(pd.date_range("2025-04-11", periods=10))


def test_chronology(series):
    result = backtest(series, 7, 2, "Seasonal naive", Settings())
    assert result.index.equals(series.index[-21:-7])
    np.testing.assert_equal(result.values, series.iloc[-28:-14].values)
    changed = series.copy()
    changed.iloc[-7:] = -1000
    pd.testing.assert_series_equal(result, backtest(changed, 7, 2, "Seasonal naive", Settings()))


def test_invalid_series(series):
    raw = series.reset_index()
    for invalid in [raw.drop(5), pd.concat([raw, raw]), raw.assign(actual=np.nan)]:
        with pytest.raises(ValueError):
            prepare(invalid, "date", "actual")


def test_app():
    app = start()
    assert len(app.radio(key="stage").options) == 1
    for label in [*CONTINUE, "Compare on validation data", "Continue to the final test", "Reveal final test",
                  "Continue to the forecast", "Forecast future periods"]:
        click(app, label)
    assert len(app.session_state["runs"]) == 7
    assert len(app.session_state["final"]) == 14
    assert any(b.label == "Download forecast" for b in app.get("download_button"))
    assert all(o.endswith("✓") for o in app.radio(key="stage").options)
    # Changing the split clears the results and hides the stages that need them.
    stage(app, 2).slider(key="folds").set_value(2).run()
    assert not app.session_state["runs"] and app.session_state["final"] is None
    assert len(app.radio(key="stage").options) == 4


def test_choices_survive_a_visit_to_other_stages():
    app = start()
    for label in CONTINUE:
        click(app, label)
    choose(app, ["Mean", "AR"])
    app.radio(key="AR choice").set_value("Set it myself").run()
    app.number_input(key="AR p").set_value(3).run()
    click(app, "Compare on validation data")
    for number in (1, 2, 3, 4):
        stage(app, number)
        assert not app.exception and not app.error
    assert [name for name in MODELS if app.checkbox(key=f"use {name}").value] == ["Mean", "AR"]
    assert app.number_input(key="AR p").value == 3
    assert list(app.session_state["runs"]) == ["Mean", "AR"]
    # A new series starts again from the first stage.
    stage(app, 1).radio(key="source").set_value("Airline passengers").run()
    assert len(app.radio(key="stage").options) == 1 and not app.session_state["runs"]


def test_arimax_alignment_and_missing_inputs(series):
    x = pd.DataFrame({"promo": np.arange(len(series)) % 2}, index=series.index)
    train = series.iloc[:-7]
    with pytest.raises(ValueError, match="every training and forecast date"):
        forecast(train, 7, "SARIMAX", Settings(), x.iloc[:-1])
    cfg = Settings(order=(0, 0, 0), seasonal=(0, 0, 0))
    y = series + x.promo * 100
    base = backtest(y, 7, 2, "SARIMAX", cfg, x)
    changed = x.iloc[::-1].copy()
    changed.iloc[:7] = 999
    pd.testing.assert_series_equal(base, backtest(y, 7, 2, "SARIMAX", cfg, changed))
    effect = forecast(y.iloc[:-7], 7, "SARIMAX", cfg, changed) - forecast(y.iloc[:-7], 7, "SARIMAX", cfg, x)
    assert (effect > 0).all()


def test_arimax_app():
    app = start()
    for label in CONTINUE:
        click(app, label)
    assert set(HIDDEN_MODELS).isdisjoint(c.label.strip("*") for c in app.checkbox)
    choose(app, ["SARIMAX"])
    for label in ["Compare on validation data", "Continue to the final test", "Reveal final test",
                  "Continue to the forecast", "Forecast future periods"]:
        click(app, label)
    assert app.session_state["future"].name == "SARIMAX"


def test_lecture_numeric_example():
    y = pd.Series([100, 120, 110, 130, 120, 140], dtype=float,
                  index=pd.date_range("2027-01-04", periods=6, freq="W-MON"))
    cfg = Settings(season=2, alpha=0.4)
    expected = {"Mean": [120] * 3, "Naive": [140] * 3, "Seasonal naive": [120, 140, 120],
                "Drift": [148, 156, 164], "Simple exponential smoothing": [127.0] * 3}
    for name, values in expected.items():
        np.testing.assert_allclose(forecast(y, 3, name, cfg).round(1), values)
    steps = [round(ses(y.iloc[:n], [0.4])[0][0], 1) for n in range(1, 7)]
    assert steps == [100, 108, 108.8, 117.3, 118.4, 127.0]


def test_smoothing(series):
    assert [name for names in FAMILIES.values() for name in names] == list(MODELS)
    name = "Simple exponential smoothing"
    naive = forecast(series, 5, "Naive", Settings())
    np.testing.assert_allclose(forecast(series, 5, name, Settings(alpha=1.0)), naive)
    assert smoothing_parameters(series, name, Settings()) == {"α (level)": best_alpha(series)}
    damped = smoothing_parameters(series, "Holt with damped trend", Settings())
    assert 0 < damped["φ (damping)"] < 1
    # Each step ahead adds less trend.
    steps = forecast(series, 10, "Holt with damped trend", Settings()).diff().dropna().abs()
    assert (steps.diff().dropna() <= 1e-9).all()


def test_airline_app_with_every_method_and_rolling_windows():
    app = click(start("Airline passengers"), CONTINUE[0])
    app.slider(key="folds").set_value(2).run()
    click(click(app, CONTINUE[1]), CONTINUE[2])
    choose(app, [name for name in MODELS if name != "SARIMAX"])
    next(b for b in app.button if b.label == "Compare on validation data").click().run()
    assert not app.exception and not app.error
    assert len(app.session_state["runs"]) == len(MODELS) - 1
    assert all(len(run) == 24 for run in app.session_state["runs"].values())


def test_arima_family(series):
    assert set(FORMULAS) | set(NOTES) == set(MODELS)
    cfg = Settings(order=(2, 1, 1), seasonal=(1, 0, 0))
    assert [arima_label(name, cfg) for name in ("AR", "MA", "ARMA", "ARIMA", "SARIMA")] == [
        "AR(2)", "MA(1)", "ARMA(2,1)", "ARIMA(2,1,1)", "SARIMA(2,1,1)(1,0,0), m=7"]
    # The special cases on the slide: ARIMA(0,1,0) is naive, and ARIMA(0,1,1) is SES with alpha = 1 + theta.
    naive = forecast(series, 5, "ARIMA", Settings(order=(0, 1, 0), constant=False))
    np.testing.assert_allclose(naive, forecast(series, 5, "Naive", Settings()))
    y = prepare(simulate("AR(1)", 1), "week", "sales")
    arima = forecast(y, 5, "ARIMA", Settings(order=(0, 1, 1), constant=False))
    theta = float(arima.attrs["arima"]["Estimates"].split("= ")[1])
    ses_forecast = forecast(y, 5, "Simple exponential smoothing", Settings(alpha=1 + theta))
    np.testing.assert_allclose(arima, ses_forecast, rtol=0.01)
    # With c, the forecast of ARIMA(0,1,0) is the drift method.
    np.testing.assert_allclose(forecast(series, 5, "ARIMA", Settings(order=(0, 1, 0))),
                               forecast(series, 5, "Drift", Settings()), rtol=1e-3)
    for name, order in [("AR", (0, 1, 1)), ("MA", (1, 1, 0)), ("ARMA", (1, 1, 0))]:
        with pytest.raises(ValueError, match="at least 1"):
            forecast(series, 5, name, Settings(order=order))


def test_constant_uses_lecture_notation():
    y = prepare(simulate("ARIMA(1,1,0)", 3, 3000), "week", "sales")
    text = forecast(y, 1, "ARIMA", Settings(order=(1, 1, 0))).attrs["arima"]["Estimates"]
    c, phi = (float(part.split("= ")[1]) for part in text.split(", "))
    assert abs(phi - 0.5) < 0.05
    assert abs(c - difference(y, 1).mean() * (1 - phi)) < 0.05


@pytest.mark.parametrize("model", SIMULATED)
def test_simulated_series(model):
    data = simulate(model, 1)
    y = prepare(data, data.columns[0], "sales")
    assert len(y) == 100 and (y > 0).all()
    assert data.equals(simulate(model, 1)) and not data.equals(simulate(model, 2))


def test_simulated_app_with_differencing():
    app = start("Simulated ARIMA series")
    app.selectbox(key="simulated_model").set_value("ARIMA(1,1,0)").run()
    click(click(app, CONTINUE[0]), CONTINUE[1])
    next(r for r in app.radio if r.label == "Differences (d)").set_value(2).run()
    click(app, CONTINUE[2])
    choose(app, ["AR", "MA", "ARMA", "ARIMA"])
    next(b for b in app.button if b.label == "Compare on validation data").click().run()
    assert not app.exception and not app.error
    assert list(app.session_state["arima"]) == ["AR", "MA", "ARMA", "ARIMA"]


def test_upload_example_columns():
    app = start("Upload CSV or Excel")
    assert not app.exception and not app.error
    assert app.code[0].value.startswith("date,product,sales,promo")


def products():
    dates = pd.date_range("2026-01-05", periods=40, freq="W-MON")
    return pd.concat([pd.DataFrame({"week": dates, "sku": sku, "sales": sku * 10 + np.arange(40) % 4,
                                    "price": float(sku), "featured": np.arange(40) % 2 == 0}) for sku in (1, 2, 3)])


def test_combine_rows():
    data = products()
    assert default_target(data, "week") == "sales"
    example = pd.read_csv(io.StringIO("date,store,sales\n2027-01-04,1,120\n2027-01-04,2,80\n2027-01-11,1,135\n2027-01-11,2,84"))
    assert default_target(example, "date") == "sales"
    total = combine(data, "week", "sales")
    assert len(total) == 40 and total["sales"].sum() == data["sales"].sum()
    assert (total["price"] == 2).all() and total["featured"].tolist()[:2] == [1, 0]
    one = data[data["sku"] == 2]
    np.testing.assert_equal(prepare(combine(one, "week", "sales"), "week", "sales").values, one["sales"].values)
    data.iloc[0, 2] = -1
    with pytest.raises(ValueError, match="missing or invalid"):  # A missing value must not count as zero.
        combine(data.assign(sales=data["sales"].where(data["sales"] >= 0)), "week", "sales")


def test_filter_app(monkeypatch):
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: products())
    app = start()
    box = lambda label: next(b for b in app.selectbox if b.label == label)
    assert any("120 rows were combined into 40 dates" in c.value for c in app.caption)
    assert any("of the 120 rows" in m.value for m in app.markdown)
    assert [len(d.value) for d in app.dataframe] == [10, 5]
    box("Filter by (optional)").set_value("sku").run()
    box("Value of sku").set_value(3).run()
    assert not app.exception and not app.error
    assert any("40 rows with sku = 3" in m.value for m in app.markdown)
    assert len(app.dataframe) == 1 and app.dataframe[0].value["sku"].tolist() == [3] * 10
    for label in CONTINUE:
        click(app, label)
    choose(app, ["Mean", "SARIMAX"])
    features = next(m for m in app.multiselect if m.label == "Features")
    assert features.options == ["featured"]
    assert any("never changes in this series: price" in c.value for c in app.caption)
    features.set_value(["featured"]).run()
    next(b for b in app.button if b.label == "Compare on validation data").click().run()
    assert not app.exception and not app.error
    assert 30 <= app.session_state["runs"]["Mean"].iloc[0] <= 33
    assert "SARIMAX" in app.session_state["runs"]


@pytest.mark.parametrize("freq", ["D", "B", "W-MON", "2W-MON", "MS", "ME", "QS", "h"])
def test_missing_dates(freq):
    dates = pd.date_range("2026-01-05", periods=60, freq=freq)
    missing, weekdays = missing_dates(dates)
    assert not len(missing)
    gone = dates[[10, 11, 30]]
    missing, weekdays = missing_dates(dates.difference(gone))
    assert missing.equals(gone) and weekdays == (freq == "B")


def test_fill_zeros():
    dates = pd.date_range("2026-01-05", periods=40, freq="B")
    data = pd.DataFrame({"date": dates, "sales": 10.0, "price": np.arange(40.0), "promo": 1})
    short = data.drop(index=[5, 20])
    missing, _ = missing_dates(short["date"])
    filled = fill_zeros(combine(short, "date", "sales"), "date", "sales", missing, binary_columns(short))
    assert filled["date"].tolist() == dates.tolist()
    assert filled.loc[5, ["sales", "price", "promo"]].tolist() == [0, 4, 0]
    y = prepare(filled, "date", "sales")
    assert y.index.freqstr == "B" and forecast(y, 10, "Mean", Settings()).index.day_of_week.max() == 4
    with pytest.raises(ValueError, match="too irregular"):
        missing_dates(pd.to_datetime(["2026-01-01 00:00:01", "2026-03-01 10:00:00", "2026-05-01 07:03:07"]))


@pytest.mark.parametrize("holiday", [False, True])
def test_weekday_app(monkeypatch, holiday):
    dates = pd.date_range("2026-01-05", periods=80, freq="B")
    data = pd.DataFrame({"date": dates, "sales": 50 + dates.day_of_week * 5 + np.arange(80) % 3})
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: data.drop(index=[10]) if holiday else data)
    app = start()
    if holiday:
        assert "1 weekday missing (2026-01-19)" in app.warning[0].value
        assert not any(b.label == CONTINUE[0] for b in app.button)
        app.checkbox[0].check().run()
        assert any("Added 1 weekday with sales = 0" in c.value for c in app.caption)
    else:
        assert not app.checkbox and not app.warning
    assert not app.exception and not app.error
    click(app, CONTINUE[0])
    assert next(n for n in app.number_input if "season" in n.label).value == 5
    assert next(m for m in app.metric if m.label == "Frequency").value == "B"


def test_score_explanation():
    # The example behind the question mark.
    actual = pd.Series([100.0, 110, 120])
    result = scores(actual, pd.Series([105.0] * 3))
    assert [round(result[k], 1) for k in ("MAE", "RMSE", "Bias")] == [8.3, 9.6, -5.0]
    app = start()
    click(app, CONTINUE[0]).slider(key="folds").set_value(3).run()
    click(click(app, CONTINUE[1]), CONTINUE[2])
    next(b for b in app.button if b.label == "Compare on validation data").click().run()
    assert not app.exception and not app.error
    assert any("all 3 × 14 = 42 validation errors" in m.value for m in app.markdown)
    best = app.session_state["runs"][next(s for s in app.selectbox if s.label == "Show the calculation for").value]
    mae = (best - prepare(pd.read_csv(ROOT / "data/daily_demand.csv"), "date", "units").loc[best.index]).abs().mean()
    assert any("MAE" in f.value and f"= {mae:.2f}" in f.value for f in app.latex)


@pytest.mark.parametrize("model, name, label", [("AR(1)", "AR", "AR(1)"), ("MA(2)", "MA", "MA(2)"),
                                                ("ARMA(1,1)", "ARMA", "ARMA(1,1)"), ("ARIMA(1,1,0)", "ARIMA", "ARIMA(1,1,0)")])
def test_search_finds_the_simulated_model(model, name, label):
    y = prepare(simulate(model, 93, 300), "week", "sales")
    cfg, table = tune_arima(y, name, Settings())
    assert arima_label(name, cfg) == table.Model[0] == label
    assert table.AICc.is_monotonic_increasing


def test_search_respects_each_method(series):
    x = pd.DataFrame({"promo": np.arange(len(series)) % 5 == 0}, index=series.index).astype(float)
    for name in ("AR", "MA", "ARMA", "ARIMA", "SARIMA", "SARIMAX"):
        cfg, table = tune_arima(series, name, Settings(), x)
        (p, d, q), (P, D, Q) = cfg.order, cfg.seasonal
        assert name not in ("AR", "MA", "ARMA") or d == 0
        assert name != "AR" or p and not q
        assert name != "MA" or q and not p
        assert name != "ARMA" or p and q
        assert name != "SARIMA" or P or D or Q
        assert d + (D if name.startswith("SARIMA") else 0) <= 2
        assert np.isfinite(forecast(series, 7, name, cfg, x.reindex(series.index.append(
            pd.date_range(series.index[-1], periods=8)[1:]), fill_value=0))).all()


def test_search_ranks_like_the_full_models():
    # Differencing before the fit must not change the comparison between models.
    y = prepare(pd.read_csv(ROOT / "data/airline_passengers.csv"), "month", "passengers")
    cfg, table = tune_arima(y, "SARIMA", Settings(season=12))
    assert cfg.seasonal[1] == 1 and cfg.order[1] == 1
    full = {}
    for order, seasonal in [((1, 1, 0), (0, 1, 0)), ((0, 1, 1), (0, 1, 0)), ((2, 1, 2), (1, 1, 1))]:
        candidate = Settings(season=12, order=order, seasonal=seasonal)
        full[arima_label("SARIMA", candidate)] = arima_fit(y, "SARIMA", candidate).aicc
    np.testing.assert_allclose(table.set_index("Model").AICc[list(full)], list(full.values()), atol=0.05)


def test_search_on_a_flat_or_short_series(series):
    flat = pd.Series(5.0, index=series.index[:30])
    for y in (flat, series.iloc[:15]):
        for name in ("AR", "MA", "ARMA", "ARIMA", "SARIMA"):
            try:
                cfg, _ = tune_arima(y, name, Settings())
            except ValueError as error:
                assert str(error).endswith(".")
            else:
                assert np.isfinite(forecast(y, 3, name, cfg)).all()


def test_tune_prophet(series):
    cfg, table = tune_prophet(series, 14, Settings())
    assert cfg.flexibility == table["Trend flexibility"][0] and len(table) == 5 and table.attrs["windows"] == 3
    with pytest.raises(ValueError, match="too short"):
        tune_prophet(series.iloc[:20], 14, Settings())


def test_automatic_settings_app():
    app = start("Airline passengers")
    for label in CONTINUE:
        click(app, label)
    choose(app, ["Naive", "ARIMA", "SARIMA", "Prophet"])
    assert all(app.radio(key=f"{name} choice").value == "Automatic" for name in ("ARIMA", "SARIMA", "Prophet"))
    click(app, "Compare on validation data")
    state = app.session_state
    y, horizon = state["series"].y, state["split"].horizon
    training = y.iloc[:-2 * horizon]
    # Only the training data matters: the search repeated on it gives the same settings.
    assert state["tuned"]["SARIMA"][0] == tune_arima(training, "SARIMA", state["setup"].settings["SARIMA"])[0]
    assert state["arima"]["SARIMA"]["Model"] == state["tuned"]["SARIMA"][1].Model[0]
    chosen = state["tuned"]["SARIMA"][0]
    click(app, "Continue to the final test")
    next(s for s in app.selectbox if s.label == "Method to take forward").set_value("SARIMA").run()
    click(app, "Reveal final test")
    np.testing.assert_allclose(app.session_state["final"], forecast(y.iloc[:-horizon], horizon, "SARIMA", chosen))
    click(click(app, "Continue to the forecast"), "Forecast future periods")
    # Setting the values by hand again clears the automatic ones.
    stage(app, 4).radio(key="SARIMA choice").set_value("Set them myself").run()
    assert not app.session_state["tuned"] and not app.session_state["runs"]
    assert app.number_input(key="SARIMA P").value == 1


@pytest.mark.parametrize("freq, text", [
    ("W-MON", "**W-MON**: weekly, dated on Mondays."), ("2W-SUN", "**2W-SUN**: every 2 weeks, dated on Sundays."),
    ("B", "**B**: weekdays only, Monday to Friday."), ("MS", "**MS**: monthly, dated on the first day of the month."),
    ("QS-JAN", "in January."), ("QE-DEC", "in December."), ("h", "**h**: hourly."), ("BMS", "**BMS**: the spacing")])
def test_frequency_question_mark(monkeypatch, freq, text):
    dates = pd.date_range("2020-01-01", periods=60, freq=freq)
    frame = pd.DataFrame({"when": dates.strftime("%Y-%m-%d %H:%M"), "sales": np.arange(60) % 7 + 50})
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: frame)
    app = start()
    assert not app.exception and not app.error
    assert any(text in m.help for m in app.markdown if m.help)


def test_automatic_settings_fall_back_on_short_data(monkeypatch):
    frame = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=44), "sales": np.arange(44) % 7 + 50.0})
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: frame)
    app = start()
    for label in CONTINUE:
        click(app, label)
    choose(app, ["Prophet"])
    click(app, "Compare on validation data")
    assert "Prophet" in app.session_state["runs"] and not app.session_state["tuned"]
    assert any("used the default ones" in w.value for w in app.warning)


def test_each_method_has_its_own_settings():
    app = start()
    for label in CONTINUE:
        click(app, label)
    choose(app, ["AR", "MA", "ARIMA", "Holt"])
    for name, manual in [("AR", "Set it myself"), ("ARIMA", "Set them myself"), ("Holt", "Set them myself")]:
        app.radio(key=f"{name} choice").set_value(manual).run()
    # Only the orders that a method uses, and none for the automatic MA.
    assert {n.key for n in app.number_input} == {"AR p", "ARIMA p", "ARIMA d", "ARIMA q"}
    app.number_input(key="AR p").set_value(3).run()
    app.slider(key="Holt β (trend)").set_value(0.6).run()
    click(app, "Compare on validation data")
    state = app.session_state
    assert state["arima"]["AR"]["Model"] == "AR(3)" and state["arima"]["ARIMA"]["Model"] == "ARIMA(1,1,1)"
    assert list(state["tuned"]) == ["MA"]
    assert state["parameters"]["Holt"]["β (trend)"] == 0.6
    # A method keeps its settings while it is not selected.
    choose(app, ["MA"])
    choose(app, ["AR", "MA"])
    assert app.radio(key="AR choice").value == "Set it myself" and app.number_input(key="AR p").value == 3


def test_smoothing_parameters_set_by_hand(series):
    for name, values in [("Holt", (0.3, 0.6)), ("Holt with damped trend", (0.3, 0.6, 0.9)), ("Holt-Winters", (0.6, 0.0, 0.8))]:
        cfg = Settings(smoothing=values)
        np.testing.assert_allclose(list(smoothing_parameters(series, name, cfg).values()), values)
        assert np.isfinite(forecast(series, 7, name, cfg)).all()


def test_code_links_point_to_each_method():
    app = start()
    for label in CONTINUE:
        click(app, label)
    source = (ROOT / "forecasting.py").read_text().splitlines()
    linked = [source[int(c.value.split("forecasting.py#L")[1].split(")")[0]) - 1] for c in app.caption
              if "forecasting.py#L" in c.value]
    names = [*FAMILIES["Simple methods"], "Simple exponential smoothing"]
    assert [line.split('"')[1] for line in linked] == names


def test_retail_app():
    app = start("E-retailer sales (Lecture 3)")
    assert not app.exception and not app.error and not app.warning
    series = app.session_state["series"]
    frame = pd.read_csv(ROOT / "data/eretailer_sales.csv")
    assert series.target == "weekly_sales" and series.y.index.freqstr == "W-MON"
    assert series.y.tolist() == frame[frame.sku == 25].weekly_sales.tolist() and len(series.y) == 100
    assert any("demandprediction.github.io/dataset.html" in m.value and "Cohen" in m.value for m in app.markdown)
    # Without the filter, the app adds up all the products.
    next(b for b in app.selectbox if b.label == "Filter by (optional)").set_value(None).run()
    assert app.session_state["series"].y.sum() == frame.weekly_sales.sum()
    next(b for b in app.selectbox if b.label == "Filter by (optional)").set_value("sku").run()
    for label in CONTINUE:
        click(app, label)
    assert any("Error for each α: sku = 25**" in m.value for m in app.markdown)
    choose(app, ["Naive", "ARIMA", "SARIMAX"])
    features = next(m for m in app.multiselect if m.label == "Features")
    assert features.options == ["feat_main_page", "price"] and features.value == ["feat_main_page"]
    assert any("weekly_revenue is not in the list" in c.value for c in app.caption)
    for label in ["Compare on validation data", "Continue to the final test", "Reveal final test", "Continue to the forecast"]:
        click(app, label)
    assert list(app.session_state["runs"]) == ["Naive", "ARIMA", "SARIMAX"]


@pytest.mark.parametrize("freq, n, season", [
    ("D", 14, 7), ("D", 13, None), ("B", 40, 5), ("h", 60, 24), ("2h", 60, 12), ("15min", 200, 96), ("min", 4000, None),
    ("W-MON", 104, 52), ("W-MON", 103, None), ("2W-MON", 60, 26), ("MS", 24, 12), ("ME", 23, None), ("2MS", 30, 6),
    ("QS", 20, 4), ("QE", 7, None), ("YS", 30, None), ("5D", 60, None)])
def test_suggested_season(freq, n, season):
    y = pd.Series(np.arange(n), index=pd.date_range("2024-01-01", periods=n, freq=freq))
    found, reason = suggest_season(y)
    assert found == season and reason


@pytest.mark.parametrize("dataset, model, season", [
    ("Daily demand", None, 7), ("Airline passengers", None, 12), ("E-retailer sales (Lecture 3)", None, None),
    *[("Simulated ARIMA series", m, 12 if m == "SARIMA" else None) for m in SIMULATED]])
def test_season_of_each_dataset(dataset, model, season):
    app = start(dataset)
    if model:
        next(b for b in app.selectbox if b.label == "Model").set_value(model).run()
    click(app, CONTINUE[0])
    assert app.session_state["split"].season == season
    assert any("Suggested:" in c.value for c in app.caption)
    click(click(app, CONTINUE[1]), CONTINUE[2])
    name = "sku = 25" if "retailer" in dataset else f"{dataset}, {model}" if model else dataset
    assert any(f"Error for each α: {name}**" in m.value for m in app.markdown)


def test_no_season_app():
    app = start("E-retailer sales (Lecture 3)")
    click(app, CONTINUE[0])
    click(app, CONTINUE[1])
    assert sum("no season" in i.value for i in app.info) == 2
    click(app, CONTINUE[2])
    for name in SEASON_ONLY:
        box = app.checkbox(key=f"unavailable {name}")
        assert box.disabled and not box.value
    app.checkbox(key="use SARIMAX").check().run()
    app.checkbox(key="use Prophet").check().run()
    app.radio(key="SARIMAX choice").set_value("Set them myself").run()
    assert not any("Seasonal" in n.label for n in app.number_input)
    click(app, "Compare on validation data")
    assert not app.warning
    assert set(app.session_state["runs"]) == {"Mean", "Naive", "Drift", "Simple exponential smoothing", "ARIMA", "SARIMAX", "Prophet"}
    assert app.session_state["arima"]["SARIMAX"]["Model"] == "SARIMAX(1,1,1)"
    assert exported(app)["sheets"]["Split"].set_index("Field").Value["Periods in a season (m)"] == "No season"
    app.radio(key="SARIMAX choice").set_value("Automatic").run()
    click(app, "Compare on validation data")
    assert "m=" not in app.session_state["arima"]["SARIMAX"]["Model"] and not app.warning
    # The student can test a season, and then all the methods are back.
    stage(app, 2)
    next(b for b in app.radio if b.label == "Season").set_value("Repeats every m periods").run()
    assert app.session_state["split"].season == 4
    assert not any("Compare" in o for o in app.radio(key="stage").options) or app.session_state["runs"] == {}
    stage(app, 4)
    assert app.checkbox(key="use Seasonal naive").value and app.checkbox(key="use Holt-Winters").value


def test_about_the_app():
    app = start()
    about = next(e for e in app.sidebar.expander if e.label == "About the app")
    text = " ".join(m.value for m in [*about.markdown, *about.caption])
    assert "https://practice-ml.streamlit.app/" in text and "MIT License" in text
    assert "(https://github.com/ymac344/app-practice-ts)" in text


def exported(app):
    """The sheets of the file that the export button would download."""
    captured = {}
    with pytest.MonkeyPatch.context() as patch:
        import streamlit as st
        original = st.delta_generator.DeltaGenerator.download_button

        def spy(self, label, data, file_name=None, *args, **kwargs):
            if label == "Export results":
                captured.update(data=data, name=file_name, disabled=kwargs["disabled"])
            return original(self, label, data, file_name, *args, **kwargs)

        patch.setattr(st.delta_generator.DeltaGenerator, "download_button", spy)
        app.run()
    assert not app.exception
    captured["sheets"] = None if captured["disabled"] else pd.read_excel(io.BytesIO(captured["data"]()), sheet_name=None)
    return captured


def test_export():
    app = start("E-retailer sales (Lecture 3)")
    assert exported(app)["disabled"]
    session = app.session_state["session_id"], app.session_state["session_started"]
    for label in CONTINUE:
        click(app, label)
    choose(app, ["Naive", "Holt", "ARIMA", "SARIMAX", "Prophet"])
    app.radio(key="ARIMA choice").set_value("Set them myself").run()
    click(app, "Compare on validation data")
    file = exported(app)
    basic = ["Session", "Split", "Methods", "Validation scores", "Validation forecasts"]
    assert list(file["sheets"]) == basic
    assert file["name"] == f"timeseriespractice-results-{session[0]}.xlsx"
    fields = file["sheets"]["Session"].set_index("Field").Value
    assert list(fields.index) == ["App", "Session ID", "Session started", "Exported at", "Dataset"]
    assert (fields["Session ID"], fields["Session started"]) == session
    assert "US Eastern Time (E" in fields["Exported at"] and "sku = 25" in fields["Dataset"]
    methods = file["sheets"]["Methods"].set_index("Method")
    assert methods.Settings.tolist() == ["No parameters", "Automatic", "Set by hand", "Automatic", "Automatic"]
    assert methods.Model["ARIMA"] == "ARIMA(1,1,1)" and methods.Features["SARIMAX"] == "feat_main_page"
    table = file["sheets"]["Validation scores"].set_index("Method")
    assert table.MAE["Naive"] == pytest.approx(545)
    for label in ["Continue to the final test", "Reveal final test", "Continue to the forecast"]:
        click(app, label)
    sheets = exported(app)["sheets"]
    assert list(sheets) == [*basic, "Final test scores", "Final test forecasts"]
    assert len(sheets["Final test forecasts"]) == 14
    tests = sheets["Final test scores"].set_index("Method")
    assert set(tests.index) == {"Naive", "Holt", "ARIMA", "SARIMAX", "Prophet"} and (tests.Chosen == "Yes").sum() == 1
    assert tests.MAE.is_monotonic_increasing and tests.Chosen[app.session_state["final"].name] == "Yes"
    # A new series keeps the session, but its results start again.
    stage(app, 1).radio(key="source").set_value("Airline passengers").run()
    assert exported(app)["disabled"]
    for label in [*CONTINUE, "Compare on validation data", "Continue to the final test", "Reveal final test",
                  "Continue to the forecast", "Forecast future periods"]:
        click(app, label)
    sheets = exported(app)["sheets"]
    assert sheets["Session"].Value[1] == session[0] and len(sheets["Future forecast"]) == 12
    future = sheets["Future forecast"]
    assert (future["Low (80%)"] < future.iloc[:, 1]).all() and (future.iloc[:, 1] < future["High (80%)"]).all()
    assert start().session_state["session_id"] != session[0]


def test_export_keeps_text_as_text():
    from openpyxl import load_workbook
    book = load_workbook(io.BytesIO(workbook({"A": pd.DataFrame({"=1+1": ["=HYPERLINK(1)", "a\x07b"], "n": [1.5, None]})})))
    assert [c.data_type for c in book["A"]["A"]] == ["s"] * 3 and book["A"]["A3"].value == "ab"
    assert book["A"]["B3"].value is None
    assert len({new_session_id() for _ in range(1000)}) == 1000


@pytest.mark.parametrize("name", MODELS)
def test_range_is_around_the_forecast(series, name):
    x = pd.DataFrame({"promo": np.arange(len(series) + 14) % 5 == 0},
                     index=pd.date_range(series.index[0], periods=len(series) + 14)).astype(float)
    center, band = forecast(series, 14, name, Settings(), x), forecast_range(series, 14, name, Settings(), x)
    assert (band.Low < center).all() and (center < band.High).all()
    pd.testing.assert_frame_equal(band, forecast_range(series, 14, name, Settings(), x))
    if name != "Prophet":  # Prophet simulates its range.
        np.testing.assert_allclose((band.Low + band.High) / 2, center)


def test_ranges_of_equivalent_methods_match(series):
    # ARIMA(0,1,0) without a constant is the naive method.
    naive = forecast_range(series, 14, "Naive", Settings())
    arima = forecast_range(series, 14, "ARIMA", Settings(order=(0, 1, 0), constant=False))
    np.testing.assert_allclose(naive, arima, rtol=0.01)
    # Simple exponential smoothing with alpha = 1 is the naive method too.
    np.testing.assert_allclose(naive, forecast_range(series, 14, "Simple exponential smoothing", Settings(alpha=1.0)))


@pytest.mark.parametrize("name, values, options", [
    ("Holt", (0.4, 0.3), {}), ("Holt with damped trend", (0.4, 0.3, 0.9), {"damped_trend": True}),
    ("Holt-Winters", (0.4, 0.3, 0.2), {"seasonal": "add", "seasonal_periods": 7})])
def test_smoothing_range_grows_as_in_statsmodels(series, name, values, options):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    spread = error_spread(series, 20, name, Settings(smoothing=values))
    model = ETSModel(series, error="add", trend="add", **options)
    params = dict(zip(model.param_names, model.start_params))
    params |= {"smoothing_level": values[0], "smoothing_trend": values[0] * values[1]}
    params |= {"damping_trend": 0.9} if "damped" in name else {"smoothing_seasonal": 0.2} if options else {}
    result = model.smooth(np.array([params[k] for k in model.param_names]))
    variance = np.asarray(result.get_prediction(start=len(series), end=len(series) + 19).forecast_variance)
    np.testing.assert_allclose((spread / spread[0]) ** 2, variance / variance[0])


def test_all_test_scores_and_range_app():
    app = start("E-retailer sales (Lecture 3)")
    next(b for b in app.selectbox if b.label == "Value of sku").set_value(20).run()
    for label in CONTINUE:
        click(app, label)
        if label == CONTINUE[1]:
            assert any("Point at a period" in c.value and "price" in c.value and "vendor" not in c.value for c in app.caption)
    for label in ["Compare on validation data", "Continue to the final test"]:
        click(app, label)
    assert not app.session_state["tests"]
    next(s for s in app.selectbox if s.label == "Method to take forward").set_value("ARIMA").run()
    click(app, "Reveal final test")
    # Class Exercise 3 uses these numbers.
    y = app.session_state["series"].y
    test = {name: round(scores(y, run)["MAE"], 2) for name, run in app.session_state["tests"].items()}
    validation = {name: round(scores(y, run)["MAE"], 2) for name, run in app.session_state["runs"].items()}
    assert (validation["ARIMA"], validation["Mean"]) == (13.66, 14.67)
    assert (test["ARIMA"], test["Mean"], test["Simple exponential smoothing"]) == (17.75, 16.61, 16.17)
    table = next(d.value for d in app.dataframe if "Your choice" in d.value)
    assert table[table["Your choice"] == "✓"].Method.tolist() == ["ARIMA"] and len(table) == len(test)
    assert app.selectbox[0].disabled
    click(click(app, "Continue to the forecast"), "Forecast future periods")
    assert len(app.session_state["future_range"]) == 14
    assert any("80% range" in m.value for m in app.markdown)
