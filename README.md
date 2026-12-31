# TimeSeriesPractice

A no-code Streamlit forecasting lab for OMG411 Supply Chain Analytics at the University of Rochester’s Simon Business School.

Open the app at [practice-ts.streamlit.app](https://practice-ts.streamlit.app/). For machine learning models, see its companion, [MLPractice](https://practice-ml.streamlit.app/).

The app follows the time series section of Lecture 3, with the same methods, names, order and notation.

## Layout

As in [MLPractice](https://practice-ml.streamlit.app/), the sidebar lists the stages and the main screen shows one stage at a time. Complete a stage to reveal the next one. You can return to an earlier stage, and your choices stay. Changing the series starts again from the first stage. Changing the split or the methods clears the results.

## First exercise

1. **Choose a series.** Start with **Daily demand**, a [synthetic year of sales](data/daily_demand.csv), or **Airline passengers**, the [monthly series](data/airline_passengers.csv) shown in the lecture. **E-retailer sales (Lecture 3)** has the [weekly sales of 44 products](data/README.md#e-retailer-sales-lecture-3): choose a product with the filter. **Simulated ARIMA series** draws series from the models on the ARIMA family slides.
2. **Split the data.** Keep one validation window and the suggested season. The app suggests the usual season for the dates: a week for daily data (m = 7), a day for hourly data (24), and a year for weekly (52), monthly (12) and quarterly data (4). If the training data has fewer than two full seasons, it suggests **No season**. This is the case for the e-retailer data, with 72 weeks of training data. Without a season, seasonal naive, Holt-Winters and SARIMA are not available, SARIMAX and Prophet have no seasonal terms, and the seasonal plot and the decomposition explain why they are empty.
3. **Analyze the series.** Look at the time plot, the seasonal plot, the autocorrelation and the decomposition. Is there a trend? Is there a season? **Differencing** shows the series and its autocorrelation before and after taking differences.
4. **Compare methods.** Start with the four simple methods, exponential smoothing, Holt-Winters and ARIMA. Each method has a card, as in MLPractice: select it, open **How it works**, follow the links to the documentation, and set its parameters. In the card of simple exponential smoothing, see how α changes the errors and the weights. Choose **Compare on validation data**. Does any method beat the best simple one? For ARIMA models, compare candidates by AIC and BIC too. By default, the app picks the parameters of every method. To try your own, choose **Set them myself** in the card of the method, and see whether they beat the automatic ones.
5. **Final test.** Pick one method and **Reveal final test**. Is the error similar to the validation error? The app then also shows the test scores of the other methods. They are for learning, and your choice stays. After seeing this window, treat further experiments on the same data as exploratory.
6. **Forecast the future.** The method is refitted on all observed data. The shaded area is an 80% range. Download the forecasts before refreshing. Results live in the Streamlit session.

Question marks explain the abbreviations on each screen, such as W-MON, MAE, AIC and p, d, q.

## Export the results

**Export results** in the left menu downloads one Excel file, at any point after the first comparison. It has these sheets:

- **Session:** the app, a session ID, when the session started, when the file was exported (US Eastern time) and the dataset
- **Split** and **Methods:** the settings, the model of each method and its parameters
- **Validation scores** and **Validation forecasts**
- **Final test scores** (all compared methods, with your choice marked), **Final test forecasts** (your choice) and **Future forecast** (with the range), if you completed those steps

The session ID is random and has no personal data. It stays the same in every export until the page is refreshed, which starts a new session and clears the results.

## Data and evaluation

Upload CSV or XLSX with regular timestamps and a finite numeric target. Use ISO dates or Excel dates. For XLSX, the app reads the first sheet. The app sorts timestamps and normalizes them to UTC.

**Filter by (optional)** keeps only the rows with one value of a column, for example one product. If several of the remaining rows share a timestamp, the app combines them: it adds up the target and takes the simple average of every other numeric column. Without a filter, this gives the total over all rows. The app does not group daily transactions into weeks or months, so aggregate those first. The preview table shows the first 10 rows of the selection and the total number of rows.

**Missing dates.** Forecasts need evenly spaced dates. If some are missing, the app says how many and offers **Add zeros for missing dates**. It is off by default, because a missing date can mean no sales or no record. The app finds the spacing from the data (hours, days, weekdays, weeks or months) and fills only between the first and last date of the selected rows. On added dates the target is 0, columns with only 0 and 1 get 0, and other numeric columns keep their previous value.

**Weekdays only.** Data without any weekend dates is treated as a series of weekdays, with a suggested season of 5. Weekends are not missing dates, and the forecasts skip them too. A missing holiday is a missing weekday.

Only SARIMAX uses additional columns. All other methods use dates and target history.

By default, the last H periods are the final test and the H periods before them are the validation set, as in the lecture. Optionally, use up to five validation windows (temporal cross-validation). With K windows, the first fit uses all but the final (K + 1) × H observations, and each new fit adds the previous H actual observations to training. Scores pool all validation dates. MAE and RMSE are in target units. Bias is forecast minus observed, averaged across dates.

Each validation forecast covers H periods from one origin, so methods such as the mean, naive and exponential smoothing give a flat line. In a spreadsheet exercise that forecasts one period ahead every week, the errors will differ.

## Methods

- **Simple methods** are the mean of all history, naive, seasonal naive and drift.
- **Exponential smoothing** includes simple exponential smoothing (SES), Holt, Holt with damped trend and additive Holt-Winters. SES starts from the first observation. Its α is either the value from 0.01 to 1 with the smallest squared one-period-ahead errors on the training data, or a value you set. The other methods estimate their parameters the same way, with statsmodels, or use the values you set for α, β, γ and φ. In that case only the starting level, trend and season are estimated.
- **The ARIMA family** is built in steps, as in the lecture: AR(p), MA(q), ARMA(p,q), ARIMA(p,d,q) and SARIMA. Each has its own settings, with only the terms it uses. SARIMA adds P, D and Q, with the seasonal period from stage 2. For a weekly cycle in daily data, try (1,1,1) with seasonal (1,0,0,7).
- **The constant c** is included by default, as in the lecture's equations. After one difference it is the average change per period, so the forecast can follow a trend. With two or more differences in total, it is left out. With c = 0, ARIMA(0,1,0) is the naive method and ARIMA(0,1,1) is simple exponential smoothing with θ1 = α − 1.
- **AIC, BIC and the estimates** come from the first training window. Compare AIC and BIC only between models with the same d and D.
- **SARIMAX** adds features to SARIMA, with its own orders. Set P, D and Q to 0 for a model without seasonal terms. Select numeric features whose future values are known at every forecast origin. Try comparing SARIMA with SARIMAX using the example promotion schedule. Validation uses the recorded feature values for each forecast date, so selecting information unavailable at the time leaks future information. For future forecasts, enter or paste planned values into the dated grid. The example starts with no promotions. Change a few entries to 1 and rerun to explore a different scenario.
- **Prophet** fits a piecewise linear trend with adjustable changepoint prior scale. Fourier regressors encode the chosen cycle in observation steps, including monthly or business-day data. Automatic calendar seasonalities and holidays are disabled.

### Automatic settings

**Automatic** is the default for every method with parameters, and the student can also set the values, separately for each method. Exponential smoothing keeps the parameters with the smallest squared errors, and estimates them again before each window. For the ARIMA family, SARIMAX and Prophet, the app searches for the settings. If the training data is too short for the search, the app says so and uses the default values: (1,1,1) with seasonal (1,0,0), and a trend flexibility of 0.05. The search uses only the training data before the first validation window. Its result is kept for all validation windows, the final test and the future forecast, and only the parameters are estimated again.

- **ARIMA orders** follow the ideas of `auto.arima` in R ([Hyndman and Athanasopoulos, Section 9.7](https://otexts.com/fpp3/arima-r.html)). D is 1 if the strength of the season is at least 0.64. Then d comes from repeated KPSS tests at the 5% level, with at most two differences in total. AR, MA and ARMA use d = 0. The app then compares models by AICc: p and q up to 3 (up to 4 for AR and MA) and P and Q up to 1. It compares up to 16 models one by one, and otherwise moves step by step to better neighbors. Seasons longer than 24 periods use fewer seasonal terms. Models close to being unstable are skipped unless nothing else is left. The choice about the constant c stays with the student.
- **SARIMA** always has at least one seasonal term, because otherwise it is ARIMA.
- **Prophet** compares trend flexibility values of 0.001, 0.01, 0.05, 0.1 and 0.5 ([Prophet documentation](https://meta.github.io/prophet/docs/diagnostics.html)). It forecasts up to three blocks of h periods inside the training data and keeps the lowest MAE.

### Simulated ARIMA series

These series use the models and parameters of the lecture's ARIMA family slides: AR(1), MA(2), ARMA(1,1), ARIMA(1,1,0) and SARIMA with a season of 12 months. Each has 100 periods. The series number sets the random draw, so everyone who enters the same number sees the same series. The default, 93, was chosen because it shows the typical patterns clearly. They are not the exact series in the figures.

### Retained code

The moving average, ridge regression, random forest and gradient boosting are not covered in the lecture's time series section and are hidden from the method picker. Their implementations and tests remain in place. The three ML models learn from a window of past targets and recursively use prior predictions. To restore any of them, import `HIDDEN_MODELS` in `app.py`, merge it into `MODELS` before rendering the picker, and add an input for `Settings.window`, which sets the moving average window and the ML lag count.

### Range around the forecast

Step 6 shows an 80% prediction interval. For the simple methods and exponential smoothing, it uses the standard deviation of the one-period-ahead errors and how errors add up over the horizon ([Hyndman and Athanasopoulos, Section 5.5](https://otexts.com/fpp3/prediction-intervals.html); for exponential smoothing, the additive error models of Section 8.7). For the ARIMA family and SARIMAX, it comes from the fitted model in statsmodels. Prophet simulates noise and changes of the trend, with a fixed seed. The range leaves out the uncertainty about the method, its parameters and the planned features, assumes normal errors, and can go below zero. If a series is too short to estimate it, the app says so and shows the forecast alone.

**Time plot.** Pointing at a period also shows every other numeric column that changes in the training data.

Check for implausible values, including negative demand, before using results.

## Run locally

Tested with Python 3.14 on Linux. From this directory run

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run_local.sh
```

Open [localhost on port 8503](http://localhost:8503). On Windows use `.venv\Scripts\python -m streamlit run app.py` after installing the dependencies in that environment.

For Streamlit Community Cloud use `ymac344/app-practice-ts`, branch `main`, entry point `app.py`, Python 3.14. Use public or synthetic data on shared deployments.

For forecasting tests install pytest and run `python -m pytest -q tests/test_forecasting.py`. The full development environment uses `requirements-dev.txt`.

## Original app

The original MLPractice workflow remains available separately via `requirements-explanatory.txt` and `./run_explanatory.sh`. Its [guide](EXPLANATORY_GUIDE.md), deployment scripts and model archives apply only to that workflow.

## License

The [MIT License](LICENSE) covers the original code and documentation. The university logo and the [e-retailer sales dataset](data/README.md#e-retailer-sales-lecture-3) are excluded. [Inter](static/Inter-LICENSE.txt) and other third-party components retain their own licenses.
