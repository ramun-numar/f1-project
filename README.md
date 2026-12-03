# F1 Analytics

A Streamlit web app that follows the Formula 1 season: live standings, race reports, race-result predictions, championship probabilities and telemetry analysis, all built on open data.

> Unofficial fan project. Not affiliated with, endorsed by or connected to Formula 1, the FIA or any team. F1, FORMULA ONE and related marks are trademarks of Formula One Licensing BV.

![Corner heatmap: where qualifying time is won and lost](assets/corner_heatmap.png)

## What's inside

| Page | What it shows |
|---|---|
| **Home** | Countdown to the next race, last race podium, top-5 driver and constructor standings with a forecast toggle |
| **Previous Race** | Standings after the race, track map, overtake plot, fastest-lap telemetry replay, how far off our prediction was |
| **Next Race** | Session times, qualifying results, predicted finishing order (before and after qualifying), weather forecast |
| **Driver / Constructor** | Full standings, points evolution through the season, and simulated final points |
| **Championship Predictions** | Title probabilities and how they changed after every race |
| **Archive** | The full race report for any past race |
| **Corner Heatmap** | Where on the track qualifying time is won and lost (see below) |
| **How Our Predictions Were Made** | A walkthrough of the model, how it was validated and what it cannot do |

### Corner heatmap

Colours the circuit by where a lap loses time to the fastest qualifying lap (red/yellow = lost, blue = gained), and ranks every corner. It is pure measurement, with no model. All laps are lined up by position on track, and the corner values add up to the real lap-time gap. Individual corners are accurate to roughly ±0.1 s because the telemetry has a sample only every 20–30 m. Details are on the page itself.

## How the predictions work

- **Race model:** Ridge regression predicts a finishing score per driver, `(position − 1) / (field size − 1)`, and the scores are sorted into a race order. There are two versions: *pre-qualifying* (recent form, team form, circuit history) and *post-qualifying* (adds the current qualifying session).
- **Championship:** the pre-qualifying scores are used to simulate the rest of the season 2,000 times, which gives each driver's and team's title probability and projected final points.
- **Validation:** every race since 2020 is backtested, training only on earlier races, and compared with a simple baseline (recent form before qualifying, qualifying order after).

How well does it do? Average error in finishing position across 153 backtested races (2020–2026), lower is better:

| Model | Our error | Baseline error | Beats baseline in |
|---|---|---|---|
| Pre-qualifying | 3.67 | 4.01 (recent form) | 73% of races |
| Post-qualifying | 3.27 | 3.36 (qualifying order) | 52% of races |

The pre-qualifying model has a modest, fairly consistent edge. The post-qualifying model is roughly on par with simply assuming drivers finish where they qualified. Race results contain a lot of randomness (crashes, safety cars, strategy), so treat the output as probabilities, not certainties. The in-app methodology page covers this in depth.

## Getting started

Requires Python 3.13 or newer.

```bash
git clone https://github.com/ramun-numar/f1-project.git
cd f1-project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/main.py
```

The repository includes the data and saved predictions, so the app works straight after cloning. The first visit to a page that loads telemetry (track maps, replays, corner heatmap) takes 20–60 seconds while `tif1` downloads the session; later visits are cached.

### Refreshing data and predictions

Run these from the repository root. `PYTHONPATH=src` lets the scripts import the project's modules.

```bash
# download the latest race data and create forecasts for the next race
PYTHONPATH=src python src/data/run_update.py

# only download the data files
python src/data/update_data.py

# a single race prediction ("pre" = before qualifying, "post" = after)
PYTHONPATH=src python src/models/predict_race.py --year 2026 --race-folder 22-qatar --mode pre

# championship simulation from the latest standings
PYTHONPATH=src python src/models/championship.py --year 2026 --latest

# re-run the backtest behind the accuracy numbers
PYTHONPATH=src python src/models/backtest_races.py --start-year 2020 --end-year 2026
```

These write into `data/`, which is tracked in git, so review `git status` before committing.

### Automatic updates

A GitHub Actions workflow (`.github/workflows/update_predictions.yml`) runs hourly, checks the race calendar and, only when something is due (for example, qualifying has finished), downloads new data, creates predictions and commits them to `main` as `github-actions[bot]`.

## Project structure

```
src/
├── main.py                  # entry point: page registration and sidebar menu
├── ui.py, race_report.py    # shared UI pieces (tables, countdown, race report)
├── pages/                   # one file per page of the app
├── data/
│   ├── update_data.py       # downloads the F1DB CSV files
│   ├── run_update.py        # download + predictions for the next race
│   ├── scheduled_update.py  # what the hourly GitHub Action runs
│   ├── race_data.py         # loads race weekend info (grid, qualifying)
│   ├── dashboard_data.py    # standings and championship data for the pages
│   └── site_data.py         # race, weather and prediction data for the pages
├── models/
│   ├── features.py          # builds the model inputs
│   ├── model.py             # the Ridge pipeline
│   ├── predict_race.py      # race predictions (pre / post qualifying)
│   ├── championship.py      # season simulation, title probabilities
│   └── backtest_races.py    # backtest against past races
└── visualizations/          # charts, track maps, telemetry, corner heatmap
data/
├── raw/                     # F1DB CSV files
├── predictions/             # saved race and championship forecasts
└── evaluation/              # backtest results, model tuning
notebooks/                   # exploration and presentation material
docs/                        # open problems and questions
```

## Data sources

- [F1DB](https://github.com/f1db/f1db): results, standings, calendar, qualifying (CSV release and YAML files)
- [tif1](https://pypi.org/project/tif1/): lap and car telemetry, circuit outlines
- [Open-Meteo](https://open-meteo.com/): weather forecasts for the race weekend

## Known limitations

- F1DB can lag behind the current race weekend, so the freshest qualifying results may not be available straight away.
- The championship simulation assumes the current driver line-ups stay unchanged for the rest of the season.
- Telemetry covers 2018 onwards, so track maps, replays and the corner heatmap are unavailable for earlier seasons.
- Sprint races use the same prediction as Grands Prix with added noise; there is no separate sprint model yet.

## License

[MIT](LICENSE)
