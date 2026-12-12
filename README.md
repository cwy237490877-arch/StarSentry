# StarSentry

## What this is

StarSentry raises hourly alerts for suspected fake-star bursts on GitHub using
only events available at each tick. It looks at shared stargazers, the timing of
stars and account histories. We compare it with a coordination rule adapted from
CopyCatch and use later disappearance from GitHub as the evaluation outcome. The
dashboard and cited evidence cards let an analyst review alerts afterwards.

On held-out July repositories with at least 50 stars, StarSentry achieved
**0.914 precision, 0.952 recall and 38 minutes median delay**. The rule achieved
**0.899 precision, 0.928 recall and 39 minutes median delay**. Recall rose by
2.4 percentage points (95% interval +1.5 to +3.9), and 93.3% of shared alerts
came at the same hourly tick. The recall gain held in every robustness check and
when the frozen July models and rules were applied to August 2024 (+2.9 points).
The precision gain did not hold once the rule was retuned.

**Columbia EECS E6893, Group 34** — Yicheng Liu, Weiyi Chen and ZiYan He.

## Repository layout

| Folder        | Contents                                                                |
|---------------|-------------------------------------------------------------------------|
| `starsentry/` | Spark tables, graph search, hourly features, evidence retrieval and API |
| `scripts/`    | Command-line entry points for the pipeline and dashboard                |
| `tests/`      | Tests for the detectors, streaming, API and evidence checks             |
| `dashboard/`  | HTML, CSS and JavaScript served by the API                              |

## Run the dashboard with the published data

Download [july-dashboard.zip (488 MB)](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/july-dashboard.zip)
and extract it into a folder outside the repository. This one ZIP includes the
July tables, saved evidence cards and results used by the dashboard. It runs
with Python 3.11 and an internet connection for D3.

From the repository root, install the dashboard dependencies in a Python 3.11
environment and point `STARSENTRY_DATA` at the extracted `starsentry_data`
folder containing `tables/` and `results/`.

```bash
python -m pip install duckdb==2.0.1 fastapi==0.165.0 numpy==2.2.6 pandas==2.3.3 pyarrow==26.0.1 scikit-learn==1.6.1 uvicorn==0.55.0
```

**Windows PowerShell**

```powershell
$env:STARSENTRY_DATA = 'C:/data/starsentry_data'
python scripts/serve.py
```

**macOS or Linux**

```bash
export STARSENTRY_DATA="/path/to/starsentry_data"
python scripts/serve.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser. The local
server supplies the data to the HTML page. Stop it with Ctrl+C.

## July and August data

The [July and August 2024 release](https://github.com/cwy5890/StarSentry/releases/tag/data-2024-jul-aug)
contains seven independent ZIPs (8.58 GB total) and
[SHA-256 checksums](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/SHA256SUMS.txt).
Extract the ZIPs you need into the same parent directory, merging folders.
All seven together use about 8.9 GB after extraction.

| Download | Contents |
|---|---|
| [July dashboard](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/july-dashboard.zip) | Dashboard tables, evidence cards and July results |
| [July analysis](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/july-analysis.zip) | Remaining July tables, StarScout labels, hourly text and logs |
| July events [1–15](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/july-events-01-15.zip) · [16–31](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/july-events-16-31.zip) | 744 hourly GH Archive event tables in Parquet |
| [August analysis](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/august-analysis.zip) | August tables, status checks, results and logs |
| August events [1–15](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/august-events-01-15.zip) · [16–31](https://github.com/cwy5890/StarSentry/releases/download/data-2024-jul-aug/august-events-16-31.zip) | 744 hourly GH Archive event tables in Parquet |

July files extract under `starsentry_data/` and August files under
`starsentry_data_2024_08/`. The dashboard displays July. The August evaluation
is in `starsentry_data_2024_08/results/new_month_test.json`. Each event table
contains the seven fields retained by the ingestion script. In the public copy,
251 consolidated July text fields and 252 hourly text fields containing possible
credentials are redacted. Event counts, labels and saved model scores are preserved.

## Set up the full pipeline

Use Python 3.11 and JDK 17. Point `JAVA_HOME` at the JDK. Start in the
repository root and replace the example data path with your local path.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install anthropic==2.17.0 duckdb==2.0.1 fastapi==0.165.0 numba==0.68.1 numpy==2.2.6 orjson==3.13.0 pandas==2.3.3 pyarrow==26.0.1 pyspark==3.5.3 pytest==9.2.0 requests==2.34.2 scikit-learn==1.6.1 scipy==1.17.1 threadpoolctl==3.8.0 uvicorn==0.55.0
$env:STARSENTRY_DATA = 'C:/data/starsentry_data'
New-Item -ItemType Directory -Force -Path $env:STARSENTRY_DATA | Out-Null
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install anthropic==2.17.0 duckdb==2.0.1 fastapi==0.165.0 numba==0.68.1 numpy==2.2.6 orjson==3.13.0 pandas==2.3.3 pyarrow==26.0.1 pyspark==3.5.3 pytest==9.2.0 requests==2.34.2 scikit-learn==1.6.1 scipy==1.17.1 threadpoolctl==3.8.0 uvicorn==0.55.0
export STARSENTRY_DATA="/path/to/starsentry_data"
mkdir -p "$STARSENTRY_DATA"
```

Use fresh output directories for [Reproduce July](#reproduce-july) and
[Evaluate August](#evaluate-august). Several scripts refuse to replace saved results.
To check the code without downloading the full dataset, run [the tests](#tests).

## Use the dashboard

1. Click an hour in the July chart. Choose an entry under
   **Flagged repositories**, or search by owner or name. The alert list shows
   StarSentry alerts on the held-out half (EVAL). A training repository (TRAIN)
   shows the baseline rule on its page.
2. Read the month-end risk score, warning signs and later GitHub status. These
   reflect information from after the alert and support the review.
3. Under **When the stars arrived**, switch between the busiest 24 hours and
   the whole month. The cards below the chart show the busiest day's share of
   stars and the typical time between stars when available.
4. **Compared with a normal repository** shows daily shares for both projects
   when a comparison is available. The match uses a similar description when
   possible, then a similar star count.
5. **What came with the stars** compares forks, issues and pull requests with
   typical activity for a project of this size. When no comparison counts are
   available, a sentence gives the activity totals.
6. Under **Who gave the stars**, check coordinated activity and account ages.
7. Under **Where else these accounts gave stars**, inspect other repositories
   and the number of accounts shared with each.
8. Under **What the evidence says**, point at a sentence to see its sources in
   **Evidence items**. Look for the number check below the card.

Stored cards appear by default. For fresh cards, set `ANTHROPIC_API_KEY` in your
environment and start the server with
`python scripts/serve.py --cards claude-api`. Use `--model` to choose a
lower-cost model. Never commit the key.

## Main scripts

| Script in `scripts/`          | Purpose                                                            |
|-------------------------------|--------------------------------------------------------------------|
| `ingest_gharchive.py`         | Stream hourly events into compact Parquet files.                   |
| `build_tables.py`             | Build star, account activity and daily repository tables.          |
| `run_baseline.py`             | Compare low-activity accounts with StarScout labels.               |
| `run_graph.py`                | Find account pairs, form lockstep groups and score repositories.   |
| `check_takedown.py`           | Check GitHub status for targeted comparison groups.                |
| `replay.py`                   | Replay stars in time order and record the first rule alert.        |
| `evaluate_online.py`          | Measure replay coverage, delay and speed.                          |
| `stream_structured.py`        | Process each hour as a Spark streaming micro-batch.                |
| `check_stream_equivalence.py` | Compare streaming alerts with the replay at each tick.             |
| `build_features.py`           | Estimate account ages and build month-end features.                |
| `sample_takedown.py`          | Check uniformly sampled repositories within each stratum.          |
| `train_model.py`              | Fit month-end models using campaign or disappearance labels.       |
| `evaluate_model.py`           | Compare scores on the samples and save repository risk.            |
| `evaluate_online_takedown.py` | Evaluate alerts against disappearances in both time windows.       |
| `replay_snapshots.py`         | Save hourly candidates and verify first rule alerts.               |
| `build_split.py`              | Assign repositories to TRAIN or EVAL by group or owner.            |
| `train_teacher.py`            | Fit a month-end teacher on observed TRAIN outcomes.                |
| `train_student.py`            | Use TRAIN folds to select and fit the hourly detector.             |
| `evaluate_student.py`         | Estimate held-out performance from sampled status checks.          |
| `check_full_eval.py`          | Obtain missing GitHub outcomes for the full EVAL window.           |
| `evaluate_full.py`            | Recompute metrics on every eligible EVAL repository.               |
| `compare_label_sources.py`    | Compare ways to label unchecked TRAIN repositories.                |
| `rule_sensitivity.py`         | Select rule thresholds on TRAIN and evaluate the grid on EVAL.     |
| `robustness_checks.py`        | Vary teacher features and rule thresholds and compare alert times. |
| `new_month_test.py`           | Apply the frozen July models and rules to another month.           |
| `bench_scaling.py`            | Time the lockstep edge search at a chosen core count.              |
| `ingest_text.py`              | Extract and consolidate repository text for evidence cards.        |
| `build_cards.py`              | Generate reviewed-set cards and check their citations.             |
| `evaluate_cards.py`           | Audit grounding, detector removal and injection trials.            |
| `check_display_status.py`     | Fill in GitHub status for dashboard alerts.                        |
| `build_display_cards.py`      | Precompute missing cards for flagged repositories.                 |
| `check_card_coverage.py`      | Count flagged repositories with a valid stored card.               |
| `serve.py`                    | Serve the API and dashboard together.                              |

### Reproduce July

Use Bash and a fresh external `STARSENTRY_DATA` directory with the StarScout
package extracted to `labels/StarScout/data/`. Several scripts protect existing
outputs. GitHub checks make live requests, so their outcomes reflect the date of
the run. Windows streaming needs Hadoop winutils and hadoop.dll. Card generation
uses a signed-in Claude CLI by default. Resume `check_full_eval.py` until all
eligible repositories have an answer before running `evaluate_full.py`.

```bash
python scripts/ingest_gharchive.py --start 2024-07-01 --end 2024-07-31 --out "$STARSENTRY_DATA/events" --workers 8 > "$STARSENTRY_DATA/ingest.log"
python scripts/build_tables.py
python scripts/run_baseline.py
python scripts/run_graph.py --stage edges > "$STARSENTRY_DATA/graph_edges.log"
python scripts/run_graph.py --stage features
python scripts/check_takedown.py --n 150
python scripts/replay.py --start 2024-07-08 --end 2024-07-31
python scripts/evaluate_online.py
python scripts/check_takedown.py --online --n 150
python scripts/check_stream_equivalence.py --date 2024-07-10 --hours 6
python scripts/stream_structured.py --date 2024-07-10
python scripts/check_stream_equivalence.py --date 2024-07-10 --hours 24 --sink-only --sink "$STARSENTRY_DATA/results/stream_alerts_2024-07-10.jsonl"
python scripts/build_features.py > "$STARSENTRY_DATA/features.log"
python scripts/sample_takedown.py --split test --n 2000
python scripts/sample_takedown.py --split tune --n 3000
python scripts/sample_takedown.py --split small --n 1000
python scripts/train_model.py
python scripts/train_model.py --label takedown
python scripts/evaluate_model.py
python scripts/evaluate_online_takedown.py
python scripts/replay_snapshots.py
python scripts/build_split.py
python scripts/train_teacher.py
python scripts/train_student.py --threads 5
python scripts/evaluate_student.py
python scripts/check_full_eval.py
python scripts/evaluate_full.py --threads 5
python scripts/compare_label_sources.py --threads 5
python scripts/rule_sensitivity.py
python scripts/robustness_checks.py --threads 5
python scripts/bench_scaling.py --cores 8
python scripts/ingest_text.py --start 2024-07-01 --end 2024-07-31 --workers 8
python scripts/ingest_text.py --consolidate
python scripts/build_cards.py --set eval --workers 4
python scripts/build_cards.py --set eval --variant no-detectors --workers 4
python scripts/build_cards.py --set eval --variant injection
python scripts/evaluate_cards.py
python scripts/check_display_status.py
python scripts/build_display_cards.py
python scripts/check_card_coverage.py
```

### Evaluate August

After the July run, keep its data directory intact. In the same Bash session,
point `STARSENTRY_DATA` at a new directory for August. The following commands
read the July training data and settings and write outputs to the August directory.
The status check makes live requests to GitHub and can resume after an interruption.

```bash
JULY_DATA="$STARSENTRY_DATA"
export STARSENTRY_DATA="${JULY_DATA%/}_2024_08"
mkdir -p "$STARSENTRY_DATA"
python scripts/ingest_gharchive.py --start 2024-08-01 --end 2024-08-31 --out "$STARSENTRY_DATA/events" --workers 8
python scripts/build_tables.py --start 2024-08-01 --end 2024-08-31
python scripts/new_month_test.py ages --train-data "$JULY_DATA"
python scripts/new_month_test.py replay --start 2024-08-08 --end 2024-08-31
python scripts/new_month_test.py population --month-start 2024-08-01 --replay-start 2024-08-08
python scripts/new_month_test.py check --min-stars 50 --threads 4
python scripts/new_month_test.py evaluate --train-data "$JULY_DATA" --threads 5
```

The evaluation writes `results/new_month_test.json` under the August directory.
Set `STARSENTRY_DATA` back to `"$JULY_DATA"` before opening the July dashboard.

## Tests

Run `python -m pytest tests` from the repository root. The suite has 25 tests.
The test environment used Windows, Python 3.11, JDK 17 and Spark 3.5.3.

## Data sources

[GH Archive](https://www.gharchive.org/) provides hourly public GitHub events.
The [StarScout replication package](https://zenodo.org/records/17009694)
supplies campaign labels and account profiles (CC BY 4.0).
