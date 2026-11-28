# Made by AI
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


PROJECT_DIR = Path(__file__).resolve().parents[2]
UTC = timezone.utc
ZURICH = ZoneInfo("Europe/Zurich")


def read_rows(filename):
    with (PROJECT_DIR / "data" / "raw" / filename).open(newline="") as file:
        return list(csv.DictReader(file))


def read_status():
    path = PROJECT_DIR / "data" / "update_status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def session_start(row, date_column, time_column):
    if not row[date_column] or not row[time_column]:
        return None
    return datetime.fromisoformat(
        f"{row[date_column]}T{row[time_column]}"
    ).replace(tzinfo=UTC)


def due_updates(now=None):
    now = now or datetime.now(UTC)
    status = read_status()
    due = []

    for race in read_rows("f1db-races.csv"):
        if int(race["year"]) != now.year:
            continue

        race_start = session_start(race, "date", "time")
        if race_start is None:
            continue

        qualifying = session_start(race, "qualifyingDate", "qualifyingTime")
        local_race = race_start.astimezone(ZURICH)
        monday = (local_race + timedelta(days=7 - local_race.weekday())).replace(
            hour=8, minute=0, second=0, microsecond=0
        )

        # allow time for the session and publication of qualifying results
        events = [("monday", monday, monday + timedelta(days=3), 24)]
        if qualifying is not None:
            events.append(("qualifying", qualifying + timedelta(hours=2), race_start, 6))

        for kind, first_attempt, deadline, retry_hours in events:
            key = f"{race['id']}:{kind}"
            previous = status.get(key, {})
            attempts = previous.get("attempts", 0)
            if previous.get("complete") or attempts >= 2:
                continue

            # retry missing data once after the previous attempt
            next_attempt = first_attempt
            if attempts:
                next_attempt = datetime.fromisoformat(
                    previous["last_attempt"]
                ) + timedelta(hours=retry_hours)

            if next_attempt <= now < deadline:
                due.append((key, kind, race))

    return due


def update_complete(kind, race):
    race_id = int(race["id"])
    if kind == "qualifying":
        folder = (
            PROJECT_DIR / "data" / "predictions" / race["year"]
            / race["grandPrixId"] / "post"
        )
        metadata_path = folder / "metadata.json"
        if not metadata_path.exists() or not (folder / "prediction.csv").exists():
            return False
        metadata = json.loads(metadata_path.read_text())
        return metadata.get("race_id") == race_id and metadata.get("mode") == "post"

    # wait for race results and both official championship standings
    return all(
        any(int(row["raceId"]) == race_id for row in read_rows(filename))
        for filename in [
            "f1db-races-race-results.csv",
            "f1db-races-driver-standings.csv",
            "f1db-races-constructor-standings.csv",
        ]
    )


def main(now=None):
    now = now or datetime.now(UTC)
    due = due_updates(now)
    if not due:
        print("No update is due")
        return

    # load the existing runner only when an update is needed
    from data.run_update import run_script

    run_script("data/run_update.py")
    if any(kind == "monday" for _, kind, _ in due):
        run_script(
            "models/backtest_races.py",
            "--start-year", "2020",
            "--end-year", str(now.year),
        )

    # remember attempts so hourly checks do not repeat completed updates
    status = read_status()
    for key, kind, race in due:
        complete = update_complete(kind, race)
        status[key] = {
            "attempts": status.get(key, {}).get("attempts", 0) + 1,
            "last_attempt": now.isoformat(),
            "complete": complete,
        }
        result = "complete" if complete else "waiting for source data"
        print(f"{race['year']} round {race['round']} {kind}: {result}")

    path = PROJECT_DIR / "data" / "update_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    if "--check" in sys.argv:
        print("true" if due_updates() else "false")
    else:
        main()
