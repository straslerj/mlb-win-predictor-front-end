import boto3
import os
import threading
import time
import warnings

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import psycopg2
import requests

warnings.filterwarnings("ignore")

from flask import Flask, abort, render_template
from helper_dicts import logo_dict, file_name_dict, team_name_dict
import mlb_state

app = Flask(__name__)
config_file_path = "config.env"
if os.path.exists(config_file_path):
    # Read environment variables from the file
    with open(config_file_path, "r") as file:
        for line in file:
            if not line.startswith("#") and "=" in line:
                key, value = line.strip().split("=", 1)
                os.environ[key.strip()] = value.strip()

MODEL_ACCESS_KEY_ID = os.getenv("MODEL_ACCESS_KEY_ID")
MODEL_SECRET_ACCESS_KEY = os.getenv("MODEL_SECRET_ACCESS_KEY")
LOGS_ENDPOINT_URL = os.getenv("LOGS_ENDPOINT_URL")
MODEL_BUCKET = os.getenv("MODEL_BUCKET")
PSQL_CONNECTION_STRING = os.getenv("PSQL_CONNECTION_STRING")
TABLE_NAME = os.getenv("MLB_DB_TABLE_NAME")

s3 = boto3.resource(
    service_name="s3",
    aws_access_key_id=MODEL_ACCESS_KEY_ID,
    aws_secret_access_key=MODEL_SECRET_ACCESS_KEY,
    endpoint_url=LOGS_ENDPOINT_URL,
)
bucket = s3.Bucket(MODEL_BUCKET)

# The model and its rating state (Elo, player hitting totals, recent lineups) are one JSON
# object. The nightly job in mlb-win-predictor (src/function.py) uploads a new one each day,
# so re-check the bucket periodically instead of only at start-up.
MODEL_REFRESH_SECONDS = 3600
_model_lock = threading.Lock()
_model_cache = {"loaded_at": 0, "key": None, "model": None, "state": None}


def get_model():
    with _model_lock:
        if time.time() - _model_cache["loaded_at"] > MODEL_REFRESH_SECONDS or _model_cache["model"] is None:
            keys = [o.key for o in bucket.objects.all() if o.key.endswith(".json")]
            latest = max(keys)
            if latest != _model_cache["key"]:
                model, state = mlb_state.loads(bucket.Object(latest).get()["Body"].read().decode())
                _model_cache.update(key=latest, model=model, state=state)
            _model_cache["loaded_at"] = time.time()
        return _model_cache["model"], _model_cache["state"]


def create_db_connection():
    return psycopg2.connect(PSQL_CONNECTION_STRING)


_date_cache = {}  # game_id -> "YYYY-MM-DD" (fallback when the table has no game_date column yet)
_tomorrow_cache = {"at": 0, "date": None, "games": []}
HIDDEN_GAME_TYPES = ("S", "E")  # spring training, exhibitions
ORIGINAL_MODEL_LAST_SEASON = 2026  # predictions up to here came from the original pitcher-only model


def eastern_today():
    return datetime.now(ZoneInfo("America/New_York")).date()


def lookup_dates(ids):
    """Fallback only: get game dates from the MLB API for ids not yet known."""
    todo = [i for i in ids if i not in _date_cache]

    def chunk(c):
        j = requests.get(
            f"{mlb_state.API}/schedule",
            params={"sportId": 1, "gamePks": ",".join(map(str, c))},
            timeout=60,
        ).json()
        return {g["gamePk"]: g["officialDate"] for d in j.get("dates", []) for g in d["games"]}

    chunks = [todo[i : i + 40] for i in range(0, len(todo), 40)]
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(chunk, chunks):
            _date_cache.update(r)
    return _date_cache


def pitcher_stats(session, pitcher):
    """Season stats for a probable pitcher, in the same units the model was trained on."""
    empty = {"innings_pitched": None, "era": None, "whip": None, "k_bb_diff": None}
    if not pitcher:
        return empty
    try:
        j = session.get(
            f"{mlb_state.API}/people/{pitcher['id']}/stats",
            params={"stats": "season", "group": "pitching", "season": eastern_today().year, "sportId": 1},
            timeout=20,
        ).json()
        st = j["stats"][0]["splits"][0]["stat"]
        bf = float(st["battersFaced"])
        return {
            "innings_pitched": float(st["inningsPitched"]),
            "era": float(st["era"]),
            "whip": float(st["whip"]),
            "k_bb_diff": (float(st["strikeOuts"]) - float(st["baseOnBalls"])) / bf if bf else None,
        }
    except Exception:
        return empty


def tomorrows_games():
    """Predictions for tomorrow's games, built live from the MLB schedule (nothing is written to the DB).
    Posted lineups are used when both are available; otherwise Elo + probable starters only."""
    day = eastern_today() + timedelta(days=1)
    if _tomorrow_cache["date"] == day and time.time() - _tomorrow_cache["at"] < 900:
        return day, _tomorrow_cache["games"]
    model, state = get_model()
    session = requests.Session()
    games = []
    try:
        j = session.get(
            f"{mlb_state.API}/schedule",
            params={"sportId": 1, "date": day.isoformat(), "hydrate": "probablePitcher"},
            timeout=30,
        ).json()
        for d in j.get("dates", []):
            for g in d["games"]:
                if g["gameType"] in HIDDEN_GAME_TYPES:
                    continue
                home, away = g["teams"]["home"], g["teams"]["away"]
                row = {}
                for side, t in (("home", home), ("away", away)):
                    for k, v in pitcher_stats(session, t.get("probablePitcher")).items():
                        row[f"{side}_pitcher_{k}"] = v
                try:
                    box = mlb_state.fetch_box(session, g["gamePk"])
                    home_order, away_order = box["home"]["order"], box["away"]["order"]
                except Exception:
                    home_order, away_order = [], []
                have_lineups = bool(home_order and away_order)
                prob = model.home_win_prob(
                    state.game_features(
                        home["team"]["id"], away["team"]["id"], day.year,
                        home_order if have_lineups else [], away_order if have_lineups else [], row,
                    )
                )
                hid, aid = home["team"]["id"], away["team"]["id"]
                games.append(
                    {
                        "team1": home["team"]["name"],
                        "team2": away["team"]["name"],
                        "team1_logo": logo_dict[file_name_dict[hid]] if hid in file_name_dict else "",
                        "team2_logo": logo_dict[file_name_dict[aid]] if aid in file_name_dict else "",
                        "pitcher1": (home.get("probablePitcher") or {}).get("fullName", "TBD"),
                        "pitcher2": (away.get("probablePitcher") or {}).get("fullName", "TBD"),
                        "prediction": home["team"]["name"] if prob >= 0.5 else away["team"]["name"],
                        "confidence": int(round(100 * max(prob, 1 - prob))),
                        "lineups": have_lineups,
                        "time": g.get("gameDate", ""),
                        "preview": f"https://www.mlb.com/news/gamepreview-{g['gamePk']}",
                    }
                )
    except Exception as e:
        print(f"Could not build tomorrow's games: {e}")
        return day, _tomorrow_cache["games"] if _tomorrow_cache["date"] == day else []
    _tomorrow_cache.update(at=time.time(), date=day, games=games)
    return day, games


def pretty_date(iso):
    d = datetime.strptime(iso, "%Y-%m-%d")
    return d.strftime("%A, %B ") + str(d.day)


def load_seasons():
    conn = create_db_connection()
    cursor = conn.cursor()
    cursor.execute(f"select * from {TABLE_NAME} where predicted_winner is not null;")
    df = pd.DataFrame(cursor.fetchall(), columns=[d[0] for d in cursor.description])
    conn.close()

    if "game_type" in df.columns:
        df = df[~df["game_type"].isin(HIDDEN_GAME_TYPES)]
    if "game_date" in df.columns and df["game_date"].notna().all():
        dates = {r.game_id: str(r.game_date) for r in df.itertuples()}
    else:
        known = lookup_dates([int(g) for g in df["game_id"]])
        dates = {g: known.get(int(g)) for g in df["game_id"]}

    seasons = {}
    correct = attempted = pending = 0
    for row in df.to_dict("records"):
        iso = dates.get(row["game_id"])
        if not iso:
            continue
        future_game = pd.isna(row["winning_team"])
        game = {
            "team1": row["home_team_name"],
            "team2": row["away_team_name"],
            "prediction": row["home_team_name"] if row["predicted_winner"] == 1 else row["away_team_name"],
            "actual_winner": team_name_dict[row["winning_team"]] if not future_game else "TBD",
            "team1_logo": logo_dict[file_name_dict[row["home_team_id"]]],
            "team2_logo": logo_dict[file_name_dict[row["away_team_id"]]],
            "box": (
                f"https://www.mlb.com/video/game/{row['game_id']}"
                if not future_game
                else f"https://www.mlb.com/news/gamepreview-{row['game_id']}"
            ),
        }
        game["correct"] = (not future_game) and game["actual_winner"] == game["prediction"]
        attempted += 1
        pending += future_game
        correct += game["correct"]
        season = seasons.setdefault(iso[:4], {"correct": 0, "resolved": 0, "dates": {}})
        day = season["dates"].setdefault(iso, {"iso": iso, "label": pretty_date(iso), "correct": 0, "resolved": 0, "games": []})
        day["games"].append(game)
        if not future_game:
            season["resolved"] += 1
            day["resolved"] += 1
            season["correct"] += game["correct"]
            day["correct"] += game["correct"]

    season_list = []
    for year in sorted(seasons, reverse=True):
        s = seasons[year]
        s["year"] = year
        s["original_model"] = int(year) <= ORIGINAL_MODEL_LAST_SEASON
        s["percent"] = int(round(100 * s["correct"] / s["resolved"])) if s["resolved"] else None
        s["dates"] = sorted(s["dates"].values(), key=lambda d: d["iso"], reverse=True)
        season_list.append(s)

    return season_list, correct, attempted, pending


@app.route("/")
def display_games():
    try:
        predict_games()
    except psycopg2.OperationalError as e:
        print(f"Database connection failed: {e}")
        return render_template("explanation.html")

    season_list, correct, attempted, pending = load_seasons()
    resolved = attempted - pending
    tomorrow_date, tomorrow = tomorrows_games()
    return render_template(
        "index.html",
        seasons=season_list,
        tomorrow=tomorrow,
        tomorrow_label=pretty_date(tomorrow_date.isoformat()),
        correct_percent=int(100 * correct / resolved) if resolved else 0,
        games_attempted=attempted,
        predictions_to_be_made=pending,
    )


@app.route("/season/<year>")
def display_season(year):
    """HTML fragment with one season's dates; loaded on demand when a past season is expanded."""
    season_list, *_ = load_seasons()
    season = next((x for x in season_list if x["year"] == year), None)
    if season is None:
        abort(404)
    return render_template("_season_days.html", season=season)


@app.route("/about")
def display_about():
    model, _ = get_model()
    return render_template("about.html", meta=model.meta, features=model.features)


def predict_games():
    """Predicts every game that has not been resolved and has not started yet.

    Games are re-predicted on each visit until first pitch so the posted lineups get used;
    once a game starts (or finishes) its prediction is frozen.
    """
    model, state = get_model()

    conn = create_db_connection()
    cursor = conn.cursor()
    cursor.execute(f"select * from {TABLE_NAME} where winning_team is null")
    columns = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(cursor.fetchall(), columns=columns)
    if df.empty:
        conn.close()
        return

    session = requests.Session()
    ids = [int(g) for g in df["game_id"]]

    # Only games that have not started
    not_started = set(ids)
    try:
        j = session.get(
            f"{mlb_state.API}/schedule",
            params={"sportId": 1, "gamePks": ",".join(map(str, ids))},
            timeout=30,
        ).json()
        not_started = {
            g["gamePk"]
            for day in j.get("dates", [])
            for g in day["games"]
            if g["status"]["abstractGameState"] == "Preview"
        }
        years = {g["gamePk"]: int(g["officialDate"][:4]) for day in j.get("dates", []) for g in day["games"]}
    except Exception as e:
        print(f"Could not check game status ({e}); predicting all unresolved games.")
        years = {}

    for row in df.to_dict("records"):
        game_id = int(row["game_id"])
        if game_id not in not_started or row.get("game_type") in HIDDEN_GAME_TYPES:
            continue
        try:
            box = mlb_state.fetch_box(session, game_id)
        except Exception as e:
            print(f"No lineup for {game_id} yet ({e})")
            box = {"home": {"order": []}, "away": {"order": []}}
        year = years.get(game_id, pd.Timestamp.now().year)
        feats = state.game_features(
            int(row["home_team_id"]),
            int(row["away_team_id"]),
            year,
            box["home"]["order"],
            box["away"]["order"],
            row,
        )
        home_win_prob = model.home_win_prob(feats)
        cursor.execute(
            f"UPDATE {TABLE_NAME} SET predicted_winner = %s WHERE game_id = %s",
            (1 if home_win_prob >= 0.5 else 0, game_id),
        )
        print(f"{game_id}: home win probability {home_win_prob:.3f} (lineups: {bool(box['home']['order'])})")

    conn.commit()
    conn.close()


if __name__ == "__main__":
    app.run(debug=True)
