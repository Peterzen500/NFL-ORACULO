"""NFL Slate Lab: Streamlit app para calendario, métricas, clima y proyecciones.

Instalación:
    pip install streamlit nflreadpy polars pandas numpy requests plotly
Ejecución:
    streamlit run app_nfl.py
"""

from __future__ import annotations

import math
import base64
import io
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
import nflreadpy as nfl
import plotly.express as px
import plotly.graph_objects as go


APP_TITLE = "NFL Slate Lab"
MARKET_LABELS = {"Moneyline": "Ganador del partido", "Spread": "Hándicap", "Total": "Total de puntos"}
HALF_LIFE_WEEKS = 2
N_SIMULATIONS = 50_000
WIND_LIMIT_KMH = 24.0
WEATHER_PASS_PENALTY_EPA = 0.025
EPA_REGRESSION_TO_MEAN = 0.15
SEASON_WEIGHT = 0.60
RECENT_WEIGHT = 0.40
RECENT_WEEKS = 4
PLAYS_PER_TEAM = 60
BASELINE_POINTS = 22.5
HOME_FIELD_POINTS = 1.5
MARGIN_SD = 13.5
SCORE_SD = MARGIN_SD / math.sqrt(2)
PACE_SD = 2.0
MAX_CALIBRATED_PROBABILITY = 0.78
CALIBRATION_TEMPERATURE = 0.43
EASTERN = ZoneInfo("America/New_York")

STADIUMS = {
    # Abreviatura: latitud, longitud, zona horaria. Los techos y nombres
    # oficiales se toman de load_schedules() para el juego correspondiente.
    "ARI": (33.5276, -112.2626, "America/Phoenix"),
    "ATL": (33.7554, -84.4008, "America/New_York"),
    "BAL": (39.2780, -76.6227, "America/New_York"),
    "BUF": (42.7738, -78.7870, "America/New_York"),
    "CAR": (35.2258, -80.8528, "America/New_York"),
    "CHI": (41.8623, -87.6167, "America/Chicago"),
    "CIN": (39.0954, -84.5160, "America/New_York"),
    "CLE": (41.5061, -81.6995, "America/New_York"),
    "DAL": (32.7473, -97.0945, "America/Chicago"),
    "DEN": (39.7439, -105.0201, "America/Denver"),
    "DET": (42.3400, -83.0456, "America/Detroit"),
    "GB": (44.5013, -88.0622, "America/Chicago"),
    "HOU": (29.6847, -95.4107, "America/Chicago"),
    "IND": (39.7601, -86.1639, "America/Indiana/Indianapolis"),
    "JAX": (30.3239, -81.6373, "America/New_York"),
    "KC": (39.0489, -94.4839, "America/Chicago"),
    "LA": (33.9535, -118.3392, "America/Los_Angeles"),
    "LAC": (33.9535, -118.3392, "America/Los_Angeles"),
    "LV": (36.0909, -115.1833, "America/Los_Angeles"),
    "MIA": (25.9580, -80.2389, "America/New_York"),
    "MIN": (44.9738, -93.2581, "America/Chicago"),
    "NE": (42.0909, -71.2643, "America/New_York"),
    "NO": (29.9511, -90.0812, "America/Chicago"),
    "NYG": (40.8135, -74.0745, "America/New_York"),
    "NYJ": (40.8135, -74.0745, "America/New_York"),
    "PHI": (39.9008, -75.1675, "America/New_York"),
    "PIT": (40.4468, -80.0158, "America/New_York"),
    "SEA": (47.5952, -122.3316, "America/Los_Angeles"),
    "SF": (37.4033, -121.9694, "America/Los_Angeles"),
    "TB": (27.9759, -82.5033, "America/New_York"),
    "TEN": (36.1665, -86.7713, "America/Chicago"),
    "WAS": (38.9077, -76.8645, "America/New_York"),
}

TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}
NAME_TO_TEAM = {v: k for k, v in TEAM_NAMES.items()}
ESPN_TEAM_IDS = {
    "ARI": 22, "ATL": 1, "BAL": 33, "BUF": 2, "CAR": 29, "CHI": 3,
    "CIN": 4, "CLE": 5, "DAL": 6, "DEN": 7, "DET": 8, "GB": 9,
    "HOU": 34, "IND": 11, "JAX": 30, "KC": 12, "LA": 14, "LAC": 24,
    "LV": 13, "MIA": 15, "MIN": 16, "NE": 17, "NO": 18, "NYG": 19,
    "NYJ": 20, "PHI": 21, "PIT": 23, "SEA": 26, "SF": 25, "TB": 27,
    "TEN": 10, "WAS": 28,
}
TEAM_ABBR_ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "GNB": "GB", "NWE": "NE",
                     "NOR": "NO", "SFO": "SF", "TBB": "TB", "OAK": "LV", "SD": "LAC", "STL": "LA"}
UNAVAILABLE_STATUS_TERMS = ("out", "injured reserve", "doubtful", "suspended")


st.set_page_config(page_title=APP_TITLE, page_icon="🏈", layout="wide")


@st.cache_data(ttl=7200, show_spinner="Cargando calendario NFL…")
def load_schedule_rows() -> list[dict]:
    df = nfl.load_schedules()
    return df.to_dicts()


@st.cache_data(ttl=7200, show_spinner="Descargando jugada por jugada…")
def load_pbp_rows(season: int) -> list[dict]:
    return nfl.load_pbp(seasons=season).to_dicts()


@st.cache_data(ttl=7200, show_spinner="Cargando perfiles históricos de cierres…")
def load_garbage_profile_rows(season: int) -> list[dict]:
    profile_seasons = list(range(max(1999, season - 3), season + 1))
    return nfl.load_pbp(seasons=profile_seasons).to_dicts()


@st.cache_data(ttl=7200, show_spinner="Descargando estadísticas semanales de jugadores…")
def load_player_rows(season: int) -> list[dict]:
    return nfl.load_player_stats(seasons=season, summary_level="week").to_dicts()


@st.cache_data(ttl=7200, show_spinner="Descargando participación en jugadas…")
def load_snap_rows(season: int) -> tuple[list[dict], str | None]:
    try:
        return nfl.load_snap_counts(seasons=season).to_dicts(), None
    except Exception as exc:
        return [], f"No se pudo cargar participación por jugadas: {exc}"


@st.cache_data(ttl=7200, show_spinner="Consultando el reporte de lesiones…")
def load_injury_rows(season: int) -> tuple[list[dict], str | None]:
    try:
        return nfl.load_injuries(seasons=season).to_dicts(), None
    except Exception as exc:
        return [], f"Reporte de lesiones no disponible todavía: {exc}"


def _espn_team_abbr(value) -> str:
    if isinstance(value, dict):
        abbreviation = str(value.get("abbreviation") or value.get("abbr") or value.get("shortDisplayName") or "").upper()
    else:
        abbreviation = str(value or "").upper()
    return TEAM_ABBR_ALIASES.get(abbreviation, abbreviation)


def _parse_espn_injuries(payload: dict) -> list[dict]:
    """Aplana los formatos anidados de lesiones que entrega ESPN."""
    records = []

    def walk(node, team_hint=""):
        if isinstance(node, list):
            for item in node:
                walk(item, team_hint)
            return
        if not isinstance(node, dict):
            return
        team = _espn_team_abbr(node.get("team")) or _espn_team_abbr(node.get("teamAbbreviation")) or team_hint
        athlete = node.get("athlete") or node.get("player") or {}
        if not isinstance(athlete, dict):
            athlete = {}
        status = (node.get("status") or node.get("injuryStatus") or node.get("designation")
                  or node.get("availability") or athlete.get("status") or "")
        if isinstance(status, dict):
            status = status.get("name") or status.get("description") or status.get("type") or ""
        name = (athlete.get("displayName") or athlete.get("fullName") or athlete.get("name")
                or node.get("displayName") or node.get("fullName") or node.get("name") or "")
        player_id = str(athlete.get("id") or node.get("athleteId") or node.get("playerId") or "")
        if name and status:
            records.append({"team": team, "name": str(name), "player_id": player_id, "status": str(status)})
        for key, value in node.items():
            next_team = team
            if key.lower() in {"team", "teaminfo"}:
                next_team = _espn_team_abbr(value) or team
            walk(value, next_team)

    walk(payload)
    unique = {}
    for row in records:
        key = (row["team"], row["player_id"], row["name"].casefold(), row["status"].casefold())
        unique[key] = row
    return list(unique.values())


@st.cache_data(ttl=1800, show_spinner="Consultando lesiones actuales de ESPN…")
def load_espn_injury_rows(teams: tuple[str, ...]) -> tuple[list[dict], str | None]:
    """Consulta el endpoint público de ESPN; usa informes por equipo si el global falla."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; NFLSlateLab/1.0)"}
    errors = []
    all_rows = []
    try:
        response = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
            headers=headers, timeout=20,
        )
        response.raise_for_status()
        all_rows = _parse_espn_injuries(response.json())
    except (requests.RequestException, ValueError) as exc:
        errors.append(f"ESPN NFL lesiones: {exc}")

    # El endpoint global puede responder vacío fuera de la temporada. En ese caso
    # se intenta la ruta pública por equipo solo para los clubes de la jornada.
    missing = list(teams) if not all_rows else []
    if missing:
        for team in missing:
            try:
                response = requests.get(
                    f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{ESPN_TEAM_IDS[team]}/injuries",
                    headers=headers, timeout=15,
                )
                response.raise_for_status()
                payload = response.json()
                team_rows = _parse_espn_injuries(payload)
                for row in team_rows:
                    row["team"] = row.get("team") or team
                all_rows.extend(team_rows)
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"ESPN {team}: {exc}")
    return all_rows, "; ".join(errors) if errors else None


@st.cache_data(ttl=900, show_spinner=False)
def load_odds(api_key: str) -> tuple[list[dict], str | None, str]:
    downloaded_at = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
    if not api_key:
        return [], None, downloaded_at
    url = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl/odds"
    try:
        response = requests.get(
            url,
            headers={"x-api-key": api_key},
            params={"regions": "us", "markets": "h2h,spreads,totals", "oddsFormat": "american"},
            timeout=25,
        )
        if response.status_code >= 400:
            downloaded_at = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
            return [], f"The Odds API respondió {response.status_code}: {response.text[:250]}", downloaded_at
        payload = response.json()
        downloaded_at = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
        return payload, None, downloaded_at
    except requests.RequestException as exc:
        downloaded_at = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
        return [], f"No se pudo consultar The Odds API: {exc}", downloaded_at


@st.cache_data(ttl=3600, show_spinner=False)
def load_player_prop_odds(api_key: str, events: tuple[tuple[str, str], ...]) -> tuple[list[dict], list[str], str]:
    """Fetch player props per event; unavailable markets are skipped safely."""
    fetched_at = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
    if not api_key or not events:
        return [], [], fetched_at
    market_keys = "player_anytime_td,player_pass_yds,player_rush_yds,player_reception_yds,player_receptions"
    payloads, errors = [], []
    for game_id, event_id in events:
        url = f"https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events/{event_id}/odds"
        try:
            response = requests.get(
                url, headers={"x-api-key": api_key},
                params={"regions": "us", "markets": market_keys, "oddsFormat": "american"},
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            payload["_game_id"] = game_id
            payloads.append(payload)
        except (requests.RequestException, ValueError) as exc:
            errors.append(f"{game_id}: {exc}")
    fetched_at = datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")
    return payloads, errors, fetched_at


def as_float(value, default=None):
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def kickoff_et(game: dict) -> datetime | None:
    day = game.get("gameday")
    if not day:
        return None
    try:
        parsed_day = date.fromisoformat(str(day)[:10])
        raw_time = str(game.get("gametime") or "13:00")[:5]
        parsed_time = time.fromisoformat(raw_time)
        return datetime.combine(parsed_day, parsed_time, tzinfo=EASTERN)
    except (ValueError, TypeError):
        return None


def current_nfl_season(now: datetime | None = None) -> int:
    current = now or datetime.now(EASTERN)
    return current.year if current.month >= 8 else current.year - 1


def find_current_slate(schedule: list[dict]) -> tuple[int | None, str | None, list[dict]]:
    now = datetime.now(EASTERN)
    this_year = current_nfl_season(now)
    seasons = [int(g["season"]) for g in schedule if g.get("season") is not None and int(g["season"]) <= this_year]
    if not seasons:
        return None, None, []
    season = max(seasons)
    games = [g for g in schedule if int(g.get("season") or 0) == season]
    future = []
    for g in games:
        start = kickoff_et(g)
        no_score = g.get("home_score") is None and g.get("away_score") is None
        if start and start > now and no_score:
            future.append((start, g))
    if not future:
        return season, None, []
    future.sort(key=lambda x: x[0])
    first = future[0][1]
    current_type = str(first.get("game_type") or "REG")
    current_week = int(first.get("week") or 0)
    slate = [
        {**g, "_kickoff": kickoff_et(g)}
        for start, g in future
        if str(g.get("game_type") or "REG") == current_type and int(g.get("week") or 0) == current_week
    ]
    slate.sort(key=lambda g: (g.get("_kickoff") or now, str(g.get("away_team"))))
    return season, current_type, slate


def calibrate_score_model(schedule: list[dict], season: int) -> dict:
    """Sequential out-of-sample score calibration from completed regular-season games."""
    games = [
        game for game in schedule
        if int(game.get("season") or 0) == season
        and str(game.get("game_type") or "REG") == "REG"
        and game.get("home_score") is not None and game.get("away_score") is not None
    ]
    games.sort(key=lambda game: (str(game.get("gameday") or ""), str(game.get("gametime") or "")))
    history, residuals = {}, []
    league_scores = []
    for game in games:
        home, away = str(game.get("home_team") or ""), str(game.get("away_team") or "")
        if not home or not away:
            continue
        home_actual, away_actual = float(game["home_score"]), float(game["away_score"])
        league_avg = float(np.mean(league_scores)) if league_scores else BASELINE_POINTS
        home_hist, away_hist = history.get(home, {"pf": [], "pa": []}), history.get(away, {"pf": [], "pa": []})
        home_off = float(np.mean(home_hist["pf"])) if home_hist["pf"] else league_avg
        home_def = float(np.mean(home_hist["pa"])) if home_hist["pa"] else league_avg
        away_off = float(np.mean(away_hist["pf"])) if away_hist["pf"] else league_avg
        away_def = float(np.mean(away_hist["pa"])) if away_hist["pa"] else league_avg
        home_pred = BASELINE_POINTS + 0.45 * (home_off - league_avg) + 0.45 * (away_def - league_avg) + HOME_FIELD_POINTS
        away_pred = BASELINE_POINTS + 0.45 * (away_off - league_avg) + 0.45 * (home_def - league_avg)
        residuals.extend((home_actual - home_pred, away_actual - away_pred))
        history.setdefault(home, {"pf": [], "pa": []})
        history.setdefault(away, {"pf": [], "pa": []})
        history[home]["pf"].append(home_actual)
        history[home]["pa"].append(away_actual)
        history[away]["pf"].append(away_actual)
        history[away]["pa"].append(home_actual)
        league_scores.extend((home_actual, away_actual))
    if len(residuals) < 8:
        return {"mae": None, "bias": 0.0, "score_sd": SCORE_SD, "games": len(residuals) // 2}
    residuals = np.asarray(residuals, dtype=float)
    bias = float(np.mean(residuals))
    mae = float(np.mean(np.abs(residuals)))
    calibrated_sd = float(np.clip(np.sqrt(np.mean((residuals - bias) ** 2)), 7.5, 13.5))
    return {"mae": mae, "bias": bias, "score_sd": calibrated_sd, "games": len(residuals) // 2}


def local_calibration_path() -> Path:
    return Path(__file__).resolve().parent / "historial_calibracion.csv"


def github_contents_url(repo: str) -> str:
    owner_repo = "/".join(part for part in str(repo or "").strip().strip("/").split("/") if part)
    if len(owner_repo.split("/")) != 2:
        raise ValueError("GITHUB_REPO debe tener el formato usuario/repositorio.")
    return f"https://api.github.com/repos/{owner_repo}/contents/historial_calibracion.csv"


@st.cache_data(ttl=86400, show_spinner=False)
def load_calibration_history(repo: str, token: str) -> tuple[list[dict], str | None]:
    """Read persisted calibration from GitHub (cached daily), with local fallback."""
    local_file = local_calibration_path()
    if repo:
        try:
            headers = {"Accept": "application/vnd.github+json"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            response = requests.get(github_contents_url(repo), headers=headers, timeout=15)
            if response.status_code == 200:
                content = base64.b64decode(response.json().get("content", "")).decode("utf-8")
                frame = pd.read_csv(io.StringIO(content))
                return frame.to_dict("records"), None
            if response.status_code != 404:
                response.raise_for_status()
        except Exception as exc:
            if local_file.exists():
                try:
                    return pd.read_csv(local_file).to_dict("records"), f"No se pudo leer GitHub; se usó el historial local ({exc})."
                except Exception:
                    pass
            return [], f"No se pudo leer historial_calibracion.csv desde GitHub ({exc})."
    if local_file.exists():
        try:
            return pd.read_csv(local_file).to_dict("records"), None
        except Exception as exc:
            return [], f"No se pudo leer historial local de calibración ({exc})."
    return [], None


def save_calibration_record(repo: str, token: str, record: dict) -> tuple[bool, str]:
    """Append a calibration row to GitHub; persist locally if credentials are absent."""
    path = local_calibration_path()
    local_message = "Se guardó el historial localmente."
    try:
        if path.exists():
            local_frame = pd.read_csv(path)
            local_frame = pd.concat([local_frame, pd.DataFrame([record])], ignore_index=True)
        else:
            local_frame = pd.DataFrame([record])
        local_frame.to_csv(path, index=False)
    except Exception as exc:
        local_message = f"No se pudo actualizar la copia local ({exc})."

    if not repo or not token:
        return False, f"Faltan GITHUB_REPO o GITHUB_TOKEN; {local_message}"
    try:
        url = github_contents_url(repo)
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        response = requests.get(url, headers=headers, timeout=15)
        sha = None
        if response.status_code == 200:
            payload = response.json()
            sha = payload.get("sha")
            old_csv = base64.b64decode(payload.get("content", "")).decode("utf-8")
            old_frame = pd.read_csv(io.StringIO(old_csv))
            new_frame = pd.concat([old_frame, pd.DataFrame([record])], ignore_index=True)
        elif response.status_code == 404:
            new_frame = pd.DataFrame([record])
        else:
            response.raise_for_status()
        content = base64.b64encode(new_frame.to_csv(index=False).encode("utf-8")).decode("ascii")
        body = {"message": f"Actualizar calibración NFL {record['season']}", "content": content}
        if sha:
            body["sha"] = sha
        put_response = requests.put(url, headers=headers, json=body, timeout=20)
        put_response.raise_for_status()
        return True, "Historial de calibración guardado en GitHub."
    except Exception as exc:
        return False, f"No se pudo guardar en GitHub ({exc}); {local_message}"


def calibration_from_history(rows: list[dict], season: int) -> dict:
    same_season = [row for row in rows if int(as_float(row.get("season"), -1)) == season]
    candidates = same_season or rows
    if not candidates:
        return {"season": season, "mae": None, "bias": 0.0, "score_sd": SCORE_SD,
                "games": 0, "updated_at_utc": None}
    selected = max(candidates, key=lambda row: str(row.get("updated_at_utc") or ""))
    return {
        "season": int(as_float(selected.get("season"), season)),
        "mae": as_float(selected.get("mae")),
        "bias": float(as_float(selected.get("bias"), 0.0) or 0.0),
        "score_sd": float(as_float(selected.get("score_sd"), SCORE_SD) or SCORE_SD),
        "games": int(as_float(selected.get("games"), 0) or 0),
        "updated_at_utc": selected.get("updated_at_utc"),
    }


def completed_weeks(schedule: list[dict], season: int, game_type: str) -> list[int]:
    weeks = set()
    for g in schedule:
        if int(g.get("season") or 0) != season or str(g.get("game_type") or "REG") != game_type:
            continue
        if g.get("home_score") is not None and g.get("away_score") is not None:
            weeks.add(int(g.get("week") or 0))
    return sorted(weeks)


def team_records(schedule: list[dict], season: int) -> dict[str, dict]:
    records = {}
    completed = []
    for g in schedule:
        if int(g.get("season") or 0) != season or str(g.get("game_type") or "REG") != "REG":
            continue
        hs, aws = as_float(g.get("home_score")), as_float(g.get("away_score"))
        if hs is None or aws is None:
            continue
        completed.append(g)
        home, away = str(g.get("home_team")), str(g.get("away_team"))
        for team in (home, away):
            records.setdefault(team, {"w": 0, "l": 0, "t": 0, "games": []})
        if hs > aws:
            records[home]["w"] += 1
            records[away]["l"] += 1
        elif hs < aws:
            records[away]["w"] += 1
            records[home]["l"] += 1
        else:
            records[home]["t"] += 1
            records[away]["t"] += 1
        records[home]["games"].append({"date": str(g.get("gameday") or ""), "opponent": away,
                                       "team_score": int(hs), "opp_score": int(aws)})
        records[away]["games"].append({"date": str(g.get("gameday") or ""), "opponent": home,
                                       "team_score": int(aws), "opp_score": int(hs)})
    for team, data in records.items():
        data["games"].sort(key=lambda x: x["date"])
        played = data["w"] + data["l"] + data["t"]
        data["pct"] = (data["w"] + 0.5 * data["t"]) / played if played else 0.5
    return records


def playoff_pressure(record: dict, current_week: int) -> tuple[int, str]:
    """Simple bubble-pressure proxy from record and regular-season weeks left."""
    urgency = float(np.clip((current_week - 8) / 10, 0.0, 1.0))
    bubble = math.exp(-abs(float(record.get("pct", 0.5)) - 0.5) / 0.19)
    score = int(round(100 * urgency * bubble))
    label = "Alta" if score >= 60 else "Media" if score >= 30 else "Baja"
    return score, label


def normalize_player_name(value) -> str:
    parts = " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in str(value or "")).split()).split()
    if parts and parts[-1] in {"jr", "sr", "ii", "iii", "iv", "v"}:
        parts.pop()
    return " ".join(parts)


def unavailable_status(value) -> bool:
    status = str(value or "").strip().casefold().replace("_", " ").replace("-", " ")
    compact = " ".join(status.split())
    return (compact == "ir" or any(term in compact for term in UNAVAILABLE_STATUS_TERMS))


def unavailable_player_keys(nfl_rows: list[dict], espn_rows: list[dict], season: int, week: int):
    ids, names, statuses = set(), set(), {}
    for source, source_rows in (("nflreadpy", nfl_rows), ("ESPN", espn_rows)):
        for row in source_rows:
            if source == "nflreadpy":
                if int(row.get("season") or 0) != season or int(row.get("week") or 0) != week:
                    continue
                team = str(row.get("team") or "").upper()
                status = row.get("report_status") or row.get("status") or ""
                pid = str(row.get("gsis_id") or "")
                name = row.get("full_name") or row.get("player_name") or row.get("name") or ""
            else:
                team = str(row.get("team") or "").upper()
                status, pid, name = row.get("status", ""), str(row.get("player_id") or ""), row.get("name") or ""
            team = TEAM_ABBR_ALIASES.get(team, team)
            if not unavailable_status(status) or not team:
                continue
            status_text = str(status)
            if pid:
                ids.add((team, pid))
                statuses[(team, pid)] = status_text
            normalized = normalize_player_name(name)
            if normalized:
                names.add((team, normalized))
                statuses[(team, normalized)] = status_text
    return ids, names, statuses


def player_unavailable(player: dict, team: str, unavailable_ids: set, unavailable_names: set) -> bool:
    return ((team, str(player.get("player_id") or "")) in unavailable_ids
            or (team, normalize_player_name(player.get("name"))) in unavailable_names)


def half_point_line(value: float) -> float:
    """Línea de medio punto inmediatamente cercana al promedio observado."""
    return max(0.5, math.floor(max(0.0, float(value)) + 1e-9) + 0.5)


def matchup_quality(player: dict, context: dict, phase: str, side: str | None = None) -> float:
    opponent, metrics, league = context["opponent"], context["metrics"], context["league"]
    position = str(player.get("position") or "").upper()
    if phase == "td":
        phase = "run" if position in {"RB", "FB"} else "pass"
    if phase == "pass":
        metric_key, league_key, scale = "def_short_pass_epa", "def_short_pass_epa", 0.12
        defense_value = metrics.get(opponent, {}).get(metric_key, metrics.get(opponent, {}).get("def_pass_epa", 0.0))
        league_value = league.get(league_key, league.get("def_pass_epa", 0.0))
    else:
        metric_key, league_key, scale = "def_run_epa", "def_run_epa", 0.10
        defense_value = metrics.get(opponent, {}).get(metric_key, 0.0)
        league_value = league.get(league_key, 0.0)
    signed_difference = float(defense_value) - float(league_value)
    if side == "Under":
        signed_difference *= -1
    return float(0.5 + 0.5 * math.tanh(signed_difference / scale))


def prop_recommendation(player: dict, label: str, sample: np.ndarray, baseline: float,
                        projection: float, unit: str, minimum_line: float,
                        support: str, context: dict) -> dict | None:
    line = max(float(minimum_line), half_point_line(baseline))
    over_probability = float(np.mean(sample > line))
    side = "Over" if over_probability >= 0.5 else "Under"
    confidence = over_probability if side == "Over" else 1.0 - over_probability
    if not 0.58 <= confidence <= 0.78:
        return None
    relative_delta = abs(projection - baseline) / max(abs(baseline), minimum_line)
    phase = "run" if label == "Yardas terrestres" else "pass"
    matchup = matchup_quality(player, context, phase, side)
    error_margin = 0.70 * (1.0 - confidence) + 0.30 * (1.0 - matchup)
    return {
        "Jugador": player["name"], "Equipo": player["team"], "Prop": label,
        "Posición": "RB" if player["position"].upper() == "FB" else player["position"].upper(),
        "Línea guía": f"{'Más de' if side == 'Over' else 'Menos de'} {line:.1f} {unit}", "Confianza": confidence,
        "Proyección": f"{projection:.1f} {unit}",
        "Diferencia base-modelo": relative_delta,
        "Ventaja enfrentamiento": matchup, "Margen de error": error_margin,
        "Sustentación Estadística": support,
    }


def anytime_td_recommendation(player: dict, probability: float, baseline_probability: float,
                              support: str, context: dict) -> dict | None:
    if not 0.35 <= probability <= 0.78:
        return None
    matchup = matchup_quality(player, context, "td")
    error_margin = 0.70 * (1.0 - probability) + 0.30 * (1.0 - matchup)
    return {
        "Jugador": player["name"], "Equipo": player["team"], "Prop": "Touchdown en cualquier momento",
        "Posición": "RB" if player["position"].upper() == "FB" else player["position"].upper(),
        "Línea guía": "Anota TD", "Confianza": probability,
        "Proyección": f"P(TD) {probability:.1%}",
        "Diferencia base-modelo": abs(probability - baseline_probability) / max(baseline_probability, 0.05),
        "Ventaja enfrentamiento": matchup, "Margen de error": error_margin,
        "Sustentación Estadística": support,
    }


def american_odds_from_probability(probability: float) -> float | None:
    probability = float(np.clip(probability, 1e-6, 1 - 1e-6))
    return -100.0 * probability / (1.0 - probability) if probability >= 0.5 else 100.0 * (1.0 - probability) / probability


def yardage_prop_candidate(player: dict, sample: np.ndarray, market_key: str, base_yards: float,
                           minimum_line: float, context: dict, quotes: dict) -> dict | None:
    market_line = as_float(quotes.get("line"))
    line = market_line if market_line is not None else max(minimum_line, half_point_line(base_yards))
    over_probability = float(np.mean(sample > line))
    under_probability = 1.0 - over_probability
    side = "Más de" if over_probability >= under_probability else "Menos de"
    probability = max(over_probability, under_probability)
    phase = "run" if market_key == "player_rush_yds" else "pass"
    matchup = matchup_quality(player, context, phase, "Over" if side == "Más de" else "Under")
    error_margin = 0.70 * (1.0 - probability) + 0.30 * (1.0 - matchup)
    side_key = "over" if side == "Más de" else "under"
    fair_market_probability = as_float(quotes.get(f"fair_{side_key}"))
    edge = probability - fair_market_probability if fair_market_probability is not None else None
    market_label = {
        "player_pass_yds": "Yardas de pase", "player_rush_yds": "Yardas terrestres",
        "player_reception_yds": "Yardas recibidas", "player_receptions": "Recepciones",
    }[market_key]
    unit_label = "recepciones" if market_key == "player_receptions" else "yardas"
    support = prop_support_text(player, context, phase)
    return {
        "Jugador": player["name"], "Equipo": player["team"],
        "Posición": "RB" if player["position"].upper() == "FB" else player["position"].upper(),
        "Mercado": market_label, "Selección": f"{side} {line:.1f} {unit_label}",
        "Línea": line, "Origen de línea": "Casa de apuestas" if market_line is not None else "Modelo (promedio ajustado)",
        "Probabilidad": probability, "Momio real": as_float(quotes.get(f"{side_key}_odds")),
        "Cuota justa": american_odds_from_probability(probability),
        "Ventaja vs Casino (%)": edge, "Margen de error": error_margin,
        "Sustentación Estadística": support,
    }


def prop_support_text(player: dict, context: dict, kind: str, td_opportunities: float = 0.0) -> str:
    position = str(player.get("position") or "").upper()
    use_carries = kind == "run" or (kind == "td" and position in {"RB", "FB"})
    if position == "QB":
        recent_field, season_field, volume_label = "_recent_attempts", "_season_attempts", "intentos de pase"
    elif use_carries:
        recent_field, season_field, volume_label = "_recent_carries", "_season_carries", "acarreos"
    else:
        recent_field, season_field, volume_label = "_recent_targets", "_season_targets", "targets"
    volume = float(player.get(recent_field, player.get(season_field, 0.0)) or 0.0)
    opponent = context["opponent"]
    metrics, league = context["metrics"], context["league"]

    def defense_sentence(phase):
        if phase == "pase":
            depth = float(context.get("air_yards", 7.5))
            depth_name = "short" if depth <= 5 else "medium" if depth <= 15 else "deep"
            key = f"def_{depth_name}_pass_epa"
            style_name = {"short": "pase corto", "medium": "pase medio", "deep": "pase profundo"}[depth_name]
        else:
            key, style_name = "def_run_epa", "carrera"
        league_key = key
        fallback_key = "def_pass_epa" if phase == "pase" else "def_run_epa"
        allowed = float(metrics.get(opponent, {}).get(key, metrics.get(opponent, {}).get(fallback_key, 0.0)))
        average = float(league.get(league_key, league.get(fallback_key, 0.0)))
        comparison = "favorable" if allowed > average else "difícil" if allowed < average else "neutral"
        text = f"rival {comparison} contra {style_name}: eficiencia permitida {allowed:+.3f} por jugada vs liga {average:+.3f}"
        td_key = "def_pass_td_rate" if phase == "pase" else "def_run_td_rate"
        td_rate = float(metrics.get(opponent, {}).get(td_key, 0.0))
        league_td_rate = float(league.get(td_key, 0.0))
        attempt_label = "pase" if phase == "pase" else "acarreo"
        text += f"; permite TD en {td_rate:.1%} de jugadas de {attempt_label} vs {league_td_rate:.1%} de la liga"
        return text

    pieces = [f"Volumen reciente ponderado: {volume:.1f} {volume_label}/juego"]
    team_metrics = metrics.get(str(player.get("team") or ""), {})
    proe = float(team_metrics.get("proe", context.get("proe", 0.0)))
    pieces.append(
        f"estilo del equipo: tendencia de pase {proe:+.1f} puntos sobre lo esperado; "
        f"profundidad media {float(context.get('air_yards', 7.5)):.1f} yardas"
    )
    if position == "QB":
        last2_volume, last2_label = float(player.get("_last2_attempts", 0.0)), "intentos de pase"
    elif use_carries:
        last2_volume, last2_label = float(player.get("_last2_carries", 0.0)), "acarreos"
    else:
        last2_volume, last2_label = float(player.get("_last2_targets", 0.0)), "pases dirigidos"
    pieces.append(f"últimos 2 partidos: {last2_volume:.1f} {last2_label}, {float(player.get('_last2_snaps', 0.0)):.0f} jugadas ofensivas")
    if kind == "run":
        pieces.append(defense_sentence("carrera"))
    elif kind == "td":
        pieces.extend((defense_sentence("pase"), defense_sentence("carrera")))
        pieces.append(f"{td_opportunities:.2f} oportunidades Y20/juego")
    else:
        pieces.append(defense_sentence("pase"))
    pieces.append(
        f"guion esperado {float(context.get('projected_for', 0.0)):.1f}–"
        f"{float(context.get('projected_against', 0.0)):.1f} puntos; ritmo ×{float(context.get('pace_factor', 1.0)):.3f}"
    )
    pieces.append(f"ritmo estimado: {float(context.get('expected_plays', 60.0)):.1f} jugadas por equipo")
    if use_carries:
        trench = float(context.get("trench_edge", 0.0))
        pieces.append(
            f"ventaja de trincheras (yardas antes del contacto vs defensa terrestre): {trench:+.2f}; "
            "si la fuente no trae ese campo, se usa eficiencia de carrera como referencia"
        )
    if kind in {"pass", "td"}:
        pieces.append(f"ajuste pase ×{float(context.get('pass_factor', 1.0)):.3f}")
    else:
        pieces.append(f"ajuste carrera ×{float(context.get('run_factor', 1.0)):.3f}")
    if context.get("weather_adverse"):
        pieces.append(f"clima adverso considerado; ajuste de pase ×{float(context.get('pass_factor', 1.0)):.3f}")
    else:
        pieces.append("sin alerta de clima adverso")
    if context.get("garbage_note"):
        pieces.append(str(context["garbage_note"]))
    absences = context.get("absent_teammates", [])
    pieces.append(
        "uso redistribuido por compañeros fuera: " + ", ".join(absences)
        if absences else "sin compañeros marcados fuera"
    )
    return "; ".join(pieces) + "."


def latest_completed_game(schedule: list[dict], season: int) -> dict | None:
    games = [g for g in schedule if int(g.get("season") or 0) == season
             and g.get("home_score") is not None and g.get("away_score") is not None]
    games.sort(key=lambda g: (str(g.get("gameday") or ""), str(g.get("gametime") or "")))
    return games[-1] if games else None


def create_weights(weeks: list[int]) -> dict[int, float]:
    if not weeks:
        return {}
    return {week: 0.5 ** ((len(weeks) - 1 - i) / HALF_LIFE_WEEKS) for i, week in enumerate(weeks)}


def _single_window_metrics(rows: list[dict], weights: dict[int, float], season: int,
                           game_type: str, filter_garbage_time: bool = True) -> tuple[dict, dict]:
    """Compute one weighted sample window; negative allowed EPA means a strong defense."""
    agg = {}
    rz_players: dict[str, dict[str, float]] = {}
    rz_drives: dict[tuple, dict] = {}

    def bucket(team):
        entry = agg.setdefault(team, {})
        for side in ("off", "def"):
            for typ in ("pass", "run"):
                for venue in ("", "_home", "_away"):
                    entry.setdefault(f"{side}_{typ}{venue}_n", 0.0)
                    entry.setdefault(f"{side}_{typ}{venue}_d", 0.0)
        for typ in ("pass", "run"):
            entry.setdefault(f"def_{typ}_td_n", 0.0)
            entry.setdefault(f"def_{typ}_td_d", 0.0)
        entry.setdefault("def_short_pass_n", 0.0)
        entry.setdefault("def_short_pass_d", 0.0)
        for depth in ("short", "medium", "deep"):
            entry.setdefault(f"def_{depth}_pass_n", 0.0)
            entry.setdefault(f"def_{depth}_pass_d", 0.0)
        entry.setdefault("off_air_yards_n", 0.0)
        entry.setdefault("off_air_yards_d", 0.0)
        entry.setdefault("off_ybc_n", 0.0)
        entry.setdefault("off_ybc_d", 0.0)
        entry.setdefault("off_plays_n", 0.0)
        entry.setdefault("off_game_weights", {})
        for key in ("proe_n", "proe_d", "third_n", "third_d", "to_n", "to_d"):
            entry.setdefault(key, 0.0)
        return entry

    for p in rows:
        if int(p.get("season") or 0) != season or str(p.get("season_type") or "REG") != game_type:
            continue
        week = int(p.get("week") or 0)
        weight = weights.get(week)
        if weight is None:
            continue
        quarter = int(as_float(p.get("qtr", p.get("quarter")), 0) or 0)
        win_prob = as_float(p.get("wp"))
        if filter_garbage_time and quarter == 4 and win_prob is not None and (win_prob < 0.05 or win_prob > 0.95):
            continue

        play_type, offense, defense = p.get("play_type"), p.get("posteam"), p.get("defteam")
        if not offense or not defense:
            continue
        offense, defense = str(offense), str(defense)
        home_team = str(p.get("home_team") or "")
        off_venue = "home" if offense == home_team else "away"
        def_venue = "home" if defense == home_team else "away"
        offense_bucket, defense_bucket = bucket(offense), bucket(defense)

        epa = as_float(p.get("epa"))
        if play_type in ("pass", "run") and epa is not None:
            kind = "pass" if play_type == "pass" else "run"
            for suffix in ("", f"_{off_venue}"):
                offense_bucket[f"off_{kind}{suffix}_n"] += epa * weight
                offense_bucket[f"off_{kind}{suffix}_d"] += weight
            for suffix in ("", f"_{def_venue}"):
                defense_bucket[f"def_{kind}{suffix}_n"] += epa * weight
                defense_bucket[f"def_{kind}{suffix}_d"] += weight

            td_field = "pass_touchdown" if kind == "pass" else "rush_touchdown"
            defense_bucket[f"def_{kind}_td_n"] += float(as_float(p.get(td_field), 0.0) or 0.0) * weight
            defense_bucket[f"def_{kind}_td_d"] += weight
            air_yards = as_float(p.get("air_yards"))
            if kind == "pass" and air_yards is not None:
                depth = "short" if air_yards <= 5 else "medium" if air_yards <= 15 else "deep"
                defense_bucket[f"def_{depth}_pass_n"] += epa * weight
                defense_bucket[f"def_{depth}_pass_d"] += weight
                offense_bucket["off_air_yards_n"] += air_yards * weight
                offense_bucket["off_air_yards_d"] += weight
            if kind == "pass" and air_yards is not None and air_yards <= 5:
                defense_bucket["def_short_pass_n"] += epa * weight
                defense_bucket["def_short_pass_d"] += weight
            offense_bucket["off_plays_n"] += weight
            game_id = str(p.get("game_id") or f"{week}")
            offense_bucket["off_game_weights"][game_id] = weight
            ybc = as_float(p.get("yards_before_contact", p.get("rushing_yards_before_contact")))
            if ybc is None and kind == "run":
                run_yards = as_float(p.get("rushing_yards", p.get("yards_gained")))
                yards_after_contact = as_float(p.get("yards_after_contact", p.get("yac")))
                if run_yards is not None and yards_after_contact is not None:
                    ybc = run_yards - yards_after_contact
            if kind == "run" and ybc is not None:
                offense_bucket["off_ybc_n"] += ybc * weight
                offense_bucket["off_ybc_d"] += weight

        if play_type in ("pass", "run"):
            pass_oe = as_float(p.get("pass_oe"))
            if pass_oe is not None:
                offense_bucket["proe_n"] += pass_oe * weight
                offense_bucket["proe_d"] += weight
            if int(as_float(p.get("down"), 0) or 0) == 3:
                offense_bucket["third_d"] += weight
                converted = as_float(p.get("third_down_converted"))
                if converted is None:
                    converted = as_float(p.get("first_down"), 0.0)
                offense_bucket["third_n"] += float(converted or 0.0) * weight
            turnovers = float(as_float(p.get("interception"), 0.0) or 0.0) + float(as_float(p.get("fumble_lost"), 0.0) or 0.0)
            offense_bucket["to_n"] += turnovers * weight
            offense_bucket["to_d"] += weight

        yardline = as_float(p.get("yardline_100"))
        drive = p.get("drive")
        if yardline is not None and yardline <= 20 and drive is not None and play_type in ("pass", "run"):
            drive_key = (week, str(p.get("game_id")), offense, int(as_float(drive, 0) or 0))
            record = rz_drives.setdefault(drive_key, {"team": offense, "weight": weight, "td": False})
            if int(as_float(p.get("touchdown"), 0) or 0) == 1:
                record["td"] = True

        if yardline is not None:
            if play_type == "run" and p.get("rusher_player_id"):
                pid = str(p["rusher_player_id"])
                record = rz_players.setdefault(pid, {"opportunities": 0.0, "opportunities_10": 0.0, "tds": 0.0, "tds_10": 0.0})
                if yardline <= 20:
                    record["opportunities"] += weight
                    record["tds"] += float(as_float(p.get("rush_touchdown"), 0.0) or 0.0) * weight
                if yardline <= 10:
                    record["opportunities_10"] += weight
                    record["tds_10"] += float(as_float(p.get("rush_touchdown"), 0.0) or 0.0) * weight
            elif play_type == "pass" and p.get("receiver_player_id"):
                pid = str(p["receiver_player_id"])
                record = rz_players.setdefault(pid, {"opportunities": 0.0, "opportunities_10": 0.0, "tds": 0.0, "tds_10": 0.0})
                if yardline <= 20:
                    record["opportunities"] += weight
                    record["tds"] += float(as_float(p.get("pass_touchdown"), 0.0) or 0.0) * weight
                if yardline <= 10:
                    record["opportunities_10"] += weight
                    record["tds_10"] += float(as_float(p.get("pass_touchdown"), 0.0) or 0.0) * weight

    redzone_by_team = {}
    for item in rz_drives.values():
        totals = redzone_by_team.setdefault(item["team"], [0.0, 0.0])
        totals[0] += item["weight"]
        totals[1] += item["weight"] * int(item["td"])

    def ratio(n, d, fallback=0.0):
        return n / d if d > 0 else fallback

    metrics = {}
    for team, item in agg.items():
        rz_denom, rz_tds = redzone_by_team.get(team, (0.0, 0.0))
        values = {
            "off_pass_epa": ratio(item["off_pass_n"], item["off_pass_d"]),
            "off_run_epa": ratio(item["off_run_n"], item["off_run_d"]),
            "def_pass_epa": ratio(item["def_pass_n"], item["def_pass_d"]),
            "def_run_epa": ratio(item["def_run_n"], item["def_run_d"]),
            "def_short_pass_epa": ratio(item["def_short_pass_n"], item["def_short_pass_d"],
                                         ratio(item["def_pass_n"], item["def_pass_d"])),
            "def_medium_pass_epa": ratio(item["def_medium_pass_n"], item["def_medium_pass_d"], ratio(item["def_pass_n"], item["def_pass_d"])),
            "def_deep_pass_epa": ratio(item["def_deep_pass_n"], item["def_deep_pass_d"], ratio(item["def_pass_n"], item["def_pass_d"])),
            "off_air_yards": ratio(item["off_air_yards_n"], item["off_air_yards_d"], 7.5),
            "off_yards_before_contact": ratio(item["off_ybc_n"], item["off_ybc_d"], 0.0),
            "plays_per_game": ratio(item["off_plays_n"], sum(item["off_game_weights"].values()), 60.0),
            "def_pass_td_rate": ratio(item["def_pass_td_n"], item["def_pass_td_d"]),
            "def_run_td_rate": ratio(item["def_run_td_n"], item["def_run_td_d"]),
            "proe": ratio(item["proe_n"], item["proe_d"]),
            "third_down_pct": ratio(item["third_n"], item["third_d"], 0.39),
            "turnover_rate": ratio(item["to_n"], item["to_d"], 0.015),
            "redzone_td_pct": ratio(rz_tds, rz_denom, 0.52),
        }
        for side in ("off", "def"):
            for kind in ("pass", "run"):
                overall = values[f"{side}_{kind}_epa"]
                for venue in ("home", "away"):
                    values[f"{side}_{kind}_epa_{venue}"] = ratio(
                        item[f"{side}_{kind}_{venue}_n"], item[f"{side}_{kind}_{venue}_d"], overall
                    )
        metrics[team] = values
    return metrics, rz_players


def garbage_time_profiles(rows: list[dict], season: int, weeks: list[int]) -> dict:
    """Keep all Q4 blowout plays and summarize team offense/defense tendencies."""
    accum = {}

    def team_bucket(team):
        return accum.setdefault(team, {
            "trail_pass_plays": 0.0, "trail_plays": 0.0, "trail_pass_yards": 0.0,
            "lead_run_plays": 0.0, "lead_plays": 0.0, "lead_run_yards": 0.0,
            "def_garbage_plays": 0.0, "def_garbage_yards": 0.0,
            "def_vs_trailing_pass_plays": 0.0, "def_vs_trailing_pass_yards": 0.0,
            "def_vs_leading_run_plays": 0.0, "def_vs_leading_run_yards": 0.0,
        })

    valid_weeks = set(weeks)
    for play in rows:
        play_season = int(play.get("season") or 0)
        if play_season < max(1999, season - 3) or play_season > season or str(play.get("season_type") or "REG") != "REG":
            continue
        if play_season == season and int(play.get("week") or 0) not in valid_weeks:
            continue
        if int(as_float(play.get("qtr", play.get("quarter")), 0) or 0) != 4:
            continue
        win_prob = as_float(play.get("wp"))
        if win_prob is None or not (win_prob < 0.05 or win_prob > 0.95):
            continue
        offense = TEAM_ABBR_ALIASES.get(str(play.get("posteam") or "").upper(), str(play.get("posteam") or "").upper())
        defense = TEAM_ABBR_ALIASES.get(str(play.get("defteam") or "").upper(), str(play.get("defteam") or "").upper())
        play_type = str(play.get("play_type") or "")
        if not offense or not defense or play_type not in {"pass", "run"}:
            continue
        yards = float(as_float(play.get("yards_gained"), 0.0) or 0.0)
        weight = 0.70 ** (season - play_season)
        off, deff = team_bucket(offense), team_bucket(defense)
        deff["def_garbage_plays"] += weight
        deff["def_garbage_yards"] += yards * weight
        if win_prob < 0.05:
            off["trail_plays"] += weight
            if play_type == "pass":
                off["trail_pass_plays"] += weight
                off["trail_pass_yards"] += yards * weight
                deff["def_vs_trailing_pass_plays"] += weight
                deff["def_vs_trailing_pass_yards"] += yards * weight
        else:
            off["lead_plays"] += weight
            if play_type == "run":
                off["lead_run_plays"] += weight
                off["lead_run_yards"] += yards * weight
                deff["def_vs_leading_run_plays"] += weight
                deff["def_vs_leading_run_yards"] += yards * weight

    profiles = {}
    for team, values in accum.items():
        profiles[team] = {
            "trail_pass_share": values["trail_pass_plays"] / max(values["trail_plays"], 1.0),
            "trail_pass_yards_per_play": values["trail_pass_yards"] / max(values["trail_pass_plays"], 1.0),
            "lead_run_share": values["lead_run_plays"] / max(values["lead_plays"], 1.0),
            "lead_run_yards_per_play": values["lead_run_yards"] / max(values["lead_run_plays"], 1.0),
            "trail_plays": values["trail_plays"], "lead_plays": values["lead_plays"],
            "def_garbage_yards_per_play": values["def_garbage_yards"] / max(values["def_garbage_plays"], 1.0),
            "def_vs_trailing_pass_yards_per_play": values["def_vs_trailing_pass_yards"] / max(values["def_vs_trailing_pass_plays"], 1.0),
            "def_vs_leading_run_yards_per_play": values["def_vs_leading_run_yards"] / max(values["def_vs_leading_run_plays"], 1.0),
            "def_garbage_plays": values["def_garbage_plays"],
            "def_vs_trailing_pass_plays": values["def_vs_trailing_pass_plays"],
            "def_vs_leading_run_plays": values["def_vs_leading_run_plays"],
        }
    if profiles:
        pooled = {key: sum(value[key] for value in accum.values()) for key in next(iter(accum.values()))}
        profiles["__league__"] = {
            "trail_pass_share": pooled["trail_pass_plays"] / max(pooled["trail_plays"], 1.0),
            "trail_pass_yards_per_play": pooled["trail_pass_yards"] / max(pooled["trail_pass_plays"], 1.0),
            "lead_run_share": pooled["lead_run_plays"] / max(pooled["lead_plays"], 1.0),
            "lead_run_yards_per_play": pooled["lead_run_yards"] / max(pooled["lead_run_plays"], 1.0),
            "def_garbage_yards_per_play": pooled["def_garbage_yards"] / max(pooled["def_garbage_plays"], 1.0),
            "def_vs_trailing_pass_yards_per_play": pooled["def_vs_trailing_pass_yards"] / max(pooled["def_vs_trailing_pass_plays"], 1.0),
            "def_vs_leading_run_yards_per_play": pooled["def_vs_leading_run_yards"] / max(pooled["def_vs_leading_run_plays"], 1.0),
        }
    return profiles


def adjust_season_metrics_for_schedule(metrics: dict, schedule: list[dict], season: int, weeks: list[int]) -> dict:
    """Correct season rates for opponents' strength while preserving league average."""
    opponents = {}
    for game in schedule:
        if int(game.get("season") or 0) != season or str(game.get("game_type") or "REG") != "REG":
            continue
        if int(game.get("week") or 0) not in set(weeks) or game.get("home_score") is None or game.get("away_score") is None:
            continue
        home, away = str(game.get("home_team") or ""), str(game.get("away_team") or "")
        if home and away:
            opponents.setdefault(home, []).append(away)
            opponents.setdefault(away, []).append(home)
    league = {}
    for key in ("off_pass_epa", "off_run_epa", "def_pass_epa", "def_run_epa"):
        values = [float(row.get(key, 0.0)) for row in metrics.values()]
        league[key] = float(np.mean(values)) if values else 0.0
    adjusted = {team: dict(values) for team, values in metrics.items()}
    for team, values in adjusted.items():
        opps = [metrics[opp] for opp in opponents.get(team, []) if opp in metrics]
        if not opps:
            continue
        for kind in ("pass", "run"):
            opp_defense = float(np.mean([row.get(f"def_{kind}_epa", league[f"def_{kind}_epa"]) for row in opps]))
            opp_offense = float(np.mean([row.get(f"off_{kind}_epa", league[f"off_{kind}_epa"]) for row in opps]))
            # Defensa rival fuerte (EPA permitido por debajo de la media) eleva
            # la calificación corregida del ataque; lo contrario la reduce.
            off_adjustment = opp_defense - league[f"def_{kind}_epa"]
            def_adjustment = opp_offense - league[f"off_{kind}_epa"]
            values[f"off_{kind}_epa"] = float(values.get(f"off_{kind}_epa", 0.0)) - off_adjustment
            values[f"def_{kind}_epa"] = float(values.get(f"def_{kind}_epa", 0.0)) - def_adjustment
            for venue in ("home", "away"):
                off_key, def_key = f"off_{kind}_epa_{venue}", f"def_{kind}_epa_{venue}"
                values[off_key] = float(values.get(off_key, values[f"off_{kind}_epa"])) - off_adjustment
                values[def_key] = float(values.get(def_key, values[f"def_{kind}_epa"])) - def_adjustment
    return adjusted


def metrics_from_pbp(rows: list[dict], weeks: list[int], season: int, game_type: str,
                     schedule: list[dict] | None = None) -> tuple[dict, dict, dict]:
    """Blend 60% schedule-adjusted season history and 40% recent four weeks."""
    season_weights = {week: 1.0 for week in weeks}
    recent_weeks = weeks[-RECENT_WEEKS:]
    recent_weights = create_weights(recent_weeks)
    season_metrics, _ = _single_window_metrics(rows, season_weights, season, "REG")
    recent_metrics, recent_player_rz = _single_window_metrics(rows, recent_weights, season, "REG")
    if schedule:
        season_metrics = adjust_season_metrics_for_schedule(season_metrics, schedule, season, weeks)
    combined = {}
    metric_keys = set().union(*(m.keys() for m in season_metrics.values()), *(m.keys() for m in recent_metrics.values()))
    for team in set(season_metrics) | set(recent_metrics):
        old, recent = season_metrics.get(team, {}), recent_metrics.get(team, {})
        combined[team] = {}
        for key in metric_keys:
            old_value, recent_value = old.get(key), recent.get(key)
            if old_value is None:
                combined[team][key] = float(recent_value)
            elif recent_value is None:
                combined[team][key] = float(old_value)
            else:
                combined[team][key] = SEASON_WEIGHT * float(old_value) + RECENT_WEIGHT * float(recent_value)
    league = {}
    for key in metric_keys:
        values = [m[key] for m in combined.values() if key in m and np.isfinite(m[key])]
        league[key] = float(np.mean(values)) if values else 0.0
    return combined, league, recent_player_rz


def weighted_players(rows: list[dict], season: int, game_type: str, weeks: list[int]) -> list[dict]:
    stat_cols = [
        "attempts", "completions", "passing_yards", "carries", "rushing_yards",
        "targets", "receptions", "receiving_yards", "rushing_tds", "receiving_tds",
    ]
    def aggregate(weights):
        agg = {}
        for r in rows:
            if int(r.get("season") or 0) != season or str(r.get("season_type") or "REG") != game_type:
                continue
            w = weights.get(int(r.get("week") or 0))
            if w is None or not r.get("team") or not r.get("player_id"):
                continue
            key = (str(r["team"]), str(r["player_id"]))
            entry = agg.setdefault(key, {
                "team": key[0], "player_id": key[1],
                "name": str(r.get("player_display_name") or r.get("player_name") or "Unknown"),
                "position": str(r.get("position") or ""), "den": 0.0,
                **{f"{c}_n": 0.0 for c in stat_cols},
            })
            entry["den"] += w
            for c in stat_cols:
                entry[f"{c}_n"] += float(as_float(r.get(c), 0.0) or 0.0) * w
        out = {}
        for key, entry in agg.items():
            den = max(entry.pop("den"), 1e-9)
            entry["_weight_den"] = den
            for c in stat_cols:
                entry[c] = entry.pop(f"{c}_n") / den
            out[key] = entry
        return out

    season_rows = aggregate({week: 1.0 for week in weeks})
    recent_weeks = weeks[-RECENT_WEEKS:]
    recent_rows = aggregate(create_weights(recent_weeks))
    output = []
    for key in set(season_rows) | set(recent_rows):
        season_player, recent_player = season_rows.get(key, {}), recent_rows.get(key, {})
        source = dict(recent_player or season_player)
        source["_weight_den"] = recent_player.get("_weight_den", season_player.get("_weight_den", 1.0))
        for col in stat_cols:
            old = season_player.get(col)
            recent = recent_player.get(col)
            source[f"_season_{col}"] = float(old if old is not None else (recent or 0.0))
            source[f"_recent_{col}"] = float(recent if recent is not None else (old or 0.0))
            if old is None:
                source[col] = float(recent or 0.0)
            elif recent is None:
                source[col] = float(old)
            else:
                source[col] = SEASON_WEIGHT * float(old) + RECENT_WEIGHT * float(recent)
        output.append(source)
    return output


def last_two_team_weeks(schedule: list[dict], season: int) -> dict[str, list[int]]:
    completed = []
    for game in schedule:
        if int(game.get("season") or 0) != season:
            continue
        if str(game.get("game_type") or "REG") not in {"REG", "POST"}:
            continue
        if game.get("home_score") is None or game.get("away_score") is None:
            continue
        completed.append(game)
    completed.sort(key=lambda game: (str(game.get("gameday") or ""), str(game.get("gametime") or "")))
    by_team = {}
    for game in completed:
        week = int(game.get("week") or 0)
        for team in (game.get("home_team"), game.get("away_team")):
            if team:
                abbr = TEAM_ABBR_ALIASES.get(str(team).upper(), str(team).upper())
                by_team.setdefault(abbr, []).append(week)
    return {team: list(dict.fromkeys(weeks))[-2:] for team, weeks in by_team.items()}


def annotate_recent_participation(players: list[dict], player_rows: list[dict], snap_rows: list[dict],
                                  schedule: list[dict], season: int) -> list[dict]:
    """Adds last-two-games activity, snaps and touches using snaps + weekly box scores."""
    team_weeks = last_two_team_weeks(schedule, season)
    relevant_weeks = {team: set(weeks) for team, weeks in team_weeks.items()}
    per_game = {}

    def get_row(team, week, name):
        key = (TEAM_ABBR_ALIASES.get(str(team or "").upper(), str(team or "").upper()),
               int(week or 0), normalize_player_name(name))
        return per_game.setdefault(key, {
            "snaps": 0.0, "carries": 0.0, "targets": 0.0,
            "receptions": 0.0, "attempts": 0.0, "box_activity": False,
        })

    for row in snap_rows:
        team, week = str(row.get("team") or "").upper(), int(row.get("week") or 0)
        if week not in relevant_weeks.get(TEAM_ABBR_ALIASES.get(team, team), set()):
            continue
        name = row.get("player") or row.get("player_name") or row.get("name")
        if not name:
            continue
        get_row(team, week, name)["snaps"] += max(0.0, float(as_float(row.get("offense_snaps"), 0.0) or 0.0))

    box_stats = ("attempts", "carries", "targets", "receptions", "passing_yards", "rushing_yards", "receiving_yards")
    for row in player_rows:
        team, week = str(row.get("team") or "").upper(), int(row.get("week") or 0)
        if int(row.get("season") or 0) != season:
            continue
        if week not in relevant_weeks.get(TEAM_ABBR_ALIASES.get(team, team), set()):
            continue
        name = row.get("player_display_name") or row.get("player_name") or row.get("name")
        if not name:
            continue
        record = get_row(team, week, name)
        for field in ("attempts", "carries", "targets", "receptions"):
            record[field] += max(0.0, float(as_float(row.get(field), 0.0) or 0.0))
        if any(float(as_float(row.get(field), 0.0) or 0.0) > 0 for field in box_stats):
            record["box_activity"] = True

    annotated = []
    for original in players:
        player = dict(original)
        team = TEAM_ABBR_ALIASES.get(str(player.get("team") or "").upper(), str(player.get("team") or "").upper())
        name = normalize_player_name(player.get("name"))
        weeks = team_weeks.get(team, [])
        active_weeks, snaps, carries, targets, receptions, attempts = 0, 0.0, 0.0, 0.0, 0.0, 0.0
        for week in weeks:
            record = per_game.get((team, week, name), {})
            week_snaps = float(record.get("snaps", 0.0))
            week_active = week_snaps > 0 or bool(record.get("box_activity"))
            active_weeks += int(week_active)
            snaps += week_snaps
            carries += float(record.get("carries", 0.0))
            targets += float(record.get("targets", 0.0))
            receptions += float(record.get("receptions", 0.0))
            attempts += float(record.get("attempts", 0.0))
        player["_active_games_last2"] = active_weeks
        player["_active_last2"] = active_weeks > 0
        player["_last2_snaps"] = snaps
        player["_last2_carries"] = carries
        player["_last2_targets"] = targets
        player["_last2_touches"] = carries + receptions
        player["_last2_attempts"] = attempts
        annotated.append(player)
    return annotated


def select_primary_players(players: list[dict], home: str, away: str, redzone: dict) -> dict[str, list[dict]]:
    selected = {}
    for team in (home, away):
        roster = [p for p in players if p["team"] == team]
        slots = []
        qb_pool = [p for p in roster if p["position"].upper() == "QB"]
        qb_pool.sort(
            key=lambda p: (p.get("_last2_snaps", 0.0), p.get("_last2_touches", 0.0),
                           p.get("_recent_attempts", p.get("attempts", 0.0))),
            reverse=True,
        )
        for qb_index, slot in enumerate(("QB", "QB2")):
            if qb_index >= len(qb_pool):
                continue
            player = dict(qb_pool[qb_index])
            player["slot"] = slot
            player["replacement_only"] = slot == "QB2"
            if slot == "QB":
                player["_active_last2"] = True
            slots.append(player)

        eligible = [
            p for p in roster
            if p["position"].upper() in {"RB", "FB", "WR", "TE"}
            and (float(p.get("_recent_targets", 0.0) or 0.0) >= 2.5
                 or float(p.get("_recent_carries", 0.0) or 0.0) >= 3.5)
        ]
        position_config = (
            ({"RB", "FB"}, "carries", "RB"),
            ({"WR"}, "targets", "WR"),
            ({"TE"}, "targets", "TE"),
        )
        for positions, usage, prefix in position_config:
            position_players = [p for p in eligible if p["position"].upper() in positions]
            if prefix == "RB":
                position_players.sort(
                    key=lambda p: (p.get("_last2_touches", 0.0), p.get("_last2_snaps", 0.0),
                                   p.get("_last2_carries", 0.0), p.get(f"_recent_{usage}", p.get(usage, 0.0))),
                    reverse=True,
                )
            else:
                position_players.sort(
                    key=lambda p: (p.get("_last2_targets", 0.0), p.get("_last2_snaps", 0.0),
                                   p.get("_last2_touches", 0.0), p.get(f"_recent_{usage}", p.get(usage, 0.0))),
                    reverse=True,
                )
            for index, source_player in enumerate(position_players, 1):
                player = dict(source_player)
                player["slot"] = f"{prefix}{index}"
                player["replacement_only"] = False
                slots.append(player)

        for player in slots:
            rz = redzone.get(player["player_id"], {})
            denominator = max(float(player.get("_weight_den", 0.0)), 1e-9)
            player["rz_opportunities"] = float(rz.get("opportunities", 0.0)) / denominator
            player["rz_opportunities_10"] = float(rz.get("opportunities_10", 0.0)) / denominator
            player["rz_tds"] = float(rz.get("tds", 0.0)) / denominator
            player["rz_tds_10"] = float(rz.get("tds_10", 0.0)) / denominator
        selected[team] = slots
    return selected


@st.cache_data(ttl=900, show_spinner="Consultando el pronóstico de los estadios…")
def fetch_weather(lat: float, lon: float, local_date: str, local_hour: int) -> dict | None:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": "wind_speed_10m,precipitation",
        "timezone": "auto", "forecast_days": 16,
    }
    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        data = response.json()
        times = data.get("hourly", {}).get("time", [])
        key = f"{local_date}T{local_hour:02d}:00"
        if key not in times:
            return None
        index = times.index(key)
        return {
            "wind": float(data["hourly"]["wind_speed_10m"][index] or 0.0),
            "precip": float(data["hourly"]["precipitation"][index] or 0.0),
            "local_time": key,
        }
    except (requests.RequestException, KeyError, ValueError, IndexError):
        return None


def weather_for_game(game: dict) -> dict:
    home = str(game.get("home_team"))
    stadium = str(game.get("roof") or "unknown").lower()
    roof_covered = stadium in {"dome", "closed"}
    coords = STADIUMS.get(home)
    if not coords:
        return {"roof": stadium, "covered": roof_covered, "wind": None, "precip": None, "warning": "Sin coordenadas del estadio"}
    kickoff = game.get("_kickoff") or kickoff_et(game)
    if kickoff is None:
        return {"roof": stadium, "covered": roof_covered, "wind": None, "precip": None, "warning": "Sin hora de inicio"}
    lat, lon, zone = coords
    local = kickoff.astimezone(ZoneInfo(zone))
    forecast = fetch_weather(lat, lon, local.date().isoformat(), local.hour)
    if roof_covered:
        return {"roof": stadium, "covered": True, "wind": None, "precip": None, "warning": "Domo/techo cerrado; clima exterior omitido"}
    if forecast is None:
        return {"roof": stadium, "covered": False, "wind": None, "precip": None, "warning": "Pronóstico horario no disponible para esta fecha"}
    adverse = forecast["wind"] > WIND_LIMIT_KMH or forecast["precip"] > 0
    return {**forecast, "roof": stadium, "covered": False, "adverse": adverse,
            "warning": ("Viento/lluvia: ajuste de pase aplicado" if adverse else "Sin alerta de viento/lluvia")}


def odds_by_event(events: list[dict]) -> dict[tuple[str, str], dict]:
    out = {}
    for event in events:
        home = NAME_TO_TEAM.get(event.get("home_team"))
        away = NAME_TO_TEAM.get(event.get("away_team"))
        if not home or not away:
            continue
        gathered = {"home_spread": [], "total": [], "home_ml": [], "away_ml": [],
                    "home_spread_odds": [], "away_spread_odds": [], "over_odds": [], "under_odds": []}
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                outcomes = market.get("outcomes", [])
                if market.get("key") == "spreads":
                    for o in outcomes:
                        team = NAME_TO_TEAM.get(o.get("name"))
                        if team == home and o.get("point") is not None:
                            gathered["home_spread"].append(float(o["point"]))
                            gathered["home_spread_odds"].append(float(o.get("price", -110)))
                        elif team == away:
                            gathered["away_spread_odds"].append(float(o.get("price", -110)))
                elif market.get("key") == "totals":
                    for o in outcomes:
                        if o.get("point") is not None:
                            gathered["total"].append(float(o["point"]))
                        if o.get("name", "").lower() == "over":
                            gathered["over_odds"].append(float(o.get("price", -110)))
                        elif o.get("name", "").lower() == "under":
                            gathered["under_odds"].append(float(o.get("price", -110)))
                elif market.get("key") == "h2h":
                    for o in outcomes:
                        team = NAME_TO_TEAM.get(o.get("name"))
                        if team == home:
                            gathered["home_ml"].append(float(o.get("price", 0)))
                        elif team == away:
                            gathered["away_ml"].append(float(o.get("price", 0)))
        def med(key, fallback=None):
            vals = gathered[key]
            return float(np.median(vals)) if vals else fallback
        out[(away, home)] = {
            "home_spread": med("home_spread"), "total": med("total"),
            "home_ml": med("home_ml"), "away_ml": med("away_ml"),
            "home_spread_odds": med("home_spread_odds", -110),
            "away_spread_odds": med("away_spread_odds", -110),
            "over_odds": med("over_odds", -110), "under_odds": med("under_odds", -110),
        }
    return out


def prop_events_for_slate(slate: list[dict], odds_events: list[dict]) -> tuple[tuple[str, str], ...]:
    event_index = {}
    for event in odds_events:
        home = NAME_TO_TEAM.get(event.get("home_team"))
        away = NAME_TO_TEAM.get(event.get("away_team"))
        if home and away and event.get("id"):
            home = TEAM_ABBR_ALIASES.get(home, home)
            away = TEAM_ABBR_ALIASES.get(away, away)
            event_index[(away, home)] = str(event["id"])
    return tuple(
        (str(game["game_id"]), event_index[(str(game["away_team"]), str(game["home_team"]))])
        for game in slate
        if (str(game["away_team"]), str(game["home_team"])) in event_index
    )


def player_prop_odds_by_game(event_payloads: list[dict]) -> dict:
    """Normalize event-level prop quotes into a game/player/market lookup."""
    collected = {}
    for event in event_payloads:
        game_id = str(event.get("_game_id") or "")
        if not game_id:
            continue
        for book in event.get("bookmakers", []):
            book_key = str(book.get("key") or book.get("title") or "book")
            for market in book.get("markets", []):
                market_key = market.get("key")
                if market_key not in {
                    "player_anytime_td", "player_pass_yds", "player_rush_yds",
                    "player_reception_yds", "player_receptions",
                }:
                    continue
                for outcome in market.get("outcomes", []):
                    outcome_name = str(outcome.get("name") or "").strip()
                    side = outcome_name.casefold()
                    player_name = str(outcome.get("description") or outcome.get("player") or "").strip()
                    if market_key == "player_anytime_td":
                        if side in {"yes", "no"}:
                            player_name = player_name or str(outcome.get("participant") or "")
                            normalized_side = side
                        elif str(outcome.get("description") or "").strip().casefold() in {"yes", "no"}:
                            player_name = outcome_name or str(outcome.get("participant") or "")
                            normalized_side = str(outcome.get("description")).strip().casefold()
                        else:
                            player_name = player_name or outcome_name
                            normalized_side = "yes"
                    else:
                        player_name = player_name or str(outcome.get("participant") or "")
                        normalized_side = side
                    normalized_name = normalize_player_name(player_name)
                    if not normalized_name:
                        continue
                    key = (game_id, normalized_name, market_key)
                    entry = collected.setdefault(key, {"lines": {}, "td_books": {}})
                    price = as_float(outcome.get("price"))
                    if market_key == "player_anytime_td":
                        if price is not None:
                            entry["td_books"].setdefault(book_key, {})[normalized_side] = price
                    else:
                        point = as_float(outcome.get("point"))
                        if point is None or price is None or normalized_side not in {"over", "under"}:
                            continue
                        sides = entry["lines"].setdefault(float(point), {"over": [], "under": []})
                        sides[normalized_side].append(price)

    normalized = {}
    for key, entry in collected.items():
        result = {}
        line_groups = entry["lines"]
        if line_groups:
            chosen_line = max(
                line_groups,
                key=lambda point: (len(line_groups[point]["over"]) + len(line_groups[point]["under"]), -point),
            )
            over_prices = line_groups[chosen_line]["over"]
            under_prices = line_groups[chosen_line]["under"]
            over_odds = float(np.median(over_prices)) if over_prices else None
            under_odds = float(np.median(under_prices)) if under_prices else None
            fair_over, fair_under = fair_probs(over_odds, under_odds)
            result.update({
                "line": float(chosen_line), "over_odds": over_odds, "under_odds": under_odds,
                "fair_over": fair_over, "fair_under": fair_under,
            })
        yes_prices, no_prices, fair_yes = [], [], []
        for sides in entry["td_books"].values():
            yes_price, no_price = sides.get("yes"), sides.get("no")
            if yes_price is not None:
                yes_prices.append(yes_price)
            if no_price is not None:
                no_prices.append(no_price)
            if yes_price is not None and no_price is not None:
                fair_yes.append(fair_probs(yes_price, no_price)[0])
        if yes_prices:
            result["yes_odds"] = float(np.median(yes_prices))
        if no_prices:
            result["no_odds"] = float(np.median(no_prices))
        if fair_yes:
            result["fair_yes"] = float(np.median(fair_yes))
        elif yes_prices:
            result["fair_yes"] = implied_probability(float(np.median(yes_prices)))
        if result:
            normalized[key] = result
    return normalized


def display_market(value: str) -> str:
    return MARKET_LABELS.get(str(value), str(value))


def american_to_decimal(odds):
    odds = as_float(odds)
    if odds is None or odds == 0:
        return None
    return 1 + (odds / 100 if odds > 0 else 100 / abs(odds))


def implied_probability(odds):
    decimal = american_to_decimal(odds)
    return (1 / decimal) if decimal else None


def fair_probs(odds_a, odds_b):
    ia, ib = implied_probability(odds_a), implied_probability(odds_b)
    if ia is None or ib is None or ia + ib <= 0:
        return None, None
    return ia / (ia + ib), ib / (ia + ib)


def calibrate_probability(raw_probability: float) -> float:
    """Logit temperature scaling, bounded so a single model never claims >78%."""
    p = float(np.clip(raw_probability, 1e-6, 1 - 1e-6))
    logit = math.log(p / (1 - p)) * CALIBRATION_TEMPERATURE
    scaled = 1 / (1 + math.exp(-logit))
    floor = 1.0 - MAX_CALIBRATED_PROBABILITY
    return float(np.clip(scaled, floor, MAX_CALIBRATED_PROBABILITY))


def ev_edge(p_model: float, odds, fair_p=None):
    decimal = american_to_decimal(odds)
    if decimal is None:
        return None, None
    ev = p_model * (decimal - 1) - (1 - p_model)
    edge = p_model - fair_p if fair_p is not None else None
    return ev, edge


def game_expected_score(team: str, opponent: str, metrics: dict, league: dict,
                        rest: float, opponent_rest: float, is_home: bool,
                        divisional: bool, weather_adverse: bool) -> float:
    t = metrics.get(team, {})
    o = metrics.get(opponent, {})
    pass_share = float(np.clip(0.57 + t.get("proe", 0.0) / 100.0, 0.40, 0.72))
    off_venue = "home" if is_home else "away"
    def_venue = "away" if is_home else "home"
    pass_epa = (t.get(f"off_pass_epa_{off_venue}", t.get("off_pass_epa", 0.0))
                - league.get(f"off_pass_epa_{off_venue}", league.get("off_pass_epa", 0.0)))
    pass_epa += (o.get(f"def_pass_epa_{def_venue}", o.get("def_pass_epa", 0.0))
                 - league.get(f"def_pass_epa_{def_venue}", league.get("def_pass_epa", 0.0)))
    run_epa = (t.get(f"off_run_epa_{off_venue}", t.get("off_run_epa", 0.0))
               - league.get(f"off_run_epa_{off_venue}", league.get("off_run_epa", 0.0)))
    run_epa += (o.get(f"def_run_epa_{def_venue}", o.get("def_run_epa", 0.0))
                - league.get(f"def_run_epa_{def_venue}", league.get("def_run_epa", 0.0)))
    # El 15% del diferencial de EPA se contrae al promedio de liga.
    shrink = 1.0 - EPA_REGRESSION_TO_MEAN
    adjusted_pass = pass_epa * shrink - (WEATHER_PASS_PENALTY_EPA if weather_adverse else 0.0)
    adjusted_run = run_epa * shrink
    points = BASELINE_POINTS + PLAYS_PER_TEAM * (pass_share * adjusted_pass + (1 - pass_share) * adjusted_run)
    points += 2.0 * (t.get("redzone_td_pct", 0.52) - league.get("redzone_td_pct", 0.52))
    points += 4.0 * (t.get("third_down_pct", 0.39) - league.get("third_down_pct", 0.39))
    points -= 180.0 * (t.get("turnover_rate", 0.015) - league.get("turnover_rate", 0.015))
    points += float(np.clip(0.25 * (rest - opponent_rest), -1.2, 1.2))
    if divisional:
        points -= 0.45
    if is_home:
        points += HOME_FIELD_POINTS
    return max(3.0, float(points))


def passing_matchup_factor(metrics: dict, league: dict, opponent: str, offense_team: str) -> tuple[float, float]:
    """Match expected pass depth to the opponent's short, medium or deep EPA allowed."""
    depth = float(metrics.get(offense_team, {}).get("off_air_yards", 7.5))
    bucket = "short" if depth <= 5 else "medium" if depth <= 15 else "deep"
    metric = metrics.get(opponent, {})
    allowed = float(metric.get(f"def_{bucket}_pass_epa", metric.get("def_pass_epa", 0.0)))
    average = float(league.get(f"def_{bucket}_pass_epa", league.get("def_pass_epa", 0.0)))
    factor = float(np.clip(1.0 + 0.10 * (allowed - average), 0.85, 1.15))
    return factor, depth


def lognormal_yards(rng, mean, n):
    mean = max(0.0, float(mean))
    if mean == 0:
        return np.zeros(n)
    cv = 0.48
    sigma = math.sqrt(math.log1p(cv * cv))
    return rng.lognormal(math.log(mean) - sigma * sigma / 2, sigma, n)


def project_player(player: dict, pace_factor: float, pass_factor: float, run_factor: float,
                   rz_weight: float, n: int, rng: np.random.Generator,
                   prop_context: dict | None = None, pace_samples: np.ndarray | None = None,
                   pass_script: np.ndarray | None = None, run_script: np.ndarray | None = None) -> dict:
    position = player["position"].upper()
    avg = lambda key: max(0.0, float(player.get(key, 0.0) or 0.0))
    pace = np.asarray(pace_samples if pace_samples is not None else pace_factor, dtype=float)
    pass_game = np.asarray(pass_script if pass_script is not None else 1.0, dtype=float)
    run_game = np.asarray(run_script if run_script is not None else 1.0, dtype=float)
    pass_volume = pace * pass_game
    run_volume = pace * run_game
    output = {"Jugador": player["name"], "Equipo": player["team"], "Rol": player["slot"]}
    output["Props dinámicos"] = []
    if position == "QB":
        attempts = rng.poisson(avg("attempts") * pass_volume, n)
        completions = np.minimum(attempts, rng.poisson(avg("completions") * pass_volume, n))
        pass_mean = avg("passing_yards") * attempts / max(avg("attempts"), 1.0) * pass_factor
        pass_yards = np.zeros(n)
        positive = pass_mean > 0
        sigma = math.sqrt(math.log1p(0.48 ** 2))
        pass_yards[positive] = rng.lognormal(np.log(pass_mean[positive]) - sigma * sigma / 2, sigma)
        carries = rng.poisson(avg("carries") * run_volume, n)
        rush_mean = avg("rushing_yards") * carries / max(avg("carries"), 1.0) * run_factor
        rush_yards = np.zeros(n)
        positive = rush_mean > 0
        rush_yards[positive] = rng.lognormal(np.log(rush_mean[positive]) - sigma * sigma / 2, sigma)
        output.update({"Intentos pase": attempts.mean(), "Pases completos": completions.mean(), "Acarreos": carries.mean(),
                       "Recepciones": np.nan, "Yardas pase": pass_yards.mean(),
                       "Yardas terrestres": rush_yards.mean(),
                       "_samples": {"Yardas de pase": pass_yards}})
        if prop_context:
            base_yards = max(0.0, float(player.get("_season_passing_yards", avg("passing_yards")) or 0.0))
            base_completions = max(0.0, float(player.get("_season_completions", avg("completions")) or 0.0))
            support = prop_support_text(player, prop_context, "pass")
            for candidate in (
                prop_recommendation(player, "Yardas de pase", pass_yards, base_yards,
                                    float(pass_yards.mean()), "yd", 180.5, support, prop_context),
                prop_recommendation(player, "Pases completos", completions, base_completions,
                                    float(completions.mean()), "completos", 15.5, support, prop_context),
            ):
                if candidate:
                    output["Props dinámicos"].append(candidate)
    else:
        targets = rng.poisson(avg("targets") * pass_volume, n)
        catch_rate = float(np.clip(avg("receptions") / max(avg("targets"), 1), 0.05, 0.95))
        receptions = np.minimum(targets, rng.poisson(targets * catch_rate))
        rec_mean = avg("receiving_yards") * receptions / max(avg("receptions"), 1.0) * pass_factor
        rec_yards = np.zeros(n)
        sigma = math.sqrt(math.log1p(0.48 ** 2))
        positive = rec_mean > 0
        rec_yards[positive] = rng.lognormal(np.log(rec_mean[positive]) - sigma * sigma / 2, sigma)
        carries = rng.poisson(avg("carries") * run_volume, n)
        rush_mean = avg("rushing_yards") * carries / max(avg("carries"), 1.0) * run_factor
        rush_yards = np.zeros(n)
        positive = rush_mean > 0
        rush_yards[positive] = rng.lognormal(np.log(rush_mean[positive]) - sigma * sigma / 2, sigma)
        output.update({"Intentos pase": np.nan, "Targets": targets.mean(), "Acarreos": carries.mean(),
                       "Recepciones": receptions.mean(), "Yardas recibidas": rec_yards.mean(),
                       "Yardas terrestres": rush_yards.mean(),
                       "_samples": {
                           "Recepciones": receptions,
                           "Yardas recibidas": rec_yards,
                           "Yardas terrestres": rush_yards,
                       }})
        if prop_context:
            base_receptions = max(0.0, float(player.get("_season_receptions", avg("receptions")) or 0.0))
            base_rec_yards = max(0.0, float(player.get("_season_receiving_yards", avg("receiving_yards")) or 0.0))
            base_rush_yards = max(0.0, float(player.get("_season_rushing_yards", avg("rushing_yards")) or 0.0))
            if position in {"RB", "FB"}:
                candidate = prop_recommendation(
                    player, "Yardas terrestres", rush_yards, base_rush_yards,
                    float(rush_yards.mean()), "yd", 35.5,
                    prop_support_text(player, prop_context, "run"), prop_context,
                )
                if candidate:
                    output["Props dinámicos"].append(candidate)
                if base_receptions >= 2.5:
                    candidate = prop_recommendation(
                        player, "Recepciones", receptions, base_receptions,
                        float(receptions.mean()), "rec", 2.5,
                        prop_support_text(player, prop_context, "pass"), prop_context,
                    )
                    if candidate:
                        output["Props dinámicos"].append(candidate)
            elif position in {"WR", "TE"}:
                for candidate in (
                    prop_recommendation(player, "Recepciones", receptions, base_receptions,
                                        float(receptions.mean()), "rec", 2.5,
                                        prop_support_text(player, prop_context, "pass"), prop_context),
                    prop_recommendation(player, "Yardas recibidas", rec_yards, base_rec_yards,
                                        float(rec_yards.mean()), "yd", 25.5,
                                        prop_support_text(player, prop_context, "pass"), prop_context),
                ):
                    if candidate:
                        output["Props dinámicos"].append(candidate)
    opportunities = max(0.0, float(player.get("rz_opportunities", 0.0)) * pace_factor * rz_weight)
    opportunities_10 = max(0.0, float(player.get("rz_opportunities_10", 0.0)) * pace_factor * rz_weight)
    observed_opps = max(0.0, float(player.get("rz_opportunities", 0.0)))
    observed_tds = max(0.0, float(player.get("rz_tds", 0.0)))
    td_rate = (observed_tds + 0.6) / (observed_opps + 5.0)  # prior suavizado
    if prop_context:
        phase = "run" if position in {"RB", "FB"} else "pass"
        opponent = prop_context.get("opponent")
        defense_metric = prop_context.get("metrics", {}).get(opponent, {})
        league_metrics = prop_context.get("league", {})
        td_key = "def_run_td_rate" if phase == "run" else "def_pass_td_rate"
        defense_td_delta = float(defense_metric.get(td_key, 0.0)) - float(league_metrics.get(td_key, 0.0))
        td_rate *= float(np.clip(1.0 + 5.0 * defense_td_delta, 0.75, 1.25))
    p_td = 1 - math.exp(-opportunities * td_rate)
    output["P(Anytime TD)"] = p_td
    output["Y20 opp/juego"] = opportunities
    output["Y10 opp/juego"] = opportunities_10
    if prop_context and position in {"RB", "FB", "WR", "TE"}:
        baseline_tds = max(0.0, float(player.get("_season_rushing_tds", 0.0) or 0.0)
                           + float(player.get("_season_receiving_tds", 0.0) or 0.0))
        baseline_td_probability = 1.0 - math.exp(-baseline_tds)
        td_candidate = anytime_td_recommendation(
            player, p_td, baseline_td_probability,
            prop_support_text(player, prop_context, "td", opportunities),
            prop_context,
        )
        if td_candidate:
            output["Props dinámicos"].append(td_candidate)
    return output


def build_manual_lines(slate: list[dict], odds_map: dict) -> pd.DataFrame:
    rows = []
    for g in slate:
        home, away = str(g["home_team"]), str(g["away_team"])
        auto = odds_map.get((away, home), {})
        rows.append({
            "game_id": str(g.get("game_id")), "Local": home, "Visitante": away,
            "Spread local": auto.get("home_spread", as_float(g.get("spread_line"), 0.0)) or 0.0,
            "Total": auto.get("total", as_float(g.get("total_line"), 42.5)) or 42.5,
            "ML local": auto.get("home_ml", as_float(g.get("home_moneyline"), 0.0)) or 0.0,
            "ML visitante": auto.get("away_ml", as_float(g.get("away_moneyline"), 0.0)) or 0.0,
            "Cuota spread local": auto.get("home_spread_odds", as_float(g.get("home_spread_odds"), -110)) or -110,
            "Cuota spread visita": auto.get("away_spread_odds", as_float(g.get("away_spread_odds"), -110)) or -110,
            "Cuota over": auto.get("over_odds", as_float(g.get("over_odds"), -110)) or -110,
            "Cuota under": auto.get("under_odds", as_float(g.get("under_odds"), -110)) or -110,
        })
    return pd.DataFrame(rows)


def make_opportunities(game, line, result, odds_map):
    home, away = str(game["home_team"]), str(game["away_team"])
    key = (away, home)
    ml_home, ml_away = float(line["ML local"]), float(line["ML visitante"])
    fair_home, fair_away = fair_probs(ml_home, ml_away)
    candidates = []
    if ml_home != 0 and ml_away != 0:
        candidates.extend([
            (f"{home} gana", result["home_win"], ml_home, fair_home, "Moneyline"),
            (f"{away} gana", result["away_win"], ml_away, fair_away, "Moneyline"),
        ])
    spread_fair_home, spread_fair_away = fair_probs(line["Cuota spread local"], line["Cuota spread visita"])
    candidates.extend([
        (f"{home} hándicap {float(line['Spread local']):+g}", result["home_cover"], line["Cuota spread local"], spread_fair_home, "Spread"),
        (f"{away} hándicap {-float(line['Spread local']):+g}", result["away_cover"], line["Cuota spread visita"], spread_fair_away, "Spread"),
    ])
    over_fair, under_fair = fair_probs(line["Cuota over"], line["Cuota under"])
    candidates.extend([
        (f"Más de {float(line['Total']):g}", result["over"], line["Cuota over"], over_fair, "Total"),
        (f"Menos de {float(line['Total']):g}", result["under"], line["Cuota under"], under_fair, "Total"),
    ])
    out = []
    for label, p, odds, fair, market in candidates:
        ev, edge = ev_edge(float(p), odds, fair)
        if ev is not None:
            out.append({"Partido": f"{away} @ {home}", "Apuesta": label, "Mercado": market,
                        "Prob. modelo": float(p), "Edge": edge, "EV/unidad": ev, "Cuota": odds})
    return out


def radar_score(value: float, league_value: float, scale: float, higher_is_better: bool = True) -> float:
    direction = 1.0 if higher_is_better else -1.0
    z = direction * (float(value) - float(league_value)) / max(scale, 1e-6)
    return float(np.clip(50 + 50 * np.tanh(z), 0, 100))


def matchup_radar(home: str, away: str, metrics: dict, league: dict) -> go.Figure:
    categories = ["Ataque pase", "Ataque carrera", "Defensa pase", "Defensa carrera", "Zona roja", "Disciplina"]

    def values(team):
        metric = metrics.get(team, {})
        return [
            radar_score(metric.get("off_pass_epa", 0.0), league.get("off_pass_epa", 0.0), 0.16),
            radar_score(metric.get("off_run_epa", 0.0), league.get("off_run_epa", 0.0), 0.14),
            radar_score(metric.get("def_pass_epa", 0.0), league.get("def_pass_epa", 0.0), 0.16, higher_is_better=False),
            radar_score(metric.get("def_run_epa", 0.0), league.get("def_run_epa", 0.0), 0.14, higher_is_better=False),
            radar_score(metric.get("redzone_td_pct", 0.52), league.get("redzone_td_pct", 0.52), 0.20),
            radar_score(metric.get("turnover_rate", 0.015), league.get("turnover_rate", 0.015), 0.012, higher_is_better=False),
        ]

    fig = go.Figure()
    for team, color in ((home, "#2563eb"), (away, "#f08a24")):
        scores = values(team)
        fig.add_trace(go.Scatterpolar(
            r=scores + [scores[0]], theta=categories + [categories[0]],
            name=team, fill="toself", opacity=0.70,
            line={"color": color, "width": 2},
            hovertemplate="%{theta}: %{r:.0f}/100<extra>" + team + "</extra>",
        ))
    fig.update_layout(
        template="plotly_dark", height=390, margin={"l": 38, "r": 38, "t": 35, "b": 30},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "y": -0.12, "x": 0.5, "xanchor": "center"},
        polar={
            "radialaxis": {"visible": True, "range": [0, 100], "tickvals": [25, 50, 75, 100],
                           "gridcolor": "#394353", "tickfont": {"color": "#a8b4c5", "size": 10}},
            "angularaxis": {"gridcolor": "#394353", "linecolor": "#536174", "tickfont": {"color": "#d7dee8", "size": 11}},
        },
    )
    return fig


def margin_distribution(sim: dict, home: str, spread: float) -> go.Figure:
    margins = np.asarray(sim["margin_samples"], dtype=float)
    threshold = -float(spread)  # el local cubre cuando margen + spread > 0
    lo = min(float(np.min(margins)), threshold) - 2
    hi = max(float(np.max(margins)), threshold) + 2
    edges = np.linspace(lo, hi, 75)
    centers = (edges[:-1] + edges[1:]) / 2
    widths = np.diff(edges)
    covered = margins > threshold
    counts_cover, _ = np.histogram(margins[covered], bins=edges)
    counts_other, _ = np.histogram(margins[~covered], bins=edges)
    density_cover = counts_cover / max(len(margins), 1) / widths
    density_other = counts_other / max(len(margins), 1) / widths

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=centers, y=density_cover, mode="lines", name=f"Cubre {home}",
        line={"color": "#16a36a", "width": 2}, fill="tozeroy", fillcolor="rgba(22,163,106,0.25)",
        hovertemplate="Margen %{x:+.1f} · densidad %{y:.3f}<extra>Cubre local</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=centers, y=density_other, mode="lines", name="No cubre local",
        line={"color": "#94a3b8", "width": 2}, fill="tozeroy", fillcolor="rgba(148,163,184,0.22)",
        hovertemplate="Margen %{x:+.1f} · densidad %{y:.3f}<extra>No cubre local</extra>",
    ))
    fig.add_vline(
        x=threshold, line_dash="dash", line_color="#dc2626", line_width=2,
        annotation_text=f"Hándicap local {spread:+.1f}", annotation_position="top right",
        annotation_font_color="#fb7185",
    )
    fig.add_vline(x=0, line_dash="dot", line_color="#475569", line_width=1)
    fig.update_layout(
        template="plotly_dark", height=330, margin={"l": 20, "r": 20, "t": 38, "b": 35},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Diferencial final (local − visitante)", yaxis_title="Frecuencia estimada por punto",
        legend={"orientation": "h", "y": 1.12, "x": 0},
        xaxis={"gridcolor": "#344152", "zeroline": False}, yaxis={"gridcolor": "#344152", "rangemode": "tozero"},
    )
    return fig


def player_yards_figure(player_outputs: list[dict]) -> go.Figure | None:
    plot_rows = []
    for player in player_outputs:
        role = player.get("Rol", "")
        if role.startswith("QB"):
            yardage = player.get("Yardas pase", np.nan)
            yard_label = "Pase"
        elif role.startswith("RB"):
            yardage = player.get("Yardas terrestres", np.nan)
            yard_label = "Carrera"
        else:
            yardage = player.get("Yardas recibidas", np.nan)
            yard_label = "Recepción"
        if pd.isna(yardage):
            continue
        plot_rows.append({
            "Jugador": f"{player.get('Equipo')} · {player.get('Jugador')}",
            "Yardas proyectadas": float(yardage),
            "Probabilidad de touchdown": float(player.get("P(Anytime TD)", 0.0)),
            "Tipo": yard_label,
        })
    if not plot_rows:
        return None
    frame = pd.DataFrame(plot_rows).sort_values("Yardas proyectadas")
    fig = px.bar(
        frame, x="Yardas proyectadas", y="Jugador", orientation="h", color="Probabilidad de touchdown",
        color_continuous_scale=["#dbeafe", "#f6c453", "#16a36a"], range_color=(0, 1),
        text=frame["Yardas proyectadas"].map(lambda v: f"{v:.0f} yd"),
        hover_data={"Tipo": True, "Probabilidad de touchdown": ":.1%", "Yardas proyectadas": ":.1f"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_layout(
        template="plotly_dark", height=max(250, 54 * len(frame)),
        margin={"l": 12, "r": 32, "t": 24, "b": 34},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Yardas proyectadas", yaxis_title="",
        coloraxis_colorbar={"title": "Prob. de touchdown", "tickformat": ".0%"},
        yaxis={"gridcolor": "rgba(0,0,0,0)"}, xaxis={"gridcolor": "#344152"},
    )
    return fig


def balanced_rank(rows: list[dict], limit: int, max_per_position: int = 4) -> list[dict]:
    """Rank by lowest model error while limiting each position and each player."""
    ordered = sorted(
        rows,
        key=lambda row: (
            float(row.get("Margen de error", 1.0)),
            -float(row.get("Confianza", 0.0)),
            -float(row.get("Ventaja enfrentamiento", 0.0)),
        ),
    )
    chosen, counts, seen_players = [], {}, set()
    for row in ordered:
        position = str(row.get("Posición") or "").upper()
        identity = (str(row.get("Equipo") or ""), str(row.get("Jugador") or ""))
        if position not in {"QB", "RB", "WR", "TE"}:
            continue
        if identity in seen_players or counts.get(position, 0) >= max_per_position:
            continue
        chosen.append(row)
        seen_players.add(identity)
        counts[position] = counts.get(position, 0) + 1
        if len(chosen) >= limit:
            break
    return chosen


def balanced_probability_rank(rows: list[dict], limit: int, max_per_position: int = 4,
                              probability_field: str = "Probabilidad") -> list[dict]:
    ordered = sorted(
        rows,
        key=lambda row: (
            -float(row.get(probability_field, 0.0)),
            float(row.get("Margen de error", 1.0)),
        ),
    )
    chosen, counts, seen = [], {}, set()
    for row in ordered:
        position = str(row.get("Posición") or "").upper()
        identity = (str(row.get("Equipo") or ""), str(row.get("Jugador") or ""))
        if position not in {"QB", "RB", "WR", "TE"} or identity in seen:
            continue
        if counts.get(position, 0) >= max_per_position:
            continue
        chosen.append(row)
        counts[position] = counts.get(position, 0) + 1
        seen.add(identity)
        if len(chosen) >= limit:
            break
    return chosen


def run_app():
    st.markdown("""
    <style>
    :root {color-scheme: dark;}
    .stApp, .main, [data-testid="stApp"], [data-testid="stAppViewContainer"] {background: #0e1117; color: #edf2f7;}
    [data-testid="stHeader"] {background: rgba(14,17,23,.96);}
    [data-testid="stSidebar"] {background: #111720;}
    [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], label, p, li {color: #d7dee8;}
    h1, h2, h3, h4 {color: #f4f7fb; letter-spacing: -.025em;}
    .block-container {max-width: 1500px; padding-top: 1.35rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {background: #171d27; color: #f4f7fb; border: 1px solid #293241; padding: 14px 16px; border-radius: 14px; box-shadow: 0 2px 10px rgba(0,0,0,.18);}
    [data-testid="stDataFrame"], [data-testid="stTable"] {background: #151a22; color: #e8edf5;}
    [data-baseweb="input"], [data-baseweb="select"] {background: #171d27; color: #edf2f7;}
    [data-testid="stTabs"] button {font-weight: 650;}
    div.stButton > button[kind="primary"] {background: #28558a; color: #fff; border: 0; border-radius: 10px; font-weight: 700;}
    .hero-card {background: #171d27; border: 1px solid #293241; border-left: 5px solid #4389ed; border-radius: 16px; padding: 18px 18px 14px; min-height: 180px; box-shadow: 0 5px 18px rgba(0,0,0,.24);}
    .hero-title {color: #a8b4c5; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 800; margin-bottom: 8px;}
    .hero-pick {color: #f4f7fb; font-size: 1.12rem; font-weight: 800; line-height: 1.25; margin-bottom: 5px;}
    .hero-game {color: #a8b4c5; font-size: .9rem; margin-bottom: 12px;}
    .hero-numbers {display: flex; justify-content: space-between; color: #d7dee8; font-size: .9rem; font-weight: 650;}
    .section-kicker {color:#a8b4c5; text-transform:uppercase; letter-spacing:.09em; font-size:.74rem; font-weight:800;}
    </style>
    """, unsafe_allow_html=True)
    st.markdown("# 🏈 NFL Slate Lab")
    st.markdown('<div class="section-kicker">Jornada · probabilidades · jugadores</div>', unsafe_allow_html=True)
    with st.expander("Glosario rápido de métricas", expanded=False):
        st.markdown(
            """
            - **Eficiencia de pase/carrera:** puntos esperados que se ganan o ceden por jugada. En defensa, un valor permitido más bajo (más negativo) es mejor.
            - **Tendencia Pase vs Carrera:** cuánto pasa un equipo por encima o debajo de lo esperado según la situación.
            - **Ventaja vs Casino (%):** diferencia entre la probabilidad del modelo y la probabilidad justa implícita en las cuotas.
            - **Retorno Esperado ($):** ganancia o pérdida media estimada por cada dólar apostado.
            - **Toques en Zona Roja/juego:** oportunidades del jugador en la yarda 20 o más cerca de la zona de anotación; la yarda 10 se muestra aparte.
            - **Margen de error:** incertidumbre combinada del resultado simulado y la ventaja del enfrentamiento; menor es mejor.
            """
        )
    with st.sidebar:
        st.header("Ajustes")
        try:
            odds_key_default = str(st.secrets.get("ODDS_API_KEY", st.secrets.get("THE_ODDS_API_KEY", "")))
            github_token = str(st.secrets.get("GITHUB_TOKEN", ""))
            github_repo = str(st.secrets.get("GITHUB_REPO", ""))
        except Exception:
            odds_key_default = ""
            github_token = ""
            github_repo = ""
        odds_key = st.text_input(
            "Clave The Odds API (opcional)", value=odds_key_default, type="password",
            help="Se carga desde ODDS_API_KEY en Streamlit Secrets.",
        )
        st.caption(f"Modelo: {SEASON_WEIGHT:.0%} temporada + {RECENT_WEIGHT:.0%} últimas {RECENT_WEEKS} · regresión al promedio {EPA_REGRESSION_TO_MEAN:.0%} · variación del marcador {MARGIN_SD:.1f} · {N_SIMULATIONS:,} simulaciones")
        st.caption("El clima se consulta en Open-Meteo; la clave de cuotas no se guarda en archivos.")
        if st.button("🔄 Actualizar Datos y Guardar Calibración", use_container_width=True):
            st.cache_data.clear()
            st.session_state["_injury_out_signature"] = None
            st.session_state["_pending_calibration_refresh"] = True
            st.rerun()

    try:
        schedule = load_schedule_rows()
    except Exception as exc:
        st.error(f"No se pudo cargar el calendario de nflreadpy: {exc}")
        st.stop()
    season, game_type, slate = find_current_slate(schedule)
    season_for_calibration = int(season or current_nfl_season())
    if st.session_state.pop("_pending_calibration_refresh", False):
        try:
            with st.spinner("Descargando datos recientes y recalibrando con resultados finalizados…"):
                fresh_pbp = load_pbp_rows(season_for_calibration)
                load_garbage_profile_rows(season_for_calibration)
                load_player_rows(season_for_calibration)
                load_snap_rows(season_for_calibration)
                load_injury_rows(season_for_calibration)
                update_teams = tuple(sorted({
                    str(team) for game in slate
                    for team in (game.get("home_team"), game.get("away_team")) if team
                }))
                load_espn_injury_rows(update_teams)
                completed_regular_weeks = completed_weeks(schedule, season_for_calibration, "REG")
                if completed_regular_weeks:
                    metrics_from_pbp(fresh_pbp, completed_regular_weeks, season_for_calibration, "REG", schedule)
                fresh_calibration = calibrate_score_model(schedule, season_for_calibration)
                fresh_calibration.update({
                    "season": season_for_calibration,
                    "updated_at_utc": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
                })
                saved_to_github, save_message = save_calibration_record(
                    github_repo, github_token, fresh_calibration
                )
                st.session_state["_calibration_refresh_result"] = (saved_to_github, save_message)
        except Exception as exc:
            st.session_state["_calibration_refresh_result"] = (False, f"Actualización incompleta: {exc}")
        st.session_state["_pending_calibration_refresh"] = False
        st.rerun()

    refresh_result = st.session_state.pop("_calibration_refresh_result", None)
    if refresh_result:
        if refresh_result[0]:
            st.success(refresh_result[1])
        else:
            st.warning(refresh_result[1])
    if not slate:
        st.info("No hay partidos próximos sin iniciar en el calendario disponible.")
        st.stop()
    week = int(slate[0].get("week") or 0)
    latest_game = latest_completed_game(schedule, season)
    latest_info = "Sin partido finalizado cargado para esta temporada"
    if latest_game:
        latest_info = (
            f"{latest_game.get('gameday')} · {latest_game.get('away_team')} "
            f"{latest_game.get('away_score')} @ {latest_game.get('home_team')} "
            f"{latest_game.get('home_score')}"
        )
    calibration_rows, calibration_read_error = load_calibration_history(github_repo, github_token)
    score_calibration = calibration_from_history(calibration_rows, season)
    if score_calibration["mae"] is None:
        accuracy_text = f"sin calibración guardada para mostrar ({score_calibration['games']} partidos)"
    else:
        accuracy_text = (
            f"MAE histórico {score_calibration['mae']:.1f} puntos "
            f"(temporada calibrada {score_calibration['season']}) · "
            f"sesgo {score_calibration['bias']:+.1f} · σ calibrada {score_calibration['score_sd']:.1f} "
            f"({score_calibration['games']} partidos)"
        )
    st.info(
        f"**Auditoría de datos** · Último partido finalizado: {latest_info} · "
        f"Temporada automática {season} · Precisión histórica: {accuracy_text} · "
        f"Última actualización: {score_calibration.get('updated_at_utc') or 'sin actualización manual'}"
    )
    if calibration_read_error:
        st.caption(calibration_read_error)
    game_type_label = {"REG": "Temporada regular", "POST": "Postemporada"}.get(str(game_type), str(game_type))
    st.subheader(f"Semana {week} · {game_type_label} · temporada {season}")
    st.write(f"{len(slate)} partidos próximos. Hora de calendario en zona Este de EE. UU.")

    odds_events, odds_error, odds_downloaded_at = load_odds(odds_key.strip()) if odds_key.strip() else ([], None, "Sin consulta: falta clave")
    st.caption(f"Hora exacta de descarga de cuotas The Odds API (UTC): {odds_downloaded_at}")
    odds_map = odds_by_event(odds_events)
    prop_event_ids = prop_events_for_slate(slate, odds_events)
    if odds_key.strip():
        prop_event_payloads, prop_odds_errors, prop_odds_downloaded_at = load_player_prop_odds(
            odds_key.strip(), prop_event_ids
        )
        player_prop_odds = player_prop_odds_by_game(prop_event_payloads)
        st.caption(f"Mercados de jugadores consultados por evento (caché 60 min), UTC: {prop_odds_downloaded_at}. Si una línea no está abierta, se usa la referencia del modelo.")
        if prop_odds_errors:
            st.caption(f"Algunos eventos aún no tienen mercados de jugadores: {len(prop_odds_errors)} consulta(s) omitida(s).")
    else:
        player_prop_odds = {}
    if odds_error:
        st.warning(f"Cuotas automáticas no disponibles: {odds_error} Puedes editar las líneas manualmente.")
    elif odds_key.strip() and not odds_events:
        st.warning("The Odds API no devolvió cuotas; puedes editar las líneas manualmente.")
    line_defaults = build_manual_lines(slate, odds_map)
    editable_cols = ["Spread local", "Total", "ML local", "ML visitante", "Cuota spread local", "Cuota spread visita", "Cuota over", "Cuota under"]
    line_column_config = {
        "game_id": None,
        "Spread local": st.column_config.NumberColumn("Hándicap local", format="%+.1f"),
        "Total": st.column_config.NumberColumn("Total de puntos", format="%.1f"),
        "ML local": st.column_config.NumberColumn("Momio ganador local", format="%+.0f"),
        "ML visitante": st.column_config.NumberColumn("Momio ganador visitante", format="%+.0f"),
        "Cuota spread local": st.column_config.NumberColumn("Momio hándicap local", format="%+.0f"),
        "Cuota spread visita": st.column_config.NumberColumn("Momio hándicap visitante", format="%+.0f"),
        "Cuota over": st.column_config.NumberColumn("Momio Más de", format="%+.0f"),
        "Cuota under": st.column_config.NumberColumn("Momio Menos de", format="%+.0f"),
    }
    if not odds_key.strip() or len(odds_map) < len(slate):
        st.markdown("#### Líneas del mercado")
        st.caption("Hándicap local: −3.5 significa que el equipo local es favorito por 3.5 puntos. Puedes editar cualquier campo.")
        edited = st.data_editor(line_defaults, use_container_width=True, hide_index=True,
                                disabled=[c for c in line_defaults.columns if c not in editable_cols],
                                column_config=line_column_config,
                                key="manual_lines")
    else:
        edited = line_defaults
        st.success("Cuotas de The Odds API cargadas para la jornada.")
        with st.expander("Ver/editar líneas cargadas"):
            edited = st.data_editor(line_defaults, use_container_width=True, hide_index=True,
                                    disabled=[c for c in line_defaults.columns if c not in editable_cols],
                                    column_config=line_column_config,
                                    key="odds_lines")

    if st.button("Analizar Toda la Jornada", type="primary", use_container_width=True):
        st.session_state["analysis_started"] = True
    if not st.session_state.get("analysis_started"):
        st.info("Presiona **Analizar Toda la Jornada** para calcular métricas y simulaciones.")
        st.stop()

    try:
        past_weeks = completed_weeks(schedule, season, "REG")
        pbp_rows = load_pbp_rows(season)
        player_rows = load_player_rows(season)
        snap_rows, snap_error = load_snap_rows(season)
        injury_rows, injury_error = load_injury_rows(season)
        espn_injury_rows, espn_injury_error = load_espn_injury_rows(
            tuple(sorted({str(team) for game in slate for team in (game.get("home_team"), game.get("away_team")) if team}))
        )
    except Exception as exc:
        st.error(f"No se pudieron descargar los datos estadísticos: {exc}")
        st.stop()
    if not past_weeks:
        st.warning("Aún no hay semanas regulares finalizadas; se usarán métricas neutrales cuando falten datos.")
    if injury_error:
        st.warning(injury_error)
    if snap_error:
        st.caption(f"Aviso de participación reciente: {snap_error}; se usará actividad de estadísticas semanales como respaldo.")
    if espn_injury_error:
        st.caption(f"Aviso del feed de lesiones ESPN: {espn_injury_error}")
    metrics, league, rz_players = metrics_from_pbp(pbp_rows, past_weeks, season, "REG", schedule)
    close_profile_error = None
    try:
        close_profile_rows = load_garbage_profile_rows(season)
    except Exception as exc:
        close_profile_rows = pbp_rows
        close_profile_error = str(exc)
    garbage_profiles = garbage_time_profiles(close_profile_rows, season, past_weeks)
    if close_profile_error:
        st.caption(f"El perfil histórico de cierres no se pudo cargar; se usa la jugada a jugada de esta temporada. Detalle: {close_profile_error}")
    player_stats = weighted_players(player_rows, season, "REG", past_weeks)
    player_stats = annotate_recent_participation(player_stats, player_rows, snap_rows, schedule, season)
    records = team_records(schedule, season)
    unavailable_ids, unavailable_names, injury_statuses = unavailable_player_keys(
        injury_rows, espn_injury_rows, season, week
    )
    players_by_game = {
        str(g["game_id"]): select_primary_players(player_stats, str(g["home_team"]), str(g["away_team"]), rz_players)
        for g in slate
    }

    # Las bajas oficiales se aplican una sola vez al cambiar el reporte, para
    # que una decisión manual del usuario sobreviva a los reruns de Streamlit.
    out_signature = tuple(sorted(
        (team, str(player["player_id"]))
        for game in slate
        for team, slot_players in players_by_game[str(game["game_id"])].items()
        for player in slot_players
        if (player_unavailable(player, team, unavailable_ids, unavailable_names)
            or not bool(player.get("_active_last2", True)))
    ))
    previous_out = set(st.session_state.get("_injury_out_signature") or ())
    if previous_out != set(out_signature):
        for g in slate:
            for team, slot_players in players_by_game[str(g["game_id"])].items():
                for player in slot_players:
                    identity = (team, str(player["player_id"]))
                    key = f"avail_{g['game_id']}_{player['player_id']}"
                    auto_inactive = (
                        player_unavailable(player, team, unavailable_ids, unavailable_names)
                        or not bool(player.get("_active_last2", True))
                    )
                    if auto_inactive:
                        st.session_state[key] = False
                    elif identity in previous_out and key in st.session_state:
                        st.session_state[key] = True
        st.session_state["_injury_out_signature"] = out_signature

    cards = []
    game_results = {}
    weather_map = {}
    progress = st.progress(0.0, text="Preparando partidos…")
    for i, game in enumerate(slate):
        home, away = str(game["home_team"]), str(game["away_team"])
        weather = weather_for_game(game)
        weather_map[str(game["game_id"])] = weather
        adverse = bool(weather.get("adverse", False))
        home_rest = float(as_float(game.get("home_rest"), 7) or 7)
        away_rest = float(as_float(game.get("away_rest"), 7) or 7)
        divisional = bool(int(as_float(game.get("div_game"), 0) or 0))
        home_mean = game_expected_score(home, away, metrics, league, home_rest, away_rest, True, divisional, adverse)
        away_mean = game_expected_score(away, home, metrics, league, away_rest, home_rest, False, divisional, adverse)
        home_mean = max(3.0, home_mean + score_calibration["bias"])
        away_mean = max(3.0, away_mean + score_calibration["bias"])
        rng = np.random.default_rng()
        common_pace = rng.normal(0, PACE_SD, N_SIMULATIONS)
        score_sd = float(score_calibration["score_sd"])
        home_score = np.maximum(0, np.rint(rng.normal(home_mean, score_sd, N_SIMULATIONS) + common_pace))
        away_score = np.maximum(0, np.rint(rng.normal(away_mean, score_sd, N_SIMULATIONS) + common_pace))
        home_pace = float(metrics.get(home, {}).get("plays_per_game", 60.0))
        away_pace = float(metrics.get(away, {}).get("plays_per_game", 60.0))
        third_down_lift = 6.0 * (
            (float(metrics.get(home, {}).get("third_down_pct", 0.39))
             + float(metrics.get(away, {}).get("third_down_pct", 0.39))) / 2 - 0.39
        )
        expected_plays = float(np.clip((home_pace + away_pace) / 2 + third_down_lift, 52, 72))
        play_count_samples = rng.poisson(expected_plays, N_SIMULATIONS)
        pace_samples = np.clip(play_count_samples / 60.0, 0.70, 1.30)
        margin = home_score - away_score
        total_score = home_score + away_score
        row_line = edited.loc[edited["game_id"].astype(str) == str(game["game_id"])].iloc[0]
        spread = float(row_line["Spread local"])
        total_line = float(row_line["Total"])
        home_win_raw = float(np.mean(margin > 0))
        away_win_raw = float(np.mean(margin < 0))
        home_cover_raw = float(np.mean(margin + spread > 0))
        away_cover_raw = float(np.mean(margin + spread < 0))
        over_raw = float(np.mean(total_score > total_line))
        under_raw = float(np.mean(total_score < total_line))
        home_win_cal = calibrate_probability(home_win_raw / max(home_win_raw + away_win_raw, 1e-9))
        home_cover_cal = calibrate_probability(home_cover_raw / max(home_cover_raw + away_cover_raw, 1e-9))
        over_cal = calibrate_probability(over_raw / max(over_raw + under_raw, 1e-9))
        result = {
            "home_mean": float(home_score.mean()), "away_mean": float(away_score.mean()),
            "home_win": home_win_cal, "away_win": 1.0 - home_win_cal,
            "tie": float(np.mean(margin == 0)),
            "home_cover": home_cover_cal, "away_cover": 1.0 - home_cover_cal,
            "over": over_cal, "under": 1.0 - over_cal,
            "home_score_samples": home_score, "away_score_samples": away_score,
            "margin_samples": margin, "total_samples": total_score,
            "means": (home_mean, away_mean),
            "pace_samples": pace_samples, "expected_plays": expected_plays,
        }
        game_results[str(game["game_id"])] = result
        cards.extend(make_opportunities(game, row_line, result, odds_map))
        progress.progress((i + 1) / len(slate), text=f"Simulando {away} @ {home}…")
    progress.empty()

    ranked_opportunities = sorted(cards, key=lambda x: x["EV/unidad"], reverse=True)
    st.markdown("## Oportunidades destacadas · Top 10 Mejores Picks Sólidos")
    st.caption("Selecciones con al menos 58% de probabilidad del modelo y momio de +150 o menor, ordenadas por confianza.")
    solid_picks = [
        pick for pick in ranked_opportunities
        if float(pick.get("Prob. modelo", 0.0)) >= 0.58
        and float(pick.get("Cuota", 0.0)) <= 150
    ]
    solid_picks.sort(
        key=lambda pick: (
            float(pick.get("Prob. modelo", 0.0)),
            float(pick.get("Edge") or 0.0),
            float(pick.get("EV/unidad", 0.0)),
        ),
        reverse=True,
    )
    top10_solid = solid_picks[:10]
    top3 = top10_solid[:3]
    if top3:
        hero_columns = st.columns(3, gap="medium")
        for index, (column, pick) in enumerate(zip(hero_columns, top3), 1):
            edge = pick.get("Edge")
            edge = float(edge) if edge is not None and not pd.isna(edge) else 0.0
            if edge > 0.08:
                color, badge = "#16a36a", "VENTAJA ALTA"
            elif edge > 0.04:
                color, badge = "#2563eb", "VENTAJA POSITIVA"
            else:
                color, badge = "#d6a21e", "MEJOR DISPONIBLE"
            probability = float(np.clip(pick["Prob. modelo"], 0.0, 1.0))
            short_reason = f"Ventaja vs Casino {edge:+.1%} · Retorno esperado {pick['EV/unidad']:+.3f} por dólar"
            with column:
                st.markdown(
                    f"<div class='hero-card' style='border:1px solid {color};border-left:5px solid {color}'>"
                    f"<div class='hero-title' style='color:{color}'>{badge} · #{index}</div>"
                    f"<div class='hero-pick'>{pick['Apuesta']}</div>"
                    f"<div class='hero-game'>{pick['Partido']} · {display_market(pick['Mercado'])}</div>"
                    f"<div class='hero-numbers'><span>Momio {float(pick['Cuota']):+.0f}</span>"
                    f"<span>Ventaja {edge:+.1%}</span></div></div>",
                    unsafe_allow_html=True,
                )
                st.progress(probability, text=f"Probabilidad del modelo · {probability:.1%}")
                st.caption(short_reason)
    else:
        st.info("No hay selecciones que cumplan ambos filtros: probabilidad del modelo de 58% o más y momio máximo de +150.")

    if len(top10_solid) > 3:
        st.markdown("#### Picks sólidos 4–10")
        remaining_picks = []
        for rank, pick in enumerate(top10_solid[3:], start=4):
            remaining_picks.append({"#": rank, **pick})
        remaining_frame = pd.DataFrame(remaining_picks)[
            ["#", "Partido", "Mercado", "Apuesta", "Prob. modelo", "Edge", "EV/unidad", "Cuota"]
        ]
        remaining_frame["Mercado"] = remaining_frame["Mercado"].map(display_market)
        remaining_frame = remaining_frame.rename(columns={"Mercado": "Tipo de apuesta"})
        st.dataframe(
            remaining_frame, use_container_width=True, hide_index=True,
            column_config={
                "Prob. modelo": st.column_config.ProgressColumn("Probabilidad del modelo", min_value=0.0, max_value=1.0, format="percent"),
                "Edge": st.column_config.NumberColumn("Ventaja vs Casino (%)", format="percent"),
                "EV/unidad": st.column_config.NumberColumn("Retorno Esperado ($)", format="$%+.3f"),
                "Cuota": st.column_config.NumberColumn("Momio", format="%+.0f"),
            },
        )

    extra_recommendations_container = st.container()

    st.markdown("### Tablero global de oportunidades")
    st.caption("Filtra por tipo de apuesta. La ventaja compara el modelo con la probabilidad justa de las cuotas; el retorno es por cada dólar apostado.")
    market_options = {"Todos": "Todos", "Ganador del partido": "Moneyline", "Hándicap": "Spread", "Total de puntos": "Total"}
    selected_market_label = st.radio("Tipo de apuesta", list(market_options), horizontal=True, key="market_filter")
    selected_market = market_options[selected_market_label]
    visible_opportunities = ranked_opportunities if selected_market == "Todos" else [
        row for row in ranked_opportunities if row["Mercado"] == selected_market
    ]
    if visible_opportunities:
        opportunity_frame = pd.DataFrame(visible_opportunities)[
            ["Partido", "Mercado", "Apuesta", "Prob. modelo", "Edge", "EV/unidad", "Cuota"]
        ]
        opportunity_frame["Mercado"] = opportunity_frame["Mercado"].map(display_market)
        st.dataframe(
            opportunity_frame,
            use_container_width=True,
            hide_index=True,
            height=min(480, 42 + 35 * len(opportunity_frame)),
            column_config={
                "Partido": st.column_config.TextColumn("Partido", width="medium"),
                "Mercado": st.column_config.TextColumn("Tipo de apuesta", width="small"),
                "Apuesta": st.column_config.TextColumn("Selección", width="large"),
                "Prob. modelo": st.column_config.ProgressColumn(
                    "Probabilidad del modelo", min_value=0.0, max_value=1.0, format="percent", width="medium"
                ),
                "Edge": st.column_config.NumberColumn("Ventaja vs Casino (%)", format="percent", width="small"),
                "EV/unidad": st.column_config.NumberColumn("Retorno Esperado ($)", format="$%+.3f", width="small"),
                "Cuota": st.column_config.NumberColumn("Momio", format="%+.0f", width="small"),
            },
        )
    else:
        st.info("No hay oportunidades para este filtro de mercado.")

    stat_columns = ["off_pass_epa", "off_run_epa", "def_pass_epa", "def_run_epa", "proe", "third_down_pct", "turnover_rate", "redzone_td_pct"]
    labels = {"off_pass_epa": "Eficiencia Pase Ataque", "off_run_epa": "Eficiencia Carrera Ataque",
              "def_pass_epa": "Eficiencia Defensiva contra Pase", "def_run_epa": "Eficiencia Defensiva contra Carrera",
              "proe": "Tendencia Pase vs Carrera", "third_down_pct": "Conversión en 3.er intento",
              "turnover_rate": "Pérdidas por jugada", "redzone_td_pct": "Touchdowns en zona roja"}
    player_recommendations = []
    anytime_td_candidates = []
    yardage_recommendations = []
    player_ranking_container = st.container()
    tabs = st.tabs([f"{g['away_team']} @ {g['home_team']}" for g in slate])
    for tab, game in zip(tabs, slate):
        with tab:
            game_id = str(game["game_id"])
            home, away = str(game["home_team"]), str(game["away_team"])
            sim = game_results[game_id]
            weather = weather_map[game_id]
            game_line = edited.loc[edited["game_id"].astype(str) == game_id].iloc[0]
            kickoff = game.get("_kickoff")
            st.markdown(f"### {away} @ {home}")
            st.caption(f"{game.get('stadium') or 'Estadio sin nombre'} · {kickoff.strftime('%a %b %d, %I:%M %p ET') if kickoff else game.get('gameday')} · techo: {game.get('roof') or 'desconocido'}")
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Marcador promedio", f"{home} {sim['home_mean']:.1f} – {sim['away_mean']:.1f} {away}")
            c2.metric(f"Prob. gana {home}", f"{sim['home_win']:.1%}")
            c3.metric(f"Prob. gana {away}", f"{sim['away_win']:.1%}")
            c4.metric(f"Prob. cubre hándicap {home}", f"{sim['home_cover']:.1%}")
            c5.metric(f"Prob. cubre hándicap {away}", f"{sim['away_cover']:.1%}")
            c6.metric("Divisional · descanso", f"{'Sí' if bool(int(as_float(game.get('div_game'), 0) or 0)) else 'No'} · {int(as_float(game.get('home_rest'), 7) or 7)}–{int(as_float(game.get('away_rest'), 7) or 7)} días")

            record_cols = st.columns(2)
            for col, team in zip(record_cols, (away, home)):
                team_record = records.get(team, {"w": 0, "l": 0, "t": 0, "pct": 0.5, "games": []})
                pressure_score, pressure_label = playoff_pressure(team_record, week)
                recent_scores = team_record.get("games", [])[-3:]
                score_text = " · ".join(
                    f"{('G' if item['team_score'] > item['opp_score'] else 'P' if item['team_score'] < item['opp_score'] else 'E')} "
                    f"{item['team_score']}-{item['opp_score']} vs {item['opponent']} ({item['date']})"
                    for item in reversed(recent_scores)
                ) or "Sin partidos finalizados"
                col.markdown(
                    f"**{team} récord (G-P-E):** {team_record['w']}-{team_record['l']}-{team_record['t']}  \n"
                    f"Últimos 3: {score_text}  \n"
                    f"Presión de postemporada (estimada): {pressure_label} · {pressure_score}/100"
                )
            st.caption("La presión de postemporada es un indicador estimado a partir del récord y la semana; no reemplaza la clasificación oficial.")

            if weather.get("covered"):
                st.info(f"Clima: estadio cubierto ({weather.get('roof')}). {weather.get('warning')}")
            elif weather.get("wind") is not None:
                weather_message = (
                    f"Clima Open-Meteo: viento {weather['wind']:.1f} km/h · "
                    f"precipitación {weather['precip']:.1f} mm/h · {weather['warning']}"
                )
                if weather.get("adverse"):
                    st.warning(weather_message)
                else:
                    st.success(weather_message)
            else:
                st.info(f"Clima: {weather.get('warning', 'sin pronóstico')}")

            radar_col, margin_col = st.columns([1, 1], gap="large")
            with radar_col:
                st.markdown("#### Perfil del enfrentamiento")
                st.plotly_chart(
                    matchup_radar(home, away, metrics, league),
                    use_container_width=True,
                    config={"displayModeBar": False, "responsive": True},
                    key=f"radar_{game_id}",
                )
            with margin_col:
                st.markdown("#### Distribución del diferencial")
                st.plotly_chart(
                    margin_distribution(sim, home, float(game_line["Spread local"])),
                    use_container_width=True,
                    config={"displayModeBar": False, "responsive": True},
                    key=f"margin_{game_id}",
                )

            st.markdown("#### Métricas combinadas: temporada regular + últimas cuatro semanas")
            team_metric_rows = []
            for team in (home, away):
                values = metrics.get(team, {})
                row = {"Equipo": team}
                for key in stat_columns:
                    value = values.get(key, 0.0)
                    if key in {"third_down_pct", "turnover_rate", "redzone_td_pct"}:
                        row[labels[key]] = f"{value:.1%}"
                    elif key == "proe":
                        row[labels[key]] = f"{value:.1f} puntos sobre expectativa"
                    else:
                        row[labels[key]] = f"{value:+.3f}"
                team_metric_rows.append(row)
            st.dataframe(pd.DataFrame(team_metric_rows), use_container_width=True, hide_index=True)
            st.caption("En las métricas defensivas, un valor de eficiencia permitido más bajo (más negativo) indica que la defensa limita mejor al rival.")

            st.markdown("#### Jugadores principales · Monte Carlo")
            st.caption("Plantilla ofensiva: QB titular y jugadores con promedio ponderado de las últimas 4 semanas de al menos 2.5 pases dirigidos o 3.5 acarreos por partido. Si no tuvo actividad en ninguno de los últimos 2 juegos del equipo, aparece inactivo automáticamente.")
            game_players = players_by_game.get(game_id, {})
            all_active = {}
            availability_columns = st.columns(2)
            for col, team in zip(availability_columns, (away, home)):
                with col:
                    st.markdown(f"**{team}**")
                    team_slots = game_players.get(team, [])
                    for p in team_slots:
                        if p.get("replacement_only"):
                            continue
                        check_key = f"avail_{game_id}_{p['player_id']}"
                        injury_unavailable = player_unavailable(p, team, unavailable_ids, unavailable_names)
                        activity_inactive = not bool(p.get("_active_last2", True))
                        automatically_inactive = injury_unavailable or activity_inactive
                        default_available = not automatically_inactive
                        if automatically_inactive and check_key not in st.session_state:
                            st.session_state[check_key] = False
                        injury_status = (injury_statuses.get((team, str(p["player_id"])))
                                         or injury_statuses.get((team, normalize_player_name(p["name"]))))
                        status_parts = []
                        if injury_unavailable:
                            status_parts.append(f"LESIÓN: {injury_status or 'no disponible'}")
                        if activity_inactive:
                            status_parts.append("sin actividad en últimos 2 juegos")
                        status_note = f" · {', '.join(status_parts)}" if status_parts else ""
                        all_active[p["player_id"]] = st.checkbox(
                            f"Disponible · {p['slot']} · {p['name']}{status_note}",
                            value=default_available,
                            key=check_key,
                        )
                    qb_starter = next((p for p in team_slots if p["slot"] == "QB"), None)
                    qb_backup = next((p for p in team_slots if p.get("replacement_only")), None)
                    if qb_backup:
                        starter_active = all_active.get(qb_starter["player_id"], True) if qb_starter else True
                        if not starter_active:
                            check_key = f"avail_{game_id}_{qb_backup['player_id']}"
                            backup_injury = player_unavailable(qb_backup, team, unavailable_ids, unavailable_names)
                            backup_inactive = not bool(qb_backup.get("_active_last2", True))
                            backup_out = backup_injury or backup_inactive
                            if backup_out and check_key not in st.session_state:
                                st.session_state[check_key] = False
                            backup_status = (injury_statuses.get((team, str(qb_backup["player_id"])))
                                             or injury_statuses.get((team, normalize_player_name(qb_backup["name"]))))
                            backup_notes = []
                            if backup_injury:
                                backup_notes.append(f"LESIÓN: {backup_status or 'no disponible'}")
                            if backup_inactive:
                                backup_notes.append("sin actividad en últimos 2 juegos")
                            status_note = f" · {', '.join(backup_notes)}" if backup_notes else ""
                            all_active[qb_backup["player_id"]] = st.checkbox(
                                f"Disponible · QB reemplazo · {qb_backup['name']}{status_note}",
                                value=not backup_out, key=check_key
                            )
                        else:
                            all_active[qb_backup["player_id"]] = True

            # Copias mutables para redistribuir el uso de los jugadores ausentes.
            projection_players = {team: [dict(p) for p in game_players.get(team, [])] for team in (home, away)}
            absent_teammates = {}
            for team in (home, away):
                squad = projection_players[team]
                absent = [p for p in squad if not all_active.get(p["player_id"], True)]
                absent_teammates[team] = [p["name"] for p in absent if not p.get("replacement_only")]
                active = [p for p in squad if all_active.get(p["player_id"], True)]
                receivers = [p for p in active if p["position"].upper() in {"RB", "FB", "WR", "TE"}]
                rushers = [p for p in active if p["position"].upper() in {"RB", "FB", "QB"}]
                for out in absent:
                    if out["slot"] == "QB":
                        backup = next((p for p in squad if p.get("replacement_only") and all_active.get(p["player_id"], True)), None)
                        if backup:
                            for stat in ("attempts", "completions", "passing_yards"):
                                backup[stat] = backup.get(stat, 0.0) + max(0.0, out.get(stat, 0.0))
                            backup["slot"] = "QB"
                    total_targets = max(0.0, out.get("targets", 0.0))
                    if receivers and total_targets:
                        denom = sum(max(p.get("targets", 0.0), 0.1) for p in receivers)
                        for p in receivers:
                            share = max(p.get("targets", 0.0), 0.1) / denom
                            p["targets"] += total_targets * share
                            p["receptions"] += max(0.0, out.get("receptions", 0.0)) * share
                            p["receiving_yards"] += max(0.0, out.get("receiving_yards", 0.0)) * share
                            p["rz_opportunities"] += max(0.0, out.get("rz_opportunities", 0.0)) * share
                            p["rz_opportunities_10"] += max(0.0, out.get("rz_opportunities_10", 0.0)) * share
                            p["rz_tds"] += max(0.0, out.get("rz_tds", 0.0)) * share
                            p["rz_tds_10"] += max(0.0, out.get("rz_tds_10", 0.0)) * share
                    total_carries = max(0.0, out.get("carries", 0.0))
                    if rushers and total_carries:
                        denom = sum(max(p.get("carries", 0.0), 0.1) for p in rushers)
                        for p in rushers:
                            share = max(p.get("carries", 0.0), 0.1) / denom
                            p["carries"] += total_carries * share
                            p["rushing_yards"] += max(0.0, out.get("rushing_yards", 0.0)) * share
                            p["rz_opportunities"] += max(0.0, out.get("rz_opportunities", 0.0)) * share
                            p["rz_opportunities_10"] += max(0.0, out.get("rz_opportunities_10", 0.0)) * share
                            p["rz_tds"] += max(0.0, out.get("rz_tds", 0.0)) * share
                            p["rz_tds_10"] += max(0.0, out.get("rz_tds_10", 0.0)) * share

            player_outputs = []
            rng = np.random.default_rng()
            pace_factor = float(np.mean(sim["pace_samples"]))
            for team in (away, home):
                opponent = home if team == away else away
                opp_metric = metrics.get(opponent, {})
                pass_factor, expected_air_yards = passing_matchup_factor(metrics, league, opponent, team)
                trench_edge = float(metrics.get(team, {}).get("off_yards_before_contact", 0.0)
                                    - league.get("off_yards_before_contact", 0.0))
                run_factor = float(np.clip(
                    1 + 0.10 * (opp_metric.get("def_run_epa", 0.0) - league.get("def_run_epa", 0.0))
                    + 0.025 * trench_edge, 0.85, 1.15
                ))
                if weather.get("adverse"):
                    pass_factor *= 0.98
                team_score_samples = sim["home_score_samples"] if team == home else sim["away_score_samples"]
                opponent_score_samples = sim["away_score_samples"] if team == home else sim["home_score_samples"]
                deficit = opponent_score_samples - team_score_samples
                script_pass = np.clip(1.0 + deficit / 32.0, 0.80, 1.20)
                script_run = np.clip(1.0 - deficit / 38.0, 0.82, 1.18)
                proe_usage = float(np.clip(1.0 + float(metrics.get(team, {}).get("proe", 0.0)) / 100.0, 0.85, 1.15))
                script_pass *= proe_usage
                script_run /= proe_usage
                trailing_blowout = deficit > 14
                leading_blowout = deficit < -14
                own_close = garbage_profiles.get(team, {})
                rival_close = garbage_profiles.get(opponent, {})
                league_close = garbage_profiles.get("__league__", {})
                own_trail_share = float(own_close.get("trail_pass_share", league_close.get("trail_pass_share", 0.68)))
                league_trail_share = float(league_close.get("trail_pass_share", 0.68))
                own_trailing_yards = float(own_close.get("trail_pass_yards_per_play", league_close.get("trail_pass_yards_per_play", 5.5)))
                league_own_trailing_yards = float(league_close.get("trail_pass_yards_per_play", 5.5))
                rival_trailing_yards = float(rival_close.get("def_vs_trailing_pass_yards_per_play", league_close.get("def_vs_trailing_pass_yards_per_play", 5.5)))
                league_trailing_yards = float(league_close.get("def_vs_trailing_pass_yards_per_play", 5.5))
                own_lead_run_share = float(own_close.get("lead_run_share", league_close.get("lead_run_share", 0.65)))
                league_lead_run_share = float(league_close.get("lead_run_share", 0.65))
                own_lead_run_yards = float(own_close.get("lead_run_yards_per_play", league_close.get("lead_run_yards_per_play", 4.0)))
                league_own_lead_run_yards = float(league_close.get("lead_run_yards_per_play", 4.0))
                rival_lead_run_yards = float(rival_close.get("def_vs_leading_run_yards_per_play", league_close.get("def_vs_leading_run_yards_per_play", 4.0)))
                league_lead_run_yards = float(league_close.get("def_vs_leading_run_yards_per_play", 4.0))
                if float(own_close.get("trail_plays", 0.0)) < 10:
                    own_trail_share = league_trail_share
                    own_trailing_yards = league_own_trailing_yards
                if float(rival_close.get("def_vs_trailing_pass_plays", 0.0)) < 10:
                    rival_trailing_yards = league_trailing_yards
                if float(own_close.get("lead_plays", 0.0)) < 10:
                    own_lead_run_share = league_lead_run_share
                    own_lead_run_yards = league_own_lead_run_yards
                if float(rival_close.get("def_vs_leading_run_plays", 0.0)) < 10:
                    rival_lead_run_yards = league_lead_run_yards
                pass_profile_reliability = min(
                    float(own_close.get("trail_plays", 0.0)) / (float(own_close.get("trail_plays", 0.0)) + 40.0),
                    float(rival_close.get("def_vs_trailing_pass_plays", 0.0)) / (float(rival_close.get("def_vs_trailing_pass_plays", 0.0)) + 40.0),
                )
                run_profile_reliability = min(
                    float(own_close.get("lead_plays", 0.0)) / (float(own_close.get("lead_plays", 0.0)) + 40.0),
                    float(rival_close.get("def_vs_leading_run_plays", 0.0)) / (float(rival_close.get("def_vs_leading_run_plays", 0.0)) + 40.0),
                )
                close_pass_boost = float(np.clip(
                    0.08 + 0.22 * (own_trail_share - league_trail_share)
                    + 0.012 * (own_trailing_yards - league_own_trailing_yards)
                    + 0.018 * (rival_trailing_yards - league_trailing_yards), 0.03, 0.24
                )) * pass_profile_reliability
                close_run_boost = float(np.clip(
                    0.08 + 0.22 * (own_lead_run_share - league_lead_run_share)
                    + 0.012 * (own_lead_run_yards - league_own_lead_run_yards)
                    + 0.020 * (rival_lead_run_yards - league_lead_run_yards), 0.03, 0.24
                )) * run_profile_reliability
                home_record = records.get(home, {"pct": 0.5, "w": 0, "l": 0})
                away_record = records.get(away, {"pct": 0.5, "w": 0, "l": 0})
                playoff_urgency = max(playoff_pressure(home_record, week)[0], playoff_pressure(away_record, week)[0]) / 100.0
                divisional_game = bool(int(as_float(game.get("div_game"), 0) or 0))
                for p in projection_players[team]:
                    if not all_active.get(p["player_id"], True):
                        continue
                    if p.get("replacement_only") and any(
                        starter["slot"] == "QB" and all_active.get(starter["player_id"], True)
                        for starter in projection_players[team]
                    ):
                        continue
                    close_sensitivity = (0.75 if divisional_game else 1.0) * (1.0 - 0.45 * playoff_urgency)
                    player_position = p["position"].upper()
                    player_pass_script = script_pass.copy()
                    player_run_script = script_run.copy()
                    if player_position in {"QB", "WR", "TE"}:
                        player_pass_script *= np.where(
                            trailing_blowout, 1.0 + close_pass_boost * close_sensitivity, 1.0
                        )
                    role_number = 1
                    if player_position in {"RB", "FB"}:
                        role_number = int(str(p.get("slot", "RB1")).replace("RB", "").replace("FB", "") or 1)
                        is_rotation_back = role_number >= 2
                        if is_rotation_back:
                            player_run_script *= np.where(
                                leading_blowout, 1.0 + close_run_boost * close_sensitivity, 1.0
                            )
                        else:
                            player_run_script *= np.where(
                                leading_blowout, 1.0 - 0.30 * close_run_boost * close_sensitivity, 1.0
                            )
                    garbage_note = None
                    if player_position in {"QB", "WR", "TE"} and float(np.mean(trailing_blowout)) > 0.05:
                        garbage_note = (
                            f"Alto riesgo de guion desbalanceado en {np.mean(trailing_blowout):.1%} de simulaciones: "
                            f"el equipo genera {own_trailing_yards:.1f} yardas por pase al ir abajo; "
                            f"la defensa rival permite "
                            f"{rival_trailing_yards:.1f} yardas por pase en cierres; ajuste reducido por "
                            f"urgencia/divisional (×{close_sensitivity:.2f})."
                        )
                    elif player_position in {"RB", "FB"} and float(np.mean(leading_blowout)) > 0.05:
                        rotation_reason = (
                            f"el rol {p.get('slot', 'RB')} recibe más acarreos de rotación"
                            if role_number >= 2 else "el volumen del corredor principal se modera por rotación"
                        )
                        garbage_note = (
                            f"Alto riesgo de guion desbalanceado en {np.mean(leading_blowout):.1%} de simulaciones: "
                            f"el equipo corre {own_lead_run_share:.1%} y gana {own_lead_run_yards:.1f} yardas por acarreo "
                            f"al ir muy arriba; {rotation_reason}; el rival permite "
                            f"{rival_lead_run_yards:.1f} yardas por carrera en cierres; ajuste reducido por "
                            f"urgencia/divisional (×{close_sensitivity:.2f})."
                        )
                    prop_context = {
                        "opponent": opponent, "metrics": metrics, "league": league,
                        "pace_factor": pace_factor, "pass_factor": pass_factor,
                        "run_factor": run_factor, "weather_adverse": bool(weather.get("adverse")),
                        "expected_plays": sim["expected_plays"], "air_yards": expected_air_yards,
                        "proe": float(metrics.get(team, {}).get("proe", 0.0)),
                        "trench_edge": trench_edge,
                        "garbage_note": garbage_note,
                        "projected_for": sim["home_mean"] if team == home else sim["away_mean"],
                        "projected_against": sim["away_mean"] if team == home else sim["home_mean"],
                        "absent_teammates": absent_teammates.get(team, []),
                    }
                    projected = project_player(
                        p, pace_factor, pass_factor, run_factor, 1.0, N_SIMULATIONS, rng, prop_context,
                        pace_samples=sim["pace_samples"], pass_script=player_pass_script,
                        run_script=player_run_script,
                    )
                    player_outputs.append(projected)
                    yard_specs = []
                    if player_position == "QB":
                        yard_specs.append((
                            "player_pass_yds", "Yardas de pase",
                            float(p.get("_season_passing_yards", p.get("passing_yards", 0.0)) or 0.0), 180.5,
                        ))
                    elif player_position in {"RB", "FB"}:
                        yard_specs.append((
                            "player_rush_yds", "Yardas terrestres",
                            float(p.get("_season_rushing_yards", p.get("rushing_yards", 0.0)) or 0.0), 35.5,
                        ))
                        base_receptions = float(p.get("_season_receptions", p.get("receptions", 0.0)) or 0.0)
                        if base_receptions >= 2.5:
                            yard_specs.append(("player_receptions", "Recepciones", base_receptions, 2.5))
                    else:
                        yard_specs.extend((
                            (
                                "player_reception_yds", "Yardas recibidas",
                                float(p.get("_season_receiving_yards", p.get("receiving_yards", 0.0)) or 0.0), 25.5,
                            ),
                            (
                                "player_receptions", "Recepciones",
                                float(p.get("_season_receptions", p.get("receptions", 0.0)) or 0.0), 2.5,
                            ),
                        ))
                    for yard_market, sample_key, yard_base, yard_minimum in yard_specs:
                        yard_sample = projected.get("_samples", {}).get(sample_key)
                        if yard_sample is None:
                            continue
                        yard_quotes = player_prop_odds.get(
                            (game_id, normalize_player_name(p["name"]), yard_market), {}
                        )
                        yard_pick = yardage_prop_candidate(
                            p, yard_sample, yard_market, yard_base, yard_minimum, prop_context, yard_quotes
                        )
                        if yard_pick:
                            yard_pick.update({"Partido": f"{away} @ {home}", "Rol": p["slot"]})
                            yardage_recommendations.append(yard_pick)
                    if p["position"].upper() in {"RB", "FB", "WR", "TE"}:
                        y20 = float(projected.get("Y20 opp/juego", 0.0))
                        y10 = float(projected.get("Y10 opp/juego", 0.0))
                        td_confidence = float(projected.get("P(Anytime TD)", 0.0))
                        if (y20 > 0 or y10 > 0) and 0.35 <= td_confidence <= 0.78:
                            td_matchup = matchup_quality(p, prop_context, "td")
                            td_quotes = player_prop_odds.get(
                                (game_id, normalize_player_name(p["name"]), "player_anytime_td"), {}
                            )
                            fair_td_probability = as_float(td_quotes.get("fair_yes"))
                            anytime_td_candidates.append({
                                "Jugador": p["name"], "Equipo": team,
                                "Partido": f"{away} @ {home}", "Rol": p["slot"],
                                "Posición": "RB" if p["position"].upper() == "FB" else p["position"].upper(),
                                "Confianza": td_confidence,
                                "Cuota justa": american_odds_from_probability(td_confidence),
                                "Momio real": as_float(td_quotes.get("yes_odds")),
                                "Ventaja vs Casino (%)": (
                                    td_confidence - fair_td_probability
                                    if fair_td_probability is not None else None
                                ),
                                "Ventaja enfrentamiento": td_matchup,
                                "Margen de error": 0.70 * (1.0 - td_confidence) + 0.30 * (1.0 - td_matchup),
                                "Oportunidades Y20": y20, "Oportunidades Y10": y10,
                            })
                    # Solo se agregan mercados permitidos para su posición,
                    # después del filtro de disponibilidad y la redistribución.
                    player_recommendations.extend(projected.get("Props dinámicos", []))
            if player_outputs:
                st.markdown("##### Yardas proyectadas · color = probabilidad de touchdown")
                player_figure = player_yards_figure(player_outputs)
                if player_figure is not None:
                    st.plotly_chart(
                        player_figure,
                        use_container_width=True,
                        config={"displayModeBar": False, "responsive": True},
                        key=f"player_chart_{game_id}",
                    )
                table = pd.DataFrame(player_outputs).drop(columns=["Props dinámicos", "_samples"], errors="ignore")
                table = table.rename(columns={
                    "Rol": "Rol activo", "Intentos pase": "Intentos de pase",
                    "Pases completos": "Pases completos", "Targets": "Pases dirigidos",
                    "Acarreos": "Acarreos", "Recepciones": "Recepciones",
                    "Yardas pase": "Yardas de pase", "Yardas recibidas": "Yardas recibidas",
                    "Yardas terrestres": "Yardas terrestres",
                    "P(Anytime TD)": "Probabilidad de touchdown",
                    "Y20 opp/juego": "Toques en Zona Roja/juego",
                    "Y10 opp/juego": "Toques dentro de yarda 10/juego",
                })
                for colname in ["Probabilidad de touchdown"]:
                    if colname in table:
                        table[colname] = table[colname].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
                for colname in table.columns:
                    if colname in {"Intentos de pase", "Pases completos", "Pases dirigidos", "Acarreos", "Recepciones", "Yardas de pase", "Yardas terrestres", "Yardas recibidas", "Toques en Zona Roja/juego", "Toques dentro de yarda 10/juego"}:
                        table[colname] = table[colname].map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
                st.dataframe(table, use_container_width=True, hide_index=True)
            else:
                st.warning("No hay jugadores principales disponibles para mostrar.")
            st.caption(f"Líneas usadas: hándicap local {float(game_line['Spread local']):+g} · total {float(game_line['Total']):g}. Prob. Más de {sim['over']:.1%} · Menos de {sim['under']:.1%}. Simulaciones: {N_SIMULATIONS:,}.")

    with extra_recommendations_container:
        st.markdown("## Recomendaciones Extra")
        surprise_col, td_col = st.columns(2, gap="large")
        with surprise_col:
            st.markdown("#### Top 5 Sorpresas con Valor")
            underdog_picks = [
                pick for pick in ranked_opportunities
                if pick.get("Mercado") == "Moneyline"
                and float(pick.get("Cuota") or 0.0) >= 140
                and float(pick.get("EV/unidad") or 0.0) > 0
            ]
            underdog_picks.sort(
                key=lambda pick: (float(pick.get("EV/unidad") or 0.0), float(pick.get("Edge") or 0.0)),
                reverse=True,
            )
            if underdog_picks:
                surprise_frame = pd.DataFrame(underdog_picks[:5])[
                    ["Partido", "Apuesta", "Prob. modelo", "Edge", "EV/unidad", "Cuota"]
                ]
                st.dataframe(
                    surprise_frame, use_container_width=True, hide_index=True,
                    column_config={
                        "Prob. modelo": st.column_config.ProgressColumn(
                            "Probabilidad del modelo", min_value=0.0, max_value=1.0, format="percent"
                        ),
                        "Edge": st.column_config.NumberColumn("Ventaja vs Casino (%)", format="percent"),
                        "EV/unidad": st.column_config.NumberColumn("Retorno Esperado ($)", format="$%+.3f"),
                        "Cuota": st.column_config.NumberColumn("Momio", format="%+.0f"),
                    },
                )
            else:
                st.info("No hay momios de ganador para equipos desfavorecidos (+140 o mayores) con retorno esperado positivo.")
        with td_col:
            st.markdown("#### Top 6 Candidatos a Touchdown en cualquier momento")
            top_td = balanced_probability_rank(
                anytime_td_candidates, limit=6, max_per_position=4, probability_field="Confianza"
            )
            if top_td:
                td_frame = pd.DataFrame(top_td)[[
                    "Jugador", "Equipo", "Partido", "Posición", "Rol", "Confianza", "Momio real",
                    "Cuota justa", "Ventaja vs Casino (%)", "Ventaja enfrentamiento",
                    "Margen de error", "Oportunidades Y20", "Oportunidades Y10",
                ]]
                td_frame["Confianza"] = td_frame["Confianza"].map(lambda value: f"{value:.1%}")
                for colname in ("Momio real", "Cuota justa"):
                    td_frame[colname] = td_frame[colname].map(
                        lambda value: f"{value:+.0f}" if pd.notna(value) else "Sin mercado"
                    )
                td_frame["Ventaja vs Casino (%)"] = td_frame["Ventaja vs Casino (%)"].map(
                    lambda value: f"{value:+.1%}" if pd.notna(value) else "Sin momio"
                )
                td_frame["Ventaja enfrentamiento"] = td_frame["Ventaja enfrentamiento"].map(lambda value: f"{value:.1%}")
                td_frame["Margen de error"] = td_frame["Margen de error"].map(lambda value: f"{value:.1%}")
                for colname in ("Oportunidades Y20", "Oportunidades Y10"):
                    td_frame[colname] = td_frame[colname].map(lambda value: f"{value:.2f}")
                td_frame = td_frame.rename(columns={
                    "Confianza": "Probabilidad de touchdown",
                    "Ventaja enfrentamiento": "Ventaja del enfrentamiento (%)",
                    "Oportunidades Y20": "Toques en Zona Roja/juego",
                    "Oportunidades Y10": "Toques dentro de yarda 10/juego",
                    "Margen de error": "Margen de error (%)",
                })
                st.dataframe(td_frame, use_container_width=True, hide_index=True)
            else:
                st.info("No hay candidatos activos con probabilidad de touchdown de 35% o más y oportunidades en zona roja.")

    with player_ranking_container:
        st.markdown("#### Top 12 Recomendaciones de Jugadores (Props)")
        st.caption("Solo jugadores disponibles con actividad en al menos uno de los últimos dos partidos. Máximo 4 jugadores por posición; ordenado por menor margen de error del modelo y el rival.")
        top_props = balanced_rank(player_recommendations, limit=12, max_per_position=4)
        if top_props:
            recommendations = pd.DataFrame(top_props)
            for colname in ("Diferencia base-modelo", "Confianza", "Ventaja enfrentamiento", "Margen de error"):
                recommendations[colname] = recommendations[colname].map(lambda p: f"{p:.1%}")
            recommendations = recommendations.rename(columns={
                "Posición": "Posición", "Prop": "Tipo de recomendación",
                "Línea guía": "Línea de referencia", "Confianza": "Probabilidad simulada",
                "Diferencia base-modelo": "Cambio base a modelo (%)",
                "Ventaja enfrentamiento": "Ventaja del enfrentamiento (%)",
                "Margen de error": "Margen de error (%)",
            })
            st.dataframe(recommendations, use_container_width=True, hide_index=True)
        else:
            st.info("No hay jugadores disponibles para generar recomendaciones de props.")

        st.markdown("#### Top 12 Jugadores Destacados en Yardas y Recepciones")
        st.caption("Usa líneas reales de yardas o recepciones cuando están publicadas; si faltan, toma la referencia ajustada del modelo. Orden: mayor probabilidad de acierto y, en empate, menor margen de error.")
        top_yardage = balanced_probability_rank(
            yardage_recommendations, limit=12, max_per_position=4, probability_field="Probabilidad"
        )
        if top_yardage:
            yard_frame = pd.DataFrame(top_yardage)[[
                "Jugador", "Equipo", "Partido", "Posición", "Rol", "Mercado",
                "Selección", "Origen de línea", "Probabilidad", "Momio real",
                "Cuota justa", "Ventaja vs Casino (%)", "Margen de error",
                "Sustentación Estadística",
            ]]
            for colname in ("Probabilidad", "Margen de error"):
                yard_frame[colname] = yard_frame[colname].map(lambda value: f"{value:.1%}")
            for colname in ("Ventaja vs Casino (%)",):
                yard_frame[colname] = yard_frame[colname].map(
                    lambda value: f"{value:+.1%}" if pd.notna(value) else "Sin momio"
                )
            for colname in ("Momio real", "Cuota justa"):
                yard_frame[colname] = yard_frame[colname].map(
                    lambda value: f"{value:+.0f}" if pd.notna(value) else "Sin mercado"
                )
            st.dataframe(yard_frame, use_container_width=True, hide_index=True)
        else:
            st.info("No hubo proyecciones de yardas disponibles para crear este ranking.")

    with st.expander("Metodología y datos"):
        st.markdown(
            """
            - Se excluyen jugadas del cuarto periodo con probabilidad de victoria menor de 5% o mayor de 95%. El modelo combina **60% de toda la temporada regular, corregida por la fuerza de los rivales, + 40% de las últimas cuatro semanas**, con semivida de dos semanas para esa ventana reciente.
            - La eficiencia por jugada se contrae **15% hacia el promedio**. En defensa, una eficiencia permitida más baja (más negativa) significa mejor defensa. Ataque y defensa incluyen rendimiento separado en casa y de visita.
            - La zona roja considera series que llegan a la yarda 20 o más cerca; el porcentaje de touchdown es series con touchdown entre las que llegan a esa zona. La tendencia de pase frente a carrera, conversión en tercer intento y pérdidas se ponderan en las mismas ventanas.
            - La desviación de puntos y el sesgo se recalibran con errores secuenciales de los partidos ya finalizados de esta temporada; el MAE y el número de partidos aparecen en el banner. Los pronósticos no usan el resultado del partido que evalúan para medir el error.
            - La calibración guardada se reutiliza al abrir la app. Solo el botón lateral borra cachés, vuelve a consultar nflreadpy y ESPN, recalcula el error histórico y agrega una fila a historial_calibracion.csv en GitHub. Sin permisos de escritura, conserva una copia local e informa el estado.
            - Las 50,000 trayectorias de marcador comparten sus resultados con las proyecciones de jugadores. El ritmo parte de las jugadas por equipo y la conversión en tercer intento; el marcador de cada trayectoria cambia el volumen de pases y acarreos, y la tendencia de pase del equipo modifica esa mezcla.
            - La defensa contra el pase se compara por profundidad corta, media o profunda con la profundidad media aérea del ataque. El ajuste terrestre combina eficiencia de carrera permitida y yardas antes del contacto cuando ese campo está disponible en los datos.
            - Para la fuerza de equipos se excluyen cierres decididos del cuarto periodo. Para props se conservan todas las jugadas de las cuatro temporadas regulares más recientes, con más peso a las temporadas nuevas, y se mide por ataque y defensa el pase y las yardas al ir abajo, y los acarreos y yardas al liderar. El ajuste especial se activa solo cuando la trayectoria simulada supera 14 puntos; se modera en juegos divisionales y con mayor presión estimada de postemporada.
            - Las cuotas automáticas son el valor mediano entre casas disponibles; sin clave, se editan las líneas en la tabla. La ventaja compara el modelo con la probabilidad justa de las cuotas y el retorno esperado es por dólar apostado.
            - The Odds API consulta por evento los mercados disponibles de touchdown, yardas de pase, carrera, yardas recibidas y recepciones, con caché de una hora. Si una casa aún no publica la línea, el ranking usa la referencia calculada por el modelo.
            - Intentos, pases dirigidos, recepciones y acarreos se simulan con Poisson; yardas con Log-normal. Touchdown en cualquier momento usa oportunidades dentro de la zona roja y de la yarda 10, con suavizado para muestras pequeñas.
            - ESPN (cache de 30 minutos) y `load_injuries()` marcan como no disponibles a jugadores Out, IR, Doubtful o Suspended. También puedes desmarcar manualmente; ambas bajas se excluyen del ranking y redistribuyen uso entre compañeros activos.
            - La actividad se comprueba en los dos partidos más recientes ya disputados por cada equipo: cuenta participación ofensiva en estadísticas semanales o jugadas ofensivas registradas. Quien no aparece en ninguno queda inactivo automáticamente; las posiciones RB, WR y TE se ordenan por toques, pases dirigidos y jugadas ofensivas de esas dos semanas. El QB titular se conserva como referencia.
            - La plantilla incluye al QB titular y jugadores con participación ofensiva reciente. Para proyectar props, cada posición usa sus mercados válidos y el Top 12 limita a cuatro jugadores por posición.
            - El margen de error combina 70% de incertidumbre de la probabilidad simulada y 30% de calidad del enfrentamiento; menor es mejor. Props de yardas/recepciones requieren 58–78% de confianza; touchdown, 35–78%.
            - La sustentación incluye volumen reciente ponderado, defensa rival contra el pase corto y la carrera, touchdowns permitidos, marcador esperado, ritmo, clima y compañeros fuera cuyo uso se redistribuye.
            - Es un modelo aproximado basado en ventanas cortas; las proyecciones y probabilidades no garantizan resultados.
            """
        )


run_app()
