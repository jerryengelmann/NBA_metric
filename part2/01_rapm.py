from urllib.parse import quote
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from sqlalchemy import create_engine, inspect

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

DAILY = False  # True: one RAPM per date of SEASON, each using all possessions up to and including that date
SEASON = "2027"  # only used when DAILY is True. Seasons are named by the year they end: 2027 is 2026-27.

LAMBDAS = [1000, 1500, 2000, 3000, 4000, 8000, 16000]  # values cross-validation tries, for offense and defense
FOLDS = 5

def make_penalty(off_lambda, def_lambda, players, columns):
    # Lambda for the player columns, a penalty of 1 for the season and home columns: next to their many
    # possessions it changes nothing, but it keeps the equations solvable for a season without games yet
    penalty = np.ones(len(columns))
    for player in players:
        penalty[columns[("off", player)]] = off_lambda
        penalty[columns[("def", player)]] = def_lambda
    return penalty

def ridge(XtX, Xty, penalty):
    # Ridge regression in closed form: (X'X + penalty)^-1 X'y
    return spsolve((XtX + sparse.diags(penalty)).tocsc(), Xty)

def coefficient_covariance(XtX, X, y, coef, penalty):
    # Residual variance times (X'X + penalty)^-1. The square roots of its diagonal are the standard errors.
    # Only columns with data count as estimated: early in daily mode, many players haven't played yet.
    rows = X.shape[0]
    used_columns = np.count_nonzero(np.asarray(abs(X).sum(axis=0)).ravel())
    residual_variance = ((y - X @ coef) ** 2).sum() / (rows - used_columns - 1)
    return residual_variance * np.linalg.inv((XtX + sparse.diags(penalty)).toarray())

def cross_validate(X, y, game_ids, players, columns):
    games = sorted(set(game_ids))
    np.random.default_rng(0).shuffle(games)
    fold_of_game = {game: i % FOLDS for i, game in enumerate(games)}
    fold = np.array([fold_of_game[game] for game in game_ids])

    squared_errors = {}
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        XtX = X[train].T @ X[train]
        Xty = X[train].T @ y[train]
        for off_lambda in LAMBDAS:
            for def_lambda in LAMBDAS:
                coef = ridge(XtX, Xty, make_penalty(off_lambda, def_lambda, players, columns))
                error = ((y[test] - X[test] @ coef) ** 2).sum()
                squared_errors[(off_lambda, def_lambda)] = squared_errors.get((off_lambda, def_lambda), 0) + error

    # Total squared error: rows are offensive lambdas, columns defensive lambdas
    table = pd.Series(squared_errors)
    print(table.unstack().round(1))
    return table.idxmin()

def player_estimates(X, coef, players, columns, game_date):
    possessions_per_column = np.asarray(X.sum(axis=0)).ravel()

    rows = []
    for player in players:
        off_poss = int(possessions_per_column[columns[("off", player)]])
        def_poss = int(possessions_per_column[columns[("def", player)]])
        if off_poss + def_poss == 0:
            continue
        rows.append({
            "game_date": game_date,
            "player_id": player,
            "off_poss": off_poss,
            "def_poss": def_poss,
            "orapm": coef[columns[("off", player)]],
            "drapm": coef[columns[("def", player)]],
        })
    rapm = pd.DataFrame(rows)

    # Center the ratings: weighted by possessions, offense and defense each sum to 0
    off_shift = (rapm["off_poss"] * rapm["orapm"]).sum() / rapm["off_poss"].sum()
    def_shift = (rapm["def_poss"] * rapm["drapm"]).sum() / rapm["def_poss"].sum()
    rapm["orapm"] -= off_shift
    rapm["drapm"] -= def_shift

    # Each possession has 5 players on offense and 5 on defense. Adding this to the season
    # coefficients keeps every prediction the same as before centering.
    season_shift = 5 * off_shift + 5 * def_shift
    return rapm, season_shift

df = pd.read_sql("""
    SELECT lineups.*, games.GAME_DATE
    FROM lineups
    JOIN (SELECT DISTINCT GAME_ID, GAME_DATE FROM team_game_log) AS games
    ON lineups.game_id = games.GAME_ID
""", engine)

# Game IDs look like 0022600098: digits 4 and 5 are the year the season starts (26 for 2026-27).
# The season is named by the year it ends: 2026-27 is 2027.
df["season"] = (2000 + df["game_id"].str[3:5].astype(int) + 1).astype(str)

home_columns = ["home1", "home2", "home3", "home4", "home5"]
away_columns = ["away1", "away2", "away3", "away4", "away5"]
players = sorted(set(df[home_columns + away_columns].to_numpy().ravel()))
seasons = sorted(df["season"].unique())

# Every player gets an offense and a defense column, every season a season and a home column
columns = {}
for player in players:
    columns[("off", player)] = len(columns)
for player in players:
    columns[("def", player)] = len(columns)
for season in seasons:
    columns[("season", season)] = len(columns)
for season in seasons:
    columns[("home", season)] = len(columns)

X = sparse.lil_matrix((len(df), len(columns)))
y = np.zeros(len(df))

for i, possession in enumerate(df.itertuples()):
    home = [possession.home1, possession.home2, possession.home3, possession.home4, possession.home5]
    away = [possession.away1, possession.away2, possession.away3, possession.away4, possession.away5]

    if possession.home_possession == 1:
        offense, defense = home, away
        X[i, columns[("home", possession.season)]] = 1
    else:
        offense, defense = away, home

    for player in offense:
        X[i, columns[("off", player)]] = 1
    for player in defense:
        X[i, columns[("def", player)]] = 1
    X[i, columns[("season", possession.season)]] = 1

    y[i] = possession.points

X = X.tocsr()

# Lambda should really be determined on full past seasons, not on the running one.
# That's faster, and it keeps the running season out of sample, so the estimates can be tested on it.
off_lambda, def_lambda = cross_validate(X, y, df["game_id"].to_numpy(), players, columns)
print(f"Best lambdas: offense {off_lambda}, defense {def_lambda}")
penalty = make_penalty(off_lambda, def_lambda, players, columns)

if not DAILY:
    XtX = X.T @ X
    coef = ridge(XtX, X.T @ y, penalty)
    rapm, season_shift = player_estimates(X, coef, players, columns, df["GAME_DATE"].max())

    covariance = coefficient_covariance(XtX, X, y, coef, penalty)
    off = [columns[("off", player)] for player in rapm["player_id"]]
    dfn = [columns[("def", player)] for player in rapm["player_id"]]
    rapm["orapm_se"] = np.sqrt(covariance[off, off])
    rapm["drapm_se"] = np.sqrt(covariance[dfn, dfn])
    for season in seasons:
        print(f"{season}: season {coef[columns[('season', season)]] + season_shift:.3f}, home {coef[columns[('home', season)]]:.3f}")

    rapm.to_sql("rapm", engine, if_exists="replace", index=False)
    print(f"Wrote {len(rapm)} players to rapm")
else:
    # One fit per date, skipping dates that are already in the table
    dates = sorted(df.loc[df["season"] == SEASON, "GAME_DATE"].unique())
    if inspect(engine).has_table("rapm_daily"):
        existing = set(pd.read_sql("SELECT DISTINCT game_date FROM rapm_daily", engine)["game_date"])
        dates = [date for date in dates if date not in existing]

    game_dates = df["GAME_DATE"].to_numpy()
    for date in dates:
        upto = game_dates <= date
        XtX = X[upto].T @ X[upto]
        coef = ridge(XtX, X[upto].T @ y[upto], penalty)
        rapm, season_shift = player_estimates(X[upto], coef, players, columns, date)

        covariance = coefficient_covariance(XtX, X[upto], y[upto], coef, penalty)
        off = [columns[("off", player)] for player in rapm["player_id"]]
        dfn = [columns[("def", player)] for player in rapm["player_id"]]
        rapm["orapm_se"] = np.sqrt(covariance[off, off])
        rapm["drapm_se"] = np.sqrt(covariance[dfn, dfn])
        rapm.to_sql("rapm_daily", engine, if_exists="append", index=False)

        # Season and home coefficients for this date, needed to predict possessions
        baseline = pd.DataFrame([{
            "game_date": date,
            "season_coef": coef[columns[("season", SEASON)]] + season_shift,
            "home_coef": coef[columns[("home", SEASON)]],
        }])
        baseline.to_sql("rapm_daily_baseline", engine, if_exists="append", index=False)
        print(f"Wrote {len(rapm)} players for {date}")
