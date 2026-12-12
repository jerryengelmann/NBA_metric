from urllib.parse import quote
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sqlalchemy import create_engine

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")


STATS = {
    "FG2_MADE": "off", "FG2_MISSED": "off", "FG3_MADE": "off", "FG3_MISSED": "off", "FT_MADE": "off", "FT_MISSED": "off",
    "OREB": "off", "AST": "off", "TOV": "off",
    "DREB": "def", "STL": "def", "BLK": "def",
    "PF": "all",
}

# How strongly a player's estimate is pulled toward the league average, in possessions, is the lambda per stat
# that 05_career_rates.py chose and saved in career_lambdas. The parameters below are chosen here.

# season_decay: games of the current season count fully. A game from n seasons ago counts weight ** n.
# Listed from 1 down: while the weights are tied (as long as there's only one season), the first one, 1, is used.
SEASON_WEIGHTS = np.array([1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
# Kalman filter: how fast a player's true rate changes, per day. 1e-7 adds as much uncertainty in a year
# as a rate measured on 1 / (365 × 1e-7) ≈ 27,000 possessions has.
DRIFTS = np.array([1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5])
# Days after which a game counts half for the league average that estimates are pulled toward
LEAGUE_HALF_LIFE = 365

# ----- Loading the data -----

def possessions_per_player_game():
    # The lineups table has one row per possession, with the 10 players on the floor in home1-home5 and away1-away5.
    one_row_per_player = []
    for column in ["home1", "home2", "home3", "home4", "home5"]:
        one_row_per_player.append(f"SELECT game_id, {column} AS player_id, home_possession AS offense FROM lineups")
    for column in ["away1", "away2", "away3", "away4", "away5"]:
        one_row_per_player.append(f"SELECT game_id, {column} AS player_id, 1 - home_possession AS offense FROM lineups")
    possessions = pd.read_sql(f"""
        SELECT game_id, player_id, SUM(offense) AS off_poss, COUNT(*) - SUM(offense) AS def_poss
        FROM ({" UNION ALL ".join(one_row_per_player)}) AS player_possessions
        GROUP BY game_id, player_id
    """, engine)
    return possessions.astype({"game_id": str, "player_id": int, "off_poss": float, "def_poss": float})

def load_player_games():
    # Games without lineups (skipped in Part 1's 05_lineups.py) drop out here.
    # In player_game_log, FGM and FGA include the 3-pointers.
    possessions = possessions_per_player_game()
    box = pd.read_sql("""
        SELECT PLAYER_ID, GAME_ID, GAME_DATE,
            FGM - FG3M AS FG2_MADE,
            (FGA - FG3A) - (FGM - FG3M) AS FG2_MISSED,
            FG3M AS FG3_MADE,
            FG3A - FG3M AS FG3_MISSED,
            FTM AS FT_MADE,
            FTA - FTM AS FT_MISSED,
            OREB, AST, TOV, DREB, STL, BLK, PF
        FROM player_game_log
    """, engine)
    box = box.astype({"GAME_ID": str, "PLAYER_ID": int})
    games = box.merge(possessions, left_on=["GAME_ID", "PLAYER_ID"], right_on=["game_id", "player_id"])
    # Game IDs look like 0022600098: digits 4 and 5 are the year the season starts (26 for 2026-27).
    # The season is named by the year it ends: 2026-27 is 2027.
    games["season"] = (2000 + games["GAME_ID"].str[3:5].astype(int) + 1).astype(str)
    games["day"] = (pd.to_datetime(games["GAME_DATE"]) - pd.Timestamp("1990-01-01")).dt.days
    games = games.sort_values(["day", "PLAYER_ID"]).reset_index(drop=True)
    if games.duplicated(["PLAYER_ID", "day"]).any():
        raise SystemExit("player_game_log has more than one row for a player on the same date")
    return games

def load_league_lambdas():
    lambdas = pd.read_sql("SELECT * FROM career_lambdas", engine).set_index("stat")["lambda"]
    missing = [stat for stat in STATS if stat not in lambdas.index]
    if missing:
        raise SystemExit(f"career_lambdas has no lambda for {', '.join(missing)}: run 05_career_rates.py first")
    return lambdas[list(STATS)].to_numpy(float)

def counts_and_possessions(games):
    counts = games[list(STATS)].to_numpy(float)
    possessions = np.column_stack([
        games["off_poss"] if base == "off" else games["def_poss"] if base == "def" else games["off_poss"] + games["def_poss"]
        for base in STATS.values()
    ]).astype(float)
    return counts, possessions

# ----- Predicting -----
# Methods:
#   league        the league average
#   season_decay  Ridge on all earlier games: this season's games count fully, older seasons' games less
#   kalman        Kalman filter: his true rate can change a little every day

def season_decay_estimates(history, season_years, this_season, p, league, league_lambda):
    # Ridge with one row per player and season so far (this season up to the latest date added),
    # one column per player.
    # Target: his rate in that season minus the league average.
    # Sample weight: his possessions in that season × season weight ** seasons ago.
    # One row per season gives the same Ridge as one row per game, just with far fewer rows.
    # Only the players p who play on this date are needed: with one column per player and no intercept,
    # other players' rows don't change their coefficients.
    # Stats counted per the same possessions are fitted together, each with its own lambda.
    # Returns the estimates for players p: (season weights, players, stats).
    estimates = np.tile(league, (len(SEASON_WEIGHTS), len(p), 1))  # without any data: the league average
    for base in ["off", "def", "all"]:
        columns = [s for s, stat_base in enumerate(STATS.values()) if stat_base == base]
        season_possessions = history["season_possessions"][:this_season + 1, p, columns[0]]  # (seasons so far, players p)
        row_season, row_player = np.nonzero(season_possessions)
        n_rows = len(row_player)
        if n_rows == 0:
            continue
        X = np.zeros((n_rows, len(p)))
        X[np.arange(n_rows), row_player] = 1
        possessions = season_possessions[row_season, row_player]
        rates = history["season_counts"][row_season, p[row_player]][:, columns] / possessions[:, None]
        seasons_ago = season_years[this_season] - season_years[row_season]
        for w, season_weight in enumerate(SEASON_WEIGHTS):
            sample_weight = possessions * season_weight ** seasons_ago
            ridge = Ridge(alpha=league_lambda[columns], fit_intercept=False, solver="cholesky")
            ridge.fit(X, rates - league[columns], sample_weight=sample_weight)
            coefficients = np.atleast_2d(ridge.coef_)  # (stats, players p), also when there's only one stat
            estimates[w][:, columns] = league[columns] + coefficients.T
    return estimates

def empty_history(n_players, n_stats, n_seasons):
    # What the methods remember about earlier dates
    return {
        "season_counts": np.zeros((n_seasons, n_players, n_stats)),  # each player's totals per season
        "season_possessions": np.zeros((n_seasons, n_players, n_stats)),
        # Each player's estimates after his latest game, per season weight and per drift
        "season_decay": np.zeros((len(SEASON_WEIGHTS), n_players, n_stats)),
        "kalman_mean": np.zeros((len(DRIFTS), n_players, n_stats)),
        "kalman_variance": np.zeros((len(DRIFTS), n_players, n_stats)),
        "last_day": np.zeros(n_players),
        "seen": np.zeros(n_players, bool),
        "league_counts": np.zeros(n_stats),  # all players' earlier games added up, older dates counting less
        "league_possessions": np.zeros(n_stats),
        "league_day": 0,  # the date the league sums were last brought up to date
    }

def league_average(history, counts, possessions):
    # League average per stat over all earlier dates, older dates counting less.
    # Only on the first date there's no league average yet: use that date's.
    return np.divide(history["league_counts"], history["league_possessions"], out=counts.sum(0) / possessions.sum(0),
                     where=history["league_possessions"] > 0)

def predictions(history, p, league):
    # Every method's prediction for players p on this date: their estimates after their previous game.
    # Players without an earlier game get the league average.
    seen = history["seen"][p][:, None]
    return {
        "league": np.tile(league, (len(p), 1)),  # (players, stats)
        "season_decay": np.where(seen, history["season_decay"][:, p], league),  # (season weights, players, stats)
        "kalman": np.where(seen, history["kalman_mean"][:, p], league),  # (drifts, players, stats)
    }

def add_games(history, p, counts, possessions, day, season_years, this_season, league_lambda):
    # Add this date's games of players p (in season number this_season) and update their estimates.
    # Returns the league average including this date.
    weight = 0.5 ** ((day - history["league_day"]) / LEAGUE_HALF_LIFE)
    history["league_counts"] = history["league_counts"] * weight + counts.sum(0)
    history["league_possessions"] = history["league_possessions"] * weight + possessions.sum(0)
    history["league_day"] = day
    league = history["league_counts"] / history["league_possessions"]

    history["season_counts"][this_season, p] += counts
    history["season_possessions"][this_season, p] += possessions
    history["season_decay"][:, p] = season_decay_estimates(history, season_years, this_season, p, league, league_lambda)

    # Kalman filter. A new player starts at the league average, with variance 1 / lambda. For everyone else
    # the variance has grown by drift × days since his previous game. This date's game then updates both.
    seen = history["seen"][p][:, None]
    gap = day - history["last_day"][p]
    mean = np.where(seen, history["kalman_mean"][:, p], league)
    variance = np.where(seen, history["kalman_variance"][:, p] + DRIFTS[:, None, None] * gap[None, :, None],
                        1 / league_lambda)
    gain = variance / (1 + variance * possessions)
    history["kalman_mean"][:, p] = mean + gain * (counts - mean * possessions)
    history["kalman_variance"][:, p] = gain  # the variance after the update
    history["last_day"][p] = day
    history["seen"][p] = True
    return league

# ----- Scoring -----

def squared_error(predicted_rate, counts, possessions):
    # Squared error of the rate, times possessions: every possession counts once.
    # A game with 0 possessions of that kind gets rate 0 and counts 0. Summed over players: one value per stat.
    rate = np.divide(counts, possessions, out=np.zeros_like(possessions), where=possessions > 0)
    return ((rate - predicted_rate) ** 2 * possessions).sum(axis=-2)

def with_chosen_parameters(estimates, earlier_errors):
    # Each method's estimates (players, stats), per stat with the parameter value
    # that had the lowest error on the dates scored so far
    chosen = {}
    for name, estimate in estimates.items():
        if name in earlier_errors:
            best = earlier_errors[name].argmin(axis=0)  # per stat, the row of the best parameter value
            chosen[name] = np.column_stack([estimate[best[s], :, s] for s in range(len(STATS))])
        else:
            chosen[name] = estimate
    return chosen

def best_method_estimates(chosen, total_errors):
    # Per stat, the estimates of the method with the lowest error on the dates scored so far
    names = list(total_errors)
    best = np.array([total_errors[name] for name in names]).argmin(axis=0)  # per stat, the best method
    return np.column_stack([chosen[names[best[s]]][:, s] for s in range(len(STATS))])

def add_errors(estimates, chosen, counts, possessions, earlier_errors, total_errors):
    # This date's errors: of every parameter value, for choosing the parameters,
    # and of each method with its chosen parameters, for comparing the methods
    for name in earlier_errors:
        earlier_errors[name] += squared_error(estimates[name], counts, possessions)
    for name in total_errors:
        total_errors[name] += squared_error(chosen[name], counts, possessions)

def estimates_at_date(history, p, league, earlier_errors, total_errors):
    # The estimates of players p at this date, including its games, with the parameters and methods
    # chosen on all dates up to and including this one: (players, stats)
    estimates = {
        "league": np.tile(league, (len(p), 1)),
        "season_decay": history["season_decay"][:, p],  # (season weights, players, stats)
        "kalman": history["kalman_mean"][:, p],  # (drifts, players, stats)
    }
    return best_method_estimates(with_chosen_parameters(estimates, earlier_errors), total_errors)

def predict_every_date(games, counts, possessions, player, n_players, league_lambda):
    # Date by date: score every player's estimates after his previous game against this date's games,
    # then add this date's games. Returns the errors and the estimates after each date (one row per player game).
    n_stats = len(STATS)
    season_years, season_index = np.unique(games["season"].astype(int), return_inverse=True)
    history = empty_history(n_players, n_stats, len(season_years))
    # Squared errors summed over all dates so far, for every parameter value. Last axis: stats.
    earlier_errors = {
        "season_decay": np.zeros((len(SEASON_WEIGHTS), n_stats)),
        "kalman": np.zeros((len(DRIFTS), n_stats)),
    }
    # Squared errors summed over all dates, each date with the parameters chosen on the dates before it
    total_errors = {name: np.zeros(n_stats) for name in ["league", "season_decay", "kalman"]}
    written = []

    # The games are sorted by date, so the estimates come out in the same order as the games
    for day, rows in sorted(games.groupby("day").indices.items()):
        p, c, e = player[rows], counts[rows], possessions[rows]
        this_season = season_index[rows[0]]  # all games of a date are in one season
        predicted = predictions(history, p, league_average(history, c, e))
        add_errors(predicted, with_chosen_parameters(predicted, earlier_errors), c, e, earlier_errors, total_errors)
        league = add_games(history, p, c, e, day, season_years, this_season, league_lambda)
        written.append(estimates_at_date(history, p, league, earlier_errors, total_errors))
    return total_errors, earlier_errors, np.vstack(written)

def chosen_parameters(earlier_errors, league_lambda):
    # The parameters and methods chosen on all dates, i.e. the ones the next date would be predicted with.
    # * marks a value at the edge of its list.
    grids = {
        "season_decay": ("older season weight", SEASON_WEIGHTS),
        "kalman": ("drift", DRIFTS),
    }
    chosen = pd.DataFrame(index=list(STATS))
    chosen["lambda (from 05)"] = league_lambda.astype(int)
    for name, (label, values) in grids.items():
        best = earlier_errors[name].argmin(axis=0)  # per stat, the row of the best parameter value
        chosen[name] = [f"{label} {values[i]:g}" + ("*" if i in (0, len(values) - 1) else "") for i in best]
    return chosen

def save_estimates(games, estimates):
    # Every player game with his estimate per possession after that date's games, from that date and earlier ones
    table = pd.DataFrame(estimates, columns=list(STATS))
    table.insert(0, "game_date", games["GAME_DATE"].to_numpy())
    table.insert(1, "player_id", games["PLAYER_ID"].to_numpy())
    table.to_sql("rates_by_date", engine, if_exists="replace", index=False)
    print(f"\nWrote {len(table)} player games to rates_by_date: each stat per possession (as in STATS)")

# ----- Run -----

def main():
    games = load_player_games()
    league_lambda = load_league_lambdas()
    counts, possessions = counts_and_possessions(games)
    player_ids, player = np.unique(games["PLAYER_ID"], return_inverse=True)  # player: each row's player as 0, 1, 2, ...
    print(f"{len(games)} player games")

    total_errors, earlier_errors, estimates = predict_every_date(games, counts, possessions, player, len(player_ids),
                                                                 league_lambda)

    print("\nTomorrow's stats: squared error per possession over all dates,")
    print("each date predicted with the parameters that did best on all dates before it")
    errors = pd.DataFrame(total_errors, index=list(STATS))
    print(errors.round(1).to_string())
    print("\nParameters chosen on all dates (* = at the edge of its list)")
    chosen = chosen_parameters(earlier_errors, league_lambda)
    chosen["best method"] = errors.idxmin(axis=1)
    print(chosen.to_string())
    save_estimates(games, estimates)

main()
