from urllib.parse import quote
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import RidgeCV
from sqlalchemy import create_engine

engine = create_engine("mysql+pymysql://nba:" + quote("change-this-password") + "@localhost/nba")

STATS = {
    "FG2_MADE": "off", "FG2_MISSED": "off", "FG3_MADE": "off", "FG3_MISSED": "off", "FT_MADE": "off", "FT_MISSED": "off",
    "OREB": "off", "AST": "off", "TOV": "off",
    "DREB": "def", "STL": "def", "BLK": "def",
    "PF": "all",
}

# How strongly each player is pulled toward the league average, in possessions:
# career rate = (his stat total + lambda × league average) / (his possessions + lambda)
LAMBDAS = np.array([2 ** i for i in range(16)])
FOLDS = 10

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
    # In player_game_log, FGM and FGA include the 3-pointers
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
    return box.merge(possessions, left_on=["GAME_ID", "PLAYER_ID"], right_on=["game_id", "player_id"])

def counts_and_possessions(games):
    counts = games[list(STATS)].to_numpy(float)
    possessions = np.column_stack([
        games["off_poss"] if base == "off" else games["def_poss"] if base == "def" else games["off_poss"] + games["def_poss"]
        for base in STATS.values()
    ]).astype(float)
    return counts, possessions

def fold_per_game(game_ids):
    games = sorted(set(game_ids))
    np.random.default_rng(0).shuffle(games)
    fold_of_game = {game: i % FOLDS for i, game in enumerate(games)}
    return np.array([fold_of_game[game] for game in game_ids])

# ----- Choosing lambda with RidgeCV -----
# Two rows per player game: one for the possessions in which he got the stat (target 1), one for the possessions
# in which he didn't (target 0). Multiplying a row by the square root of how many possessions it stands for makes
# ridge count every possession once. The targets are relative to the league average.

def choose_lambda(stat_counts, stat_possessions, player, n_players, game_fold, league_rate):
    use = (stat_possessions > 0) & (stat_counts <= stat_possessions)
    yes_weight = np.sqrt(stat_counts[use])
    no_weight = np.sqrt(stat_possessions[use] - stat_counts[use])
    players = player[use]
    n = len(players)

    # Rows 0 to n-1 are the yes rows, rows n to 2n-1 the no rows, of the same player games in the same order
    yes_rows = sparse.csr_matrix((yes_weight, (np.arange(n), players)), shape=(n, n_players))
    no_rows = sparse.csr_matrix((no_weight, (np.arange(n), players)), shape=(n, n_players))
    X = sparse.vstack([yes_rows, no_rows]).tocsr()
    y = np.concatenate([(1 - league_rate) * yes_weight, (0 - league_rate) * no_weight])

    fold = np.concatenate([game_fold[use], game_fold[use]])
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(FOLDS)]
    model = RidgeCV(alphas=LAMBDAS, fit_intercept=False, cv=folds)
    model.fit(X, y)
    return model.alpha_

def choose_all_lambdas(counts, possessions, player, n_players, game_fold, league):
    best_lambdas = np.array([
        choose_lambda(counts[:, s], possessions[:, s], player, n_players, game_fold, league[s])
        for s in range(len(STATS))
    ])
    print("\nLambda chosen by RidgeCV (* = at the edge of the list)")
    for stat, lam in zip(STATS, best_lambdas):
        print(f"{stat:10s} {lam:g}" + (" *" if lam in (LAMBDAS[0], LAMBDAS[-1]) else ""))
    return best_lambdas

# ----- Career rates -----

def career_rates(games, counts, possessions, player, player_ids, league, best_lambdas):
    total_counts = pd.DataFrame(counts).groupby(player).sum().to_numpy()
    total_possessions = pd.DataFrame(possessions).groupby(player).sum().to_numpy()
    rates = pd.DataFrame((total_counts + best_lambdas * league) / (total_possessions + best_lambdas), columns=list(STATS))

    poss_totals = games.groupby(player)[["off_poss", "def_poss"]].sum()
    rates.insert(0, "game_date", games["GAME_DATE"].max())
    rates.insert(1, "player_id", player_ids)
    rates.insert(2, "off_poss", poss_totals["off_poss"].to_numpy().astype(int))
    rates.insert(3, "def_poss", poss_totals["def_poss"].to_numpy().astype(int))
    return rates

def career_rates_by_date(games, counts, possessions, player, best_lambdas):
    # Each player's career rates after every date he played: his totals up to and including that date,
    # pulled toward the league average up to and including that date, with the lambdas chosen above.
    # One row per player game, in date order.
    order = np.argsort(games["GAME_DATE"].to_numpy(), kind="stable")
    dates = games["GAME_DATE"].to_numpy()[order]
    counts, possessions, player = counts[order], possessions[order], player[order]
    his_counts = pd.DataFrame(counts).groupby(player).cumsum().to_numpy()
    his_possessions = pd.DataFrame(possessions).groupby(player).cumsum().to_numpy()
    league_counts = pd.DataFrame(counts).groupby(dates).sum().cumsum()
    league_possessions = pd.DataFrame(possessions).groupby(dates).sum().cumsum()
    league = (league_counts / league_possessions).loc[dates].to_numpy()
    rates = pd.DataFrame((his_counts + best_lambdas * league) / (his_possessions + best_lambdas), columns=list(STATS))
    rates.insert(0, "game_date", dates)
    rates.insert(1, "player_id", games["PLAYER_ID"].to_numpy()[order])
    return rates

def save(rates, rates_by_date, best_lambdas, league):
    rates.to_sql("career_rates", engine, if_exists="replace", index=False)
    print(f"\nWrote {len(rates)} players to career_rates: each stat per possession (offensive, defensive or all, as in STATS)")
    rates_by_date.to_sql("career_rates_by_date", engine, if_exists="replace", index=False)
    print(f"Wrote {len(rates_by_date)} player games to career_rates_by_date")

    # The chosen lambdas and league averages, so every rate can be rebuilt from a player's totals
    lambdas = pd.DataFrame({
        "stat": list(STATS),
        "possessions": list(STATS.values()),
        "lambda": best_lambdas,
        "league_average": league,
    })
    lambdas.to_sql("career_lambdas", engine, if_exists="replace", index=False)
    print(f"Wrote {len(lambdas)} stats to career_lambdas")

# ----- Run -----

def main():
    games = load_player_games()
    counts, possessions = counts_and_possessions(games)
    player_ids, player = np.unique(games["PLAYER_ID"], return_inverse=True)  # player: each row's player as 0, 1, 2, ...
    game_fold = fold_per_game(games["GAME_ID"].to_numpy())

    # League average per stat, over all players and all games
    league = counts.sum(axis=0) / possessions.sum(axis=0)

    best_lambdas = choose_all_lambdas(counts, possessions, player, len(player_ids), game_fold, league)
    rates = career_rates(games, counts, possessions, player, player_ids, league, best_lambdas)
    rates_by_date = career_rates_by_date(games, counts, possessions, player, best_lambdas)
    save(rates, rates_by_date, best_lambdas, league)

main()
