import chess
import chess.engine
import importlib
import math
import os
import sys
import time

# ============================================================
# SETTINGS
# ============================================================

# Your bot's Python filename WITHOUT ".py"
# Example: bot.py -> "bot"
BOT_MODULE = "bot"

# Put Stockfish inside:
# C:\Users\gaksa\Downloads\chess agent\stockfish\
STOCKFISH_PATH = r"stockfish\stockfish-windows-x86-64-avx2.exe"

# Number of games against each Stockfish level.
# 10 is a quick test. 30-50 gives a much better estimate.
GAMES_PER_LEVEL = 10

# Approximate Stockfish strength levels to test.
OPPONENT_ELOS = [1200, 1400, 1600, 1800, 2000]

# Virtual clock for your bot.
# Your bot's get_move() expects remaining time in milliseconds.
CLOCK_MS = 30_000

# Maximum time Stockfish can use for one move.
MOVE_TIME_SECONDS = 0.5


# ============================================================
# ELO CALCULATION
# ============================================================

def expected_score(bot_rating, opponent_rating):
    """Expected score of bot against an opponent."""
    return 1 / (
        1 + 10 ** ((opponent_rating - bot_rating) / 400)
    )


def estimate_rating(results):
    """
    Estimate the bot's Elo using maximum likelihood.

    results:
        [(opponent_rating, score), ...]

    score:
        1.0 = win
        0.5 = draw
        0.0 = loss
    """

    actual_score = sum(score for _, score in results)

    low = 500.0
    high = 3000.0

    # Find the rating where expected score ~= actual score.
    for _ in range(100):
        rating = (low + high) / 2

        predicted_score = sum(
            expected_score(rating, opponent)
            for opponent, _ in results
        )

        if predicted_score < actual_score:
            low = rating
        else:
            high = rating

    return (low + high) / 2


# ============================================================
# YOUR BOT
# ============================================================

def get_bot_move(bot, board, time_left_ms):
    """
    Ask your bot for a move using its existing interface.
    """

    start = time.perf_counter()

    move_uci = bot.get_move(
        board.fen(),
        max(1, int(time_left_ms))
    )

    elapsed = time.perf_counter() - start

    try:
        move = chess.Move.from_uci(move_uci)
    except Exception:
        raise RuntimeError(
            f"Bot returned an invalid move: {move_uci!r}"
        )

    if move not in board.legal_moves:
        raise RuntimeError(
            f"Bot returned an illegal move: {move_uci!r}"
        )

    return move, elapsed


# ============================================================
# PLAY ONE GAME
# ============================================================

def play_game(engine, bot, opponent_elo, bot_is_white):

    board = chess.Board()

    engine.configure({
        "UCI_LimitStrength": True,
        "UCI_Elo": opponent_elo
    })

    bot_time = CLOCK_MS / 1000
    stockfish_time = CLOCK_MS / 1000

    while not board.is_game_over(claim_draw=True):

        # ----------------------------------------------------
        # YOUR BOT'S TURN
        # ----------------------------------------------------

        if board.turn == bot_is_white:

            move, elapsed = get_bot_move(
                bot,
                board,
                bot_time * 1000
            )

            bot_time -= elapsed

            if bot_time <= 0:
                return "loss", "Bot ran out of time"

            board.push(move)

        # ----------------------------------------------------
        # STOCKFISH'S TURN
        # ----------------------------------------------------

        else:

            start = time.perf_counter()

            result = engine.play(
                board,
                chess.engine.Limit(
                    time=min(
                        MOVE_TIME_SECONDS,
                        max(0.01, stockfish_time)
                    )
                )
            )

            elapsed = time.perf_counter() - start
            stockfish_time -= elapsed

            if stockfish_time <= 0:
                return "win", "Stockfish ran out of time"

            board.push(result.move)

    # --------------------------------------------------------
    # GAME FINISHED
    # --------------------------------------------------------

    outcome = board.outcome(claim_draw=True)

    if outcome is None:
        return "draw", "Draw"

    if outcome.winner is None:
        return "draw", "Draw"

    if outcome.winner == bot_is_white:
        return "win", "Bot won"

    return "loss", "Bot lost"


# ============================================================
# MAIN TEST
# ============================================================

def main():

    print()
    print("=" * 60)
    print("                 CHESS BOT ELO TEST")
    print("=" * 60)

    # --------------------------------------------------------
    # Check Stockfish
    # --------------------------------------------------------

    if not os.path.exists(STOCKFISH_PATH):

        print()
        print("ERROR: Stockfish was not found.")
        print()
        print("Expected location:")
        print(os.path.abspath(STOCKFISH_PATH))
        print()
        print("Put the Stockfish .exe inside:")
        print("chess agent\\stockfish\\")
        print()

        sys.exit(1)

    # --------------------------------------------------------
    # Load bot
    # --------------------------------------------------------

    print()
    print("Loading your bot...")

    try:
        bot = importlib.import_module(BOT_MODULE)
    except Exception as e:
        print()
        print("Could not load your bot.")
        print()
        print("Make sure BOT_MODULE at the top of this file")
        print("matches your Python filename.")
        print()
        print("Error:", e)
        sys.exit(1)

    if not hasattr(bot, "get_move"):

        print()
        print("ERROR: Your bot does not contain get_move().")
        print()
        print("The tester expects:")
        print()
        print("get_move(fen, time_left_ms)")
        print()

        sys.exit(1)

    print("Bot loaded successfully.")

    # --------------------------------------------------------
    # Start Stockfish
    # --------------------------------------------------------

    print("Starting Stockfish...")

    engine = chess.engine.SimpleEngine.popen_uci(
        STOCKFISH_PATH
    )

    results = []

    level_results = {}

    total_games = (
        len(OPPONENT_ELOS)
        * GAMES_PER_LEVEL
    )

    game_number = 0

    try:

        for opponent_elo in OPPONENT_ELOS:

            wins = 0
            draws = 0
            losses = 0

            print()
            print("=" * 60)
            print(f"Testing against approximately {opponent_elo} Elo")
            print("=" * 60)

            for game in range(1, GAMES_PER_LEVEL + 1):

                game_number += 1

                # Alternate colours.
                bot_is_white = (game % 2 == 1)

                colour = (
                    "White"
                    if bot_is_white
                    else "Black"
                )

                print(
                    f"Game {game:2}/{GAMES_PER_LEVEL} "
                    f"| Overall {game_number:3}/{total_games} "
                    f"| Bot: {colour}",
                    end=" ... ",
                    flush=True
                )

                try:

                    result, reason = play_game(
                        engine,
                        bot,
                        opponent_elo,
                        bot_is_white
                    )

                except Exception as e:

                    print("ERROR")
                    print()
                    print("Your bot produced an error:")
                    print(e)
                    print()

                    engine.quit()
                    sys.exit(1)

                if result == "win":

                    wins += 1
                    score = 1.0

                elif result == "draw":

                    draws += 1
                    score = 0.5

                else:

                    losses += 1
                    score = 0.0

                results.append(
                    (opponent_elo, score)
                )

                print(result.upper())

            score = (
                wins + 0.5 * draws
            ) / GAMES_PER_LEVEL

            level_results[opponent_elo] = (
                wins,
                draws,
                losses,
                score
            )

            print()
            print(
                f"{wins} wins | "
                f"{draws} draws | "
                f"{losses} losses"
            )

            print(
                f"Score: {score * 100:.1f}%"
            )

        # ----------------------------------------------------
        # Calculate Elo
        # ----------------------------------------------------

        rating = estimate_rating(results)

        # ----------------------------------------------------
        # Final report
        # ----------------------------------------------------

        print()
        print()
        print("=" * 60)
        print("                  FINAL RESULTS")
        print("=" * 60)

        print()

        for elo, data in level_results.items():

            wins, draws, losses, score = data

            print(
                f"Stockfish ~{elo}: "
                f"{wins}W "
                f"{draws}D "
                f"{losses}L "
                f"({score * 100:.1f}%)"
            )

        print()
        print("-" * 60)
        print(
            f"              ESTIMATED ELO: {rating:.0f}"
        )
        print("-" * 60)

        print()
        print(
            "This is an engine-test estimate, not an official"
        )
        print(
            "Chess.com or Lichess rating."
        )

        print()
        print(
            "For a more reliable rating, increase"
        )
        print(
            "GAMES_PER_LEVEL to 30-50."
        )

        print()

    finally:

        engine.quit()


if __name__ == "__main__":
    main()