import tkinter as tk
from tkinter import messagebox
import chess
import threading
import bot


class ChessGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Chess Bot")
        self.root.resizable(False, False)

        self.board = chess.Board()
        self.selected_square = None
        self.bot_thinking = False

        self.square_size = 80
        self.board_size = self.square_size * 8

        self.canvas = tk.Canvas(
            root,
            width=self.board_size,
            height=self.board_size,
            highlightthickness=0
        )
        self.canvas.pack(padx=10, pady=10)

        controls = tk.Frame(root)
        controls.pack(pady=(0, 10))

        tk.Button(
            controls,
            text="New Game",
            command=self.new_game,
            width=12
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            controls,
            text="Quit",
            command=root.destroy,
            width=12
        ).pack(side=tk.LEFT, padx=5)

        self.status = tk.Label(
            root,
            text="Your turn",
            font=("Arial", 12)
        )
        self.status.pack(pady=(0, 10))

        self.canvas.bind("<Button-1>", self.click_square)

        self.draw_board()

    # ---------------------------------------------------------
    # Board drawing
    # ---------------------------------------------------------

    def draw_board(self):
        self.canvas.delete("all")

        light = "#F0D9B5"
        dark = "#B58863"

        files = "abcdefgh"

        for row in range(8):
            for col in range(8):
                square = chess.square(col, 7 - row)

                x1 = col * self.square_size
                y1 = row * self.square_size
                x2 = x1 + self.square_size
                y2 = y1 + self.square_size

                colour = light if (row + col) % 2 == 0 else dark

                # Selected square
                if square == self.selected_square:
                    colour = "#F6F669"

                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=colour,
                    outline=""
                )

                # Legal move indicators
                if self.selected_square is not None:
                    move = chess.Move(self.selected_square, square)

                    if move in self.board.legal_moves:
                        cx = x1 + self.square_size / 2
                        cy = y1 + self.square_size / 2

                        if self.board.piece_at(square):
                            self.canvas.create_oval(
                                x1 + 6, y1 + 6,
                                x2 - 6, y2 - 6,
                                outline="#444444",
                                width=4
                            )
                        else:
                            self.canvas.create_oval(
                                cx - 8, cy - 8,
                                cx + 8, cy + 8,
                                fill="#555555",
                                outline=""
                            )

                # Coordinates
                if col == 0:
                    self.canvas.create_text(
                        x1 + 5,
                        y2 - 5,
                        text=str(8 - row),
                        anchor="sw",
                        font=("Arial", 10, "bold"),
                        fill=dark if (row + col) % 2 == 0 else light
                    )

                if row == 7:
                    self.canvas.create_text(
                        x2 - 5,
                        y2 - 5,
                        text=files[col],
                        anchor="se",
                        font=("Arial", 10, "bold"),
                        fill=dark if (row + col) % 2 == 0 else light
                    )

                # Piece
                piece = self.board.piece_at(square)

                if piece:
                    symbol = self.get_piece_symbol(piece)

                    self.canvas.create_text(
                        x1 + self.square_size / 2,
                        y1 + self.square_size / 2,
                        text=symbol,
                        font=("Arial", 50)
                    )

    # ---------------------------------------------------------
    # Unicode chess pieces
    # ---------------------------------------------------------

    def get_piece_symbol(self, piece):
        symbols = {
            "P": "♙",
            "N": "♘",
            "B": "♗",
            "R": "♖",
            "Q": "♕",
            "K": "♔",

            "p": "♟",
            "n": "♞",
            "b": "♝",
            "r": "♜",
            "q": "♛",
            "k": "♚"
        }

        return symbols[piece.symbol()]

    # ---------------------------------------------------------
    # Mouse interaction
    # ---------------------------------------------------------

    def click_square(self, event):
        if self.bot_thinking:
            return

        # Human is White
        if self.board.turn != chess.WHITE:
            return

        col = event.x // self.square_size
        row = event.y // self.square_size

        if not (0 <= col < 8 and 0 <= row < 8):
            return

        square = chess.square(col, 7 - row)

        # First click: select a piece
        if self.selected_square is None:

            piece = self.board.piece_at(square)

            if piece and piece.color == chess.WHITE:
                self.selected_square = square
                self.draw_board()

            return

        # Clicking another own piece changes selection
        piece = self.board.piece_at(square)

        if piece and piece.color == chess.WHITE:
            self.selected_square = square
            self.draw_board()
            return

        move = chess.Move(
            self.selected_square,
            square
        )

        # Promotion
        if (
            self.board.piece_at(self.selected_square).piece_type
            == chess.PAWN
            and chess.square_rank(square) in [0, 7]
        ):
            move = chess.Move(
                self.selected_square,
                square,
                promotion=chess.QUEEN
            )

        if move not in self.board.legal_moves:
            self.selected_square = None
            self.draw_board()
            return

        self.board.push(move)
        self.selected_square = None

        self.draw_board()

        if self.check_game_over():
            return

        self.status.config(text="Bot thinking...")
        self.bot_thinking = True

        # Don't freeze the GUI while the engine searches
        threading.Thread(
            target=self.bot_move,
            daemon=True
        ).start()

    # ---------------------------------------------------------
    # Bot
    # ---------------------------------------------------------

    def bot_move(self):
        try:
            fen = self.board.fen()

            # Give the bot 10 seconds of theoretical clock time.
            # Your bot decides how much of that to actually use.
            move_uci = bot.get_move(
                fen,
                10000
            )

            move = chess.Move.from_uci(move_uci)

            self.root.after(
                0,
                lambda: self.finish_bot_move(move)
            )

        except Exception as e:
            self.root.after(
                0,
                lambda: messagebox.showerror(
                    "Bot Error",
                    str(e)
                )
            )

    def finish_bot_move(self, move):
        self.bot_thinking = False

        if move in self.board.legal_moves:
            self.board.push(move)

        self.draw_board()

        if not self.check_game_over():
            self.status.config(text="Your turn")

    # ---------------------------------------------------------
    # Game state
    # ---------------------------------------------------------

    def check_game_over(self):
        if self.board.is_checkmate():

            if self.board.turn == chess.WHITE:
                messagebox.showinfo(
                    "Game Over",
                    "Checkmate! The bot wins."
                )
            else:
                messagebox.showinfo(
                    "Game Over",
                    "Checkmate! You win."
                )

            self.status.config(text="Game over")
            return True

        if self.board.is_stalemate():
            messagebox.showinfo(
                "Game Over",
                "Stalemate."
            )
            self.status.config(text="Draw")
            return True

        if self.board.is_insufficient_material():
            messagebox.showinfo(
                "Game Over",
                "Draw by insufficient material."
            )
            self.status.config(text="Draw")
            return True

        return False

    # ---------------------------------------------------------
    # New game
    # ---------------------------------------------------------

    def new_game(self):
        if self.bot_thinking:
            return

        self.board = chess.Board()
        self.selected_square = None
        self.status.config(text="Your turn")
        self.draw_board()


# -------------------------------------------------------------
# Run
# -------------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = ChessGUI(root)
    root.mainloop()