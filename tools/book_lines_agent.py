"""Book generator: plays our opening rules, asks MoHex for each of our first K moves, records them, then stops."""
import json, os, sys
sys.path.insert(0, "/home/claude/mbook")
from mohex import MoHex
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

K = int(os.environ.get("BOOK_PLIES", "8"))
OUT = os.environ.get("BOOK_OUT", "/home/claude/mbook/book_deep.jsonl")
SWAP = ("00000000001" "11111011111" "11111111110" "11111111111" "11111111111" "11111111111"
        "11111111111" "11111111111" "01111111111" "11111111111" "10000000000")

def load_book():
    book = {}
    for fn in ("/home/claude/mbook/book.jsonl", OUT):
        if os.path.exists(fn):
            for l in open(fn):
                d = json.loads(l)
                if d["move"] >= 0: book[d["key"]] = d["move"]
    return book

class BookGenAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.n_moves = 0
        self.mh = None
    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        cells = [0] * 121
        for x in range(11):
            for y in range(11):
                c = board.tiles[x][y].colour
                cells[x * 11 + y] = 0 if c is None else (1 if c == Colour.RED else 2)
        stones = sum(1 for v in cells if v)
        if stones == 0:
            return Move(2, 0)
        if turn == 2 and stones == 1:
            m = next(i for i, v in enumerate(cells) if v)
            if SWAP[m] == "1":
                return Move(-1, -1)
        if self.n_moves >= K:
            raise RuntimeError("book depth reached")
        self.n_moves += 1   # counts book and MoHex moves alike: the book covers our first K moves
        me = 1 if self.colour == Colour.RED else 2
        key = "".join("0RB"[v] for v in cells) + ("R" if me == 1 else "B")
        rkey = "".join("0RB"[v] for v in reversed(cells)) + key[-1]
        book = load_book()
        if key in book and cells[book[key]] == 0:
            mv = book[key]; return Move(mv // 11, mv % 11)
        if rkey in book and cells[120 - book[rkey]] == 0:
            mv = 120 - book[rkey]; return Move(mv // 11, mv % 11)
        if self.mh is None:
            self.mh = MoHex(seconds=int(os.environ.get("SECS", "10")))
        mv = self.mh.best(cells, me)
        key = "".join("0RB"[v] for v in cells) + ("R" if me == 1 else "B")
        with open(OUT, "a") as f:
            f.write(json.dumps({"key": key, "move": mv}) + "\n")
        if mv < 0:
            raise RuntimeError("mohex resigned")
        return Move(mv // 11, mv % 11)
