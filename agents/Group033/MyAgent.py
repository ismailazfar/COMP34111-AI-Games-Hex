import os
import subprocess
import time

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "mcts.cpp")
BINARY = os.path.join(HERE, "mcts-hex")

# Total thinking time we allow ourselves per game. The engine allows 5 minutes per player, but
# speed is marked by rank, and in testing a 40 s budget (about 10 s actually used per game) still
# beat every one of last year's bots. Raise it towards 285 for more strength, lower it for speed.
TIME_BUDGET_S = 40


def _binary_path() -> str:
    """Use the prebuilt binary (made by build.sh); compile it to /tmp if it is missing."""
    if os.path.isfile(BINARY) and os.access(BINARY, os.X_OK):
        return BINARY
    fallback = os.path.join("/tmp", f"mcts-hex-{os.getuid()}")
    if not os.path.isfile(fallback):
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-o", fallback, SOURCE],
            check=True,
        )
    return fallback


class MyAgent(AgentBase):
    """Hex agent: Monte Carlo Tree Search (UCT + RAVE, shared tree over 8 threads) in C++ (mcts.cpp).
    This class only forwards the board to the C++ process and reads back its move."""

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self._board_size = None
        self._process = None
        self._time_used = 0.0

    def _start(self, size: int):
        self._board_size = size
        self._process = subprocess.Popen(
            [_binary_path(), str(size)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        start = time.perf_counter()
        if self._process is None or self._process.poll() is not None:
            self._start(board.size)

        ms_left = max(100, int((TIME_BUDGET_S - self._time_used) * 1000))
        colour_char = "R" if self.colour == Colour.RED else "B"
        request = f"{colour_char} {board.to_protocol_string()} {turn} {ms_left}\n"

        self._process.stdin.write(request)
        self._process.stdin.flush()
        reply = self._process.stdout.readline().strip()
        if not reply:
            raise RuntimeError(f"MCTS process sent no move (exit code {self._process.poll()})")

        x, y = (int(v) for v in reply.split(","))
        self._time_used += time.perf_counter() - start
        return Move(x, y)

    def __deepcopy__(self, memo):
        # never copy the subprocess
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        result.__dict__ = {k: v for k, v in self.__dict__.items() if k != "_process"}
        result._process = None
        return result

    def __del__(self):
        try:
            if self._process is not None and self._process.poll() is None:
                self._process.kill()
        except Exception:
            pass
