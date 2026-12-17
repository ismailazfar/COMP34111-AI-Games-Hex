"""Drive MoHex 2.0 over GTP to compute book moves. Board: list of 121 ints (0 empty, 1 red/black, 2 blue/white).
Our (x,y) = (row, col)  <->  MoHex letter=col, number=row+1. Red = black (top-bottom)."""
import subprocess, os
N = 11
MOHEX = "/home/claude/ext/benzene/build/src/mohex/mohex"
def cell(c): x, y = divmod(c, N); return f"{chr(97 + y)}{x + 1}"
def uncell(s):
    s = s.strip().lower()
    if s in ("resign", "swap-pieces", "pass"): return -1
    return (int(s[1:]) - 1) * N + (ord(s[0]) - 97)
class MoHex:
    def __init__(self, seconds=10, threads=2):
        self.p = subprocess.Popen([MOHEX], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, cwd="/home/claude/ext/benzene/share")
        for c in ["boardsize 11 11", f"param_mohex num_threads {threads}", f"param_mohex max_time {seconds}",
                  "param_mohex use_time_management 0", "param_game allow_swap 0"]:
            self.cmd(c)
    def cmd(self, c):
        self.p.stdin.write(c + "\n"); self.p.stdin.flush()
        out = []
        while True:
            line = self.p.stdout.readline()
            if line.strip() == "" and out: break
            if line.strip() == "": continue
            out.append(line.strip())
        r = " ".join(out)
        if r.startswith("?"): raise RuntimeError(f"{c}: {r}")
        return r.lstrip("= ").strip()
    def best(self, board, to_move):  # to_move 1=red/black, 2=blue/white
        self.cmd("clear_board")
        for c, v in enumerate(board):
            if v: self.cmd(f"play {'b' if v == 1 else 'w'} {cell(c)}")
        return uncell(self.cmd(f"genmove {'b' if to_move == 1 else 'w'}"))
