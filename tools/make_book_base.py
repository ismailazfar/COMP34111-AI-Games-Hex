import sys, json, os, time
sys.path.insert(0, '/home/claude/mbook')
from mohex import MoHex, N
SECS = int(os.environ.get("SECS", "10"))
out = "book.jsonl"
done = set()
if os.path.exists(out):
    for l in open(out): done.add(json.loads(l)["key"])
def key(board, tm): return "".join("0RB"[v] for v in board) + ("R" if tm == 1 else "B")
# MoHex 11x11 swap map: cells NOT worth swapping (from share/swap-moves.txt)
noswap = []
for l in open('/home/claude/ext/benzene/share/swap-moves.txt'):
    l = l.strip()
    if '11x11' in l and l.startswith('#'):
        c = l.lstrip('#').split()[1]; noswap.append((int(c[1:]) - 1) * N + (ord(c[0]) - 97))
jobs = []
for r in range(N * N):               # we are Red, opened (2,0); Blue replied r
    if r == 22: continue
    b = [0] * 121; b[22] = 1; b[r] = 2; jobs.append((b, 1))
for m in noswap:                      # we are Blue; Red opened m (not worth swapping)
    b = [0] * 121; b[m] = 1; jobs.append((b, 2))
mh = MoHex(seconds=SECS)
f = open(out, "a")
for b, tm in jobs:
    k = key(b, tm)
    if k in done: continue
    t = time.time(); mv = mh.best(b, tm)
    f.write(json.dumps({"key": k, "move": mv, "secs": round(time.time() - t, 1)}) + "\n"); f.flush()
print("done", len(jobs))
