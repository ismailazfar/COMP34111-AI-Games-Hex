// MCTS Hex agent (UCT + RAVE, bridge- and edge-aware random playouts).
//
// Search: one tree shared by all threads (lock-free, virtual loss), so 8 threads build one deep
// tree instead of 8 shallow ones. New nodes start with prior knowledge (bridges, contact with our
// stones, answering the opponent's last move) stored as RAVE statistics.
// Playouts: random fill that saves threatened bridges and threatened second-row edge templates.
// Time: the subtree under the actual moves is kept between turns (tree reuse), and a search stops
// early once the most-visited move can no longer be overtaken in the time left.
//
// Protocol (one request per line on stdin, one reply per line on stdout):
//   request:  <R|B> <board> <turn> <ms_left>
//             board = rows joined by commas, each tile R, B or 0 (row = x)
//   reply:    x,y        or   -1,-1 to swap
//
// Red connects the top row (x = 0) to the bottom row (x = N-1).
// Blue connects the left column (y = 0) to the right column (y = N-1).

#include <algorithm>
#include <array>
#include <atomic>
#include <string>
#include <unordered_map>
#include <memory>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

static const int EMPTY = 0, RED = 1, BLUE = 2;
static inline int other(int p) { return 3 - p; }

static const int DX[6] = {-1, -1, 0, 1, 1, 0};
static const int DY[6] = {0, 1, 1, 0, -1, -1};

// RNG
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    inline int below(int n) { return (int)((next() >> 11) % (uint64_t)n); }
};

// board geometry
struct Geo {
    int n = 11, cells = 121;
    vector<array<int, 6>> nb;  // -1 if off board

    void init(int size) {
        n = size;
        cells = n * n;
        nb.assign(cells, {});
        for (int x = 0; x < n; ++x)
            for (int y = 0; y < n; ++y)
                for (int d = 0; d < 6; ++d) {
                    int a = x + DX[d], b = y + DY[d];
                    nb[x * n + y][d] = (a >= 0 && a < n && b >= 0 && b < n) ? a * n + b : -1;
                }
    }
} G;

// Did 'p' connect its two sides on board 'b'?
static bool connected(const vector<int8_t>& b, int p) {
    const int n = G.n;
    static thread_local vector<int> stack;
    static thread_local vector<uint8_t> seen;
    stack.clear();
    seen.assign(G.cells, 0);
    for (int i = 0; i < n; ++i) {
        int c = (p == RED) ? i : i * n;  // top row or left column
        if (b[c] == p) {
            seen[c] = 1;
            stack.push_back(c);
        }
    }
    while (!stack.empty()) {
        int c = stack.back();
        stack.pop_back();
        int x = c / n, y = c % n;
        if ((p == RED && x == n - 1) || (p == BLUE && y == n - 1)) return true;
        for (int d = 0; d < 6; ++d) {
            int m = G.nb[c][d];
            if (m >= 0 && !seen[m] && b[m] == p) {
                seen[m] = 1;
                stack.push_back(m);
            }
        }
    }
    return false;
}

// tree (shared by all threads: lock-free, with virtual loss)
//
// Every thread searches the same tree. A thread that walks through a node adds a visit straight
// away (a "virtual loss"), so other threads spread out instead of all following the same line.
// Statistics are atomics updated with relaxed compare-and-swap; a lost race only costs one sample.

static inline void addf(atomic<float>& a, float v) {
    float cur = a.load(memory_order_relaxed);
    while (!a.compare_exchange_weak(cur, cur + v, memory_order_relaxed)) {
    }
}

struct Node {
    int move;                 // cell played to reach this node
    atomic<int> firstChild;   // -1 not expanded, -2 being expanded, else index of first child
    int numChildren;
    atomic<float> wins, visits;          // from the view of the player who made 'move'
    atomic<float> raveWins, raveVisits;  // AMAF statistics (seeded with prior knowledge)
};

struct Tree {
    unique_ptr<Node[]> pool;
    size_t cap = 0;
    atomic<size_t> used{0};
    atomic<bool> full{false};
    vector<int8_t> rootBoard;
    int rootPlayer = RED;
    int root = 0;                 // index of the current root (changes when a subtree is reused)
    atomic<bool> stop{false};     // set when the best move can no longer change
    bool valid = false;           // the tree belongs to the game in progress

    void reserve(size_t n) {
        pool.reset(new Node[n]);
        cap = n;
    }
    // Returns the index of 'count' fresh nodes, or -1 when the pool is full.
    long alloc(int count) {
        if (full.load(memory_order_relaxed)) return -1;
        size_t start = used.fetch_add((size_t)count, memory_order_relaxed);
        if (start + (size_t)count > cap) {
            full.store(true, memory_order_relaxed);
            return -1;
        }
        return (long)start;
    }
    void initNode(size_t i, int move) {
        Node& nd = pool[i];
        nd.move = move;
        nd.firstChild.store(-1, memory_order_relaxed);
        nd.numChildren = 0;
        nd.wins.store(0.f, memory_order_relaxed);
        nd.visits.store(0.f, memory_order_relaxed);
        nd.raveWins.store(0.f, memory_order_relaxed);
        nd.raveVisits.store(0.f, memory_order_relaxed);
    }
};

// Prior knowledge for a move by 'p' at empty cell 'c', as a win rate around 0.5.
// Rewards bridges and contact with our own stones and answering the opponent's last move;
// penalises filling our own shape, cramming among opponent stones and our own first row.
static float prior(const vector<int8_t>& b, int c, int p, int lastMove) {
    const int n = G.n;
    float score = 0.f;
    int own = 0, opp = 0;
    for (int d = 0; d < 6; ++d) {
        int a = G.nb[c][d];
        if (a < 0) continue;
        if (b[a] == p) ++own;
        else if (b[a] != EMPTY) ++opp;
        int m2 = G.nb[c][(d + 1) % 6];
        int t = G.nb[a][(d + 1) % 6];
        if (m2 >= 0 && t >= 0 && b[a] == EMPTY && b[m2] == EMPTY && b[t] == p) score += 0.05f;
        if (a == lastMove) score += 0.03f;
    }
    if (own >= 1) score += 0.02f;
    if (own >= 3) score -= 0.04f;
    if (opp >= 4) score -= 0.05f;
    int x = c / n, y = c % n;
    bool myEdge = (p == RED) ? (x == 0 || x == n - 1) : (y == 0 || y == n - 1);
    if (myEdge) score -= 0.04f;
    if (score > 0.15f) score = 0.15f;
    if (score < -0.15f) score = -0.15f;
    return 0.5f + score;
}

static const float PRIOR_VISITS = 20.f;
static const int EXPAND_AT = 10;

// Expand node 'idx' (children = moves by 'p'). Returns false if another thread got there first
// or the pool is full.
static bool expandNode(Tree& T, int idx, const vector<int8_t>& b, int p, int lastMove) {
    int expected = -1;
    if (!T.pool[idx].firstChild.compare_exchange_strong(expected, -2, memory_order_acq_rel)) return false;
    int count = 0;
    for (int c = 0; c < G.cells; ++c)
        if (b[c] == EMPTY) ++count;
    long first = count ? T.alloc(count) : -1;
    if (first < 0) {
        T.pool[idx].firstChild.store(-1, memory_order_release);
        return false;
    }
    long k = first;
    for (int c = 0; c < G.cells; ++c)
        if (b[c] == EMPTY) {
            T.initNode((size_t)k, c);
            T.pool[k].raveVisits.store(PRIOR_VISITS, memory_order_relaxed);
            T.pool[k].raveWins.store(PRIOR_VISITS * prior(b, c, p, lastMove), memory_order_relaxed);
            ++k;
        }
    T.pool[idx].numChildren = count;
    T.pool[idx].firstChild.store((int)first, memory_order_release);
    return true;
}

struct Searcher {
    Rng rng;
    vector<int8_t> board;
    vector<int> empties;
    vector<int> path;

    explicit Searcher(uint64_t seed) : rng(seed) {}

    // UCT-RAVE child selection
    int select(Tree& T, int idx, int first) {
        const Node& parent = T.pool[idx];
        const float logN = logf(parent.visits.load(memory_order_relaxed) + 1.f);
        int best = -1;
        float bestVal = -1e9f;
        for (int i = 0; i < parent.numChildren; ++i) {
            int ci = first + i;
            const Node& ch = T.pool[ci];
            float v = ch.visits.load(memory_order_relaxed), w = ch.wins.load(memory_order_relaxed);
            float rv = ch.raveVisits.load(memory_order_relaxed), rw = ch.raveWins.load(memory_order_relaxed);
            float q = v > 0 ? w / v : 0.5f;
            float r = rv > 0 ? rw / rv : 0.5f;
            float beta = rv / (rv + v + rv * v / 1500.f + 1e-6f);
            float explore = 0.25f * sqrtf(logN / (v + 1.f));
            float val = (1.f - beta) * q + beta * r + explore + 0.0001f * rng.below(10);
            if (val > bestVal) {
                bestVal = val;
                best = ci;
            }
        }
        return best;
    }

    // If the opponent just played 'c', find a cell that restores one of 'me''s bridges.
    int bridgeReply(int c, int me) {
        const auto& nb = G.nb[c];
        int found[6], k = 0;
        for (int d = 0; d < 6; ++d) {
            int a = nb[d], mid = nb[(d + 1) % 6], b = nb[(d + 2) % 6];
            if (a >= 0 && mid >= 0 && b >= 0 && board[a] == me && board[b] == me && board[mid] == EMPTY)
                found[k++] = mid;
        }
        if (k == 0) return -1;
        return found[rng.below(k)];
    }

    // If the opponent just played 'c' on one of 'me''s own edges, and one of 'me''s stones on the
    // second row relied on 'c' and one other edge cell to reach that edge, take the other cell.
    int edgeReply(int c, int me) {
        const int n = G.n;
        const int x = c / n, y = c % n;
        bool onMyEdge = (me == RED) ? (x == 0 || x == n - 1) : (y == 0 || y == n - 1);
        if (!onMyEdge) return -1;
        int found[2], k = 0;
        for (int d = 0; d < 6; ++d) {
            int s = G.nb[c][d];
            if (s < 0 || board[s] != me) continue;
            int sx = s / n, sy = s % n;
            bool secondRow = (me == RED) ? (sx == 1 || sx == n - 2) : (sy == 1 || sy == n - 2);
            if (!secondRow) continue;
            for (int e = 0; e < 6; ++e) {
                int t = G.nb[s][e];
                if (t < 0 || t == c || board[t] != EMPTY) continue;
                int tx = t / n, ty = t % n;
                bool sameEdge = (me == RED) ? (tx == x) : (ty == y);
                if (sameEdge && k < 2) found[k++] = t;
            }
        }
        if (k == 0) return -1;
        return found[rng.below(k)];
    }

    // Random fill with bridge and edge replies; returns winner. 'board' holds the final position.
    int playout(int toMove, int lastMove) {
        empties.clear();
        for (int c = 0; c < G.cells; ++c)
            if (board[c] == EMPTY) empties.push_back(c);
        for (int i = (int)empties.size() - 1; i > 0; --i) swap(empties[i], empties[rng.below(i + 1)]);

        size_t pos = 0;
        int p = toMove, last = lastMove;
        while (true) {
            int mv = -1;
            if (last >= 0) mv = bridgeReply(last, p);
            if (mv < 0 && last >= 0) mv = edgeReply(last, p);
            if (mv < 0) {
                while (pos < empties.size() && board[empties[pos]] != EMPTY) ++pos;
                if (pos >= empties.size()) break;
                mv = empties[pos++];
            }
            board[mv] = (int8_t)p;
            last = mv;
            p = other(p);
        }
        return connected(board, RED) ? RED : BLUE;
    }

    void iterate(Tree& T) {
        board = T.rootBoard;
        path.clear();
        int idx = T.root, p = T.rootPlayer, last = -1;
        path.push_back(idx);
        addf(T.pool[idx].visits, 1.f);

        while (true) {
            int first = T.pool[idx].firstChild.load(memory_order_acquire);
            if (first < 0) {
                // leaf: expand once it has been visited enough, then step into one child
                if (first == -1 && T.pool[idx].visits.load(memory_order_relaxed) >= EXPAND_AT &&
                    !connected(board, other(p)) && expandNode(T, idx, board, p, last))
                    continue;
                break;
            }
            if (T.pool[idx].numChildren == 0) break;
            idx = select(T, idx, first);
            addf(T.pool[idx].visits, 1.f);  // virtual loss, kept as the real visit
            board[T.pool[idx].move] = (int8_t)p;
            last = T.pool[idx].move;
            p = other(p);
            path.push_back(idx);
        }

        int winner = playout(p, last);

        // backpropagation (+ RAVE / AMAF using the final board's ownership)
        int mover = T.rootPlayer;
        for (size_t i = 0; i < path.size(); ++i) {
            Node& nd = T.pool[path[i]];
            int movedBy = (i == 0) ? other(T.rootPlayer) : other(mover);
            if (winner == movedBy) addf(nd.wins, 1.f);
            int first = nd.firstChild.load(memory_order_acquire);
            if (first >= 0) {
                for (int k = 0; k < nd.numChildren; ++k) {
                    Node& ch = T.pool[first + k];
                    if (board[ch.move] == mover) {
                        addf(ch.raveVisits, 1.f);
                        if (winner == mover) addf(ch.raveWins, 1.f);
                    }
                }
            }
            if (i + 1 < path.size()) mover = other(mover);
        }
    }

    // 'checker' (thread 0) also decides whether to stop early.
    long run(Tree& T, Clock::time_point start, Clock::time_point deadline, bool checker) {
        long iters = 0;
        const float rootStart = T.pool[T.root].visits.load(memory_order_relaxed);
        int batches = 0;
        while (!T.stop.load(memory_order_relaxed)) {
            for (int k = 0; k < 64; ++k) iterate(T);
            iters += 64;
            Clock::time_point now = Clock::now();
            if (now >= deadline) break;
            if (checker && (++batches & 15) == 0 && canStopEarly(T, start, now, deadline, rootStart))
                T.stop.store(true, memory_order_relaxed);
        }
        return iters;
    }

    // Early stop: the most-visited move cannot be overtaken in the time left, or the result is
    // already clear either way. Only after a quarter of the budget, so short searches are unchanged.
    static bool canStopEarly(Tree& T, Clock::time_point start, Clock::time_point now, Clock::time_point deadline,
                             float rootStart) {
        double used = chrono::duration<double>(now - start).count();
        double total = chrono::duration<double>(deadline - start).count();
        if (used < 0.25 * total) return false;
        const Node& rt = T.pool[T.root];
        int first = rt.firstChild.load(memory_order_acquire);
        if (first < 0 || rt.numChildren < 2) return first >= 0;
        float best = -1.f, second = -1.f, bestWins = 0.f;
        for (int i = 0; i < rt.numChildren; ++i) {
            const Node& ch = T.pool[first + i];
            float v = ch.visits.load(memory_order_relaxed);
            if (v > best) {
                second = best;
                best = v;
                bestWins = ch.wins.load(memory_order_relaxed);
            } else if (v > second) {
                second = v;
            }
        }
        double rate = (rt.visits.load(memory_order_relaxed) - rootStart) / max(1e-3, used);
        double remaining = rate * (total - used);
        if (best - second > remaining) return true;
        double wr = bestWins / max(1.f, best);
        if (best > 20000.f && (wr > 0.97 || wr < 0.03) && used > 0.5 * total) return true;
        return false;
    }
};

#ifndef NTHREADS
#define NTHREADS 8
#endif
#ifndef POOL_NODES
#define POOL_NODES 24000000
#endif

static Tree TREE;

// Child of node 'idx' reached by playing 'move', or -1.
static int childWithMove(Tree& T, int idx, int move) {
    int first = T.pool[idx].firstChild.load();
    if (first < 0) return -1;
    for (int i = 0; i < T.pool[idx].numChildren; ++i)
        if (T.pool[first + i].move == move) return first + i;
    return -1;
}

// ourMove / oppMove: the two moves played since the previous search (-1 if unknown); when both are
// known and that part of the old tree was explored, the search continues from it (tree reuse).
static int parallelSearch(vector<Searcher>& W, const vector<int8_t>& b, int player, int lastMove, double seconds,
                          int ourMove = -1, int oppMove = -1) {
    Clock::time_point start = Clock::now();
    Clock::time_point deadline = start + chrono::duration_cast<Clock::duration>(chrono::duration<double>(seconds));
    Tree& T = TREE;
    if (!T.pool) T.reserve(POOL_NODES);

    int reuse = -1;
    // reuse only if the old root position + our move + their move is exactly this position
    bool samePath = T.valid && ourMove >= 0 && oppMove >= 0 && T.rootPlayer == player &&
                    (int)T.rootBoard.size() == G.cells && T.rootBoard[ourMove] == EMPTY && T.rootBoard[oppMove] == EMPTY;
    if (samePath) {
        vector<int8_t> expect = T.rootBoard;
        expect[ourMove] = (int8_t)player;
        expect[oppMove] = (int8_t)other(player);
        samePath = (expect == b);
    }
    if (samePath && T.used.load() < T.cap / 2) {
        int a = childWithMove(T, T.root, ourMove);
        if (a >= 0) reuse = childWithMove(T, a, oppMove);
        if (reuse >= 0 && T.pool[reuse].firstChild.load() < 0) reuse = -1;
    }
    T.rootBoard = b;
    T.rootPlayer = player;
    T.stop.store(false);
    if (reuse >= 0) {
        T.root = reuse;
    } else {
        T.used.store(0);
        T.full.store(false);
        long r = T.alloc(1);
        T.initNode((size_t)r, -1);
        T.root = (int)r;
        expandNode(T, T.root, b, player, lastMove);
    }
    T.valid = true;
    const float reusedVisits = T.pool[T.root].visits.load();

    vector<long> iters(W.size(), 0);
    vector<thread> th;
    for (size_t t = 1; t < W.size(); ++t) th.emplace_back([&, t] { iters[t] = W[t].run(T, start, deadline, false); });
    iters[0] = W[0].run(T, start, deadline, true);
    for (auto& x : th) x.join();

    const Node& root = T.pool[T.root];
    int first = root.firstChild.load();
    int best = -1;
    float bestN = -1.f, bestWins = 0.f;
    for (int i = 0; i < root.numChildren; ++i) {
        const Node& ch = T.pool[first + i];
        float v = ch.visits.load();
        if (v > bestN) {
            bestN = v;
            bestWins = ch.wins.load();
            best = ch.move;
        }
    }
    if (getenv("HEX_MCTS_DEBUG") && best >= 0) {
        long total = 0;
        for (long x : iters) total += x;
        double took = chrono::duration<double>(Clock::now() - start).count();
        fprintf(stderr,
                "[mcts] threads=%zu iters=%ld reused=%.0f nodes=%zu budget=%.2fs used=%.2fs move=(%d,%d) winrate=%.3f\n",
                W.size(), total, reusedVisits, (size_t)min(T.used.load(), T.cap), seconds, took, best / G.n,
                best % G.n, bestWins / max(1.f, bestN));
    }
    return best;
}

// decision logic
static int immediateWin(vector<int8_t>& b, int p) {
    for (int c = 0; c < G.cells; ++c)
        if (b[c] == EMPTY) {
            b[c] = (int8_t)p;
            bool win = connected(b, p);
            b[c] = EMPTY;
            if (win) return c;
        }
    return -1;
}

// ---------------------------------------------------------------------------
// Opening knowledge (11x11), see tools/README_book.md:
//  - SWAP_11: MoHex 2.0's 11x11 swap map (benzene share/swap-moves.txt): 1 = the opening
//    favours the first player, so take it over.
//  - opening_book.inc: positions -> move, each computed by MoHex 2.0 (10 s, 2 threads).
//    Key = 121 chars ('0' empty, 'R', 'B') + side to move ('R'/'B'). Looked up directly and
//    through the 180-degree rotation, which maps a Hex position onto an equivalent one.
static const char* SWAP_11 =
    "00000000001"
    "11111011111"
    "11111111110"
    "11111111111"
    "11111111111"
    "11111111111"
    "11111111111"
    "11111111111"
    "01111111111"
    "11111111111"
    "10000000000";

struct BookEntry {
    const char* key;
    short move;
};
#include "opening_book.inc"

static bool shouldSwap(const vector<int8_t>& b) {
    const int n = G.n;
    for (int c = 0; c < G.cells; ++c)
        if (b[c] != EMPTY) {
            if (n == 11) return SWAP_11[c] == '1';
            int x = c / n, y = c % n;  // other sizes: swap anything off the edge
            return !(x == 0 || y == 0 || x == n - 1 || y == n - 1);
        }
    return false;
}

static int bookMove(const vector<int8_t>& b, int me) {
    if (G.n != 11) return -1;
    static unordered_map<string, int> book;
    if (book.empty())
        for (const BookEntry& e : BOOK) book.emplace(e.key, e.move);
    string k(G.cells + 1, '0'), r(G.cells + 1, '0');
    for (int c = 0; c < G.cells; ++c) {
        char ch = b[c] == RED ? 'R' : b[c] == BLUE ? 'B' : '0';
        k[c] = ch;
        r[G.cells - 1 - c] = ch;
    }
    k[G.cells] = r[G.cells] = (me == RED) ? 'R' : 'B';
    auto it = book.find(k);
    if (it != book.end() && it->second >= 0 && b[it->second] == EMPTY) return it->second;
    it = book.find(r);
    if (it != book.end() && it->second >= 0) {
        int m = G.cells - 1 - it->second;
        if (b[m] == EMPTY) return m;
    }
    return -1;
}

static string fmt(int c) {
    if (c < 0) return "-1,-1";
    return to_string(c / G.n) + "," + to_string(c % G.n);
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    int size = argc > 1 ? atoi(argv[1]) : 11;
    G.init(size);
    vector<Searcher> workers;
    {
        uint64_t base = (uint64_t)Clock::now().time_since_epoch().count();
        for (int t = 0; t < NTHREADS; ++t)  // splitmix-style spread so seeds are not correlated
            workers.emplace_back((base + 0x9E3779B97F4A7C15ULL * (uint64_t)(t + 1)) * 0xBF58476D1CE4E5B9ULL);
    }

    string line;
    while (getline(cin, line)) {
        if (line.empty()) continue;
        istringstream in(line);
        string col, boardStr;
        int turn = 0;
        long msLeft = 300000;
        in >> col >> boardStr >> turn >> msLeft;
        const int me = (col == "R") ? RED : BLUE;
        const int n = G.n;

        vector<int8_t> b(G.cells, EMPTY);
        int x = 0, y = 0, stones = 0;
        for (char ch : boardStr) {
            if (ch == ',') {
                ++x;
                y = 0;
                continue;
            }
            if (x < n && y < n) {
                b[x * n + y] = (ch == 'R') ? RED : (ch == 'B') ? BLUE : EMPTY;
                if (b[x * n + y] != EMPTY) ++stones;
            }
            ++y;
        }

        // the opponent's last move: a cell that was empty on our previous turn and is theirs now
        static vector<int8_t> prevBoard;
        static int prevMe = 0, prevOurMove = -1;
        int lastOpp = -1;
        // the board must be exactly our last position plus one opponent stone (no swap in between)
        bool oneNewStone = false;
        if ((int)prevBoard.size() == G.cells && prevMe == me) {
            int diff = 0;
            for (int c = 0; c < G.cells; ++c)
                if (prevBoard[c] != b[c]) ++diff;
            oneNewStone = (diff == 1);
        }
        if ((int)prevBoard.size() == G.cells)
            for (int c = 0; c < G.cells; ++c)
                if (prevBoard[c] == EMPTY && b[c] == other(me)) lastOpp = c;

        int move = -1;
        bool decided = false;

        if (turn == 2 && stones == 1 && shouldSwap(b)) {
            cout << "-1,-1" << endl;
            continue;
        }
        if (stones == 0 && n >= 5) {
            // Opening: a modest edge-adjacent move that is not worth swapping.
            move = 2 * n + 0;  // (2, 0)
            decided = true;
        }
        if (!decided) {
            int bm = bookMove(b, me);
            if (bm >= 0) {
                move = bm;
                decided = true;
            }
        }
        if (!decided) {
            int w = immediateWin(b, me);
            if (w >= 0) {
                move = w;
                decided = true;
            }
        }
        if (!decided) {
            int threat = immediateWin(b, other(me));
            if (threat >= 0) {
                move = threat;  // block the opponent's one-move win
                decided = true;
            }
        }
        if (!decided) {
            int empties = G.cells - stones;
            double secLeft = msLeft / 1000.0;
            double budget = secLeft / max(6.0, empties * 0.28);
            budget = min(budget, 15.0);
            budget = min(budget, max(0.05, secLeft - 3.0));
            budget = max(budget, 0.05);
            move = parallelSearch(workers, b, me, lastOpp, budget, oneNewStone ? prevOurMove : -1,
                                  oneNewStone ? lastOpp : -1);
        }
        if (move < 0 || b[move] != EMPTY) {
            for (int c = 0; c < G.cells; ++c)
                if (b[c] == EMPTY) {
                    move = c;
                    break;
                }
        }
        prevBoard = b;
        if (move >= 0 && move < G.cells) prevBoard[move] = (int8_t)me;
        prevMe = me;
        prevOurMove = move;
        cout << fmt(move) << endl;
    }
    return 0;
}
