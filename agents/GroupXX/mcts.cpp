// MCTS Hex agent (UCT + RAVE, bridge-aware random playouts).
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

// tree
struct Node {
    int move;          // cell played to reach this node
    int firstChild;    // index into pool, -1 if not expanded
    int numChildren;
    float wins, visits;        // from the view of the player who made 'move'
    float raveWins, raveVisits;
};

struct Searcher {
    vector<Node> pool;
    vector<int8_t> rootBoard;
    int rootPlayer;
    Rng rng;

    // scratch
    vector<int8_t> board;
    vector<int> empties;
    vector<int> path;

    explicit Searcher(uint64_t seed) : rng(seed) {}

    int newNode(int move) {
        pool.push_back({move, -1, 0, 0.f, 0.f, 0.f, 0.f});
        return (int)pool.size() - 1;
    }

    void expand(int idx, const vector<int8_t>& b) {
        int first = (int)pool.size();
        int count = 0;
        for (int c = 0; c < G.cells; ++c)
            if (b[c] == EMPTY) {
                newNode(c);
                ++count;
            }
        pool[idx].firstChild = first;
        pool[idx].numChildren = count;
    }

    // UCT-RAVE child selection
    int select(int idx) {
        const Node& parent = pool[idx];
        const float logN = logf(parent.visits + 1.f);
        int best = -1;
        float bestVal = -1e9f;
        for (int i = 0; i < parent.numChildren; ++i) {
            int ci = parent.firstChild + i;
            const Node& ch = pool[ci];
            float val;
            if (ch.visits == 0 && ch.raveVisits == 0) {
                val = 1.0f + 0.001f * rng.below(100);  // first-play urgency
            } else {
                float q = ch.visits > 0 ? ch.wins / ch.visits : 0.5f;
                float r = ch.raveVisits > 0 ? ch.raveWins / ch.raveVisits : 0.5f;
                float beta = ch.raveVisits /
                             (ch.raveVisits + ch.visits + ch.raveVisits * ch.visits / 1500.f + 1e-6f);
                float explore = 0.25f * sqrtf(logN / (ch.visits + 1.f));
                val = (1.f - beta) * q + beta * r + explore;
            }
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

    // Random fill with bridge replies; returns winner. 'board' holds the final position.
    int playout(int toMove, int lastMove) {
        empties.clear();
        for (int c = 0; c < G.cells; ++c)
            if (board[c] == EMPTY) empties.push_back(c);
        // Fisher-Yates shuffle
        for (int i = (int)empties.size() - 1; i > 0; --i) swap(empties[i], empties[rng.below(i + 1)]);

        size_t pos = 0;
        int p = toMove, last = lastMove;
        while (true) {
            int mv = -1;
            if (last >= 0) mv = bridgeReply(last, p);
            if (mv < 0) {
                while (pos < empties.size() && board[empties[pos]] != EMPTY) ++pos;
                if (pos >= empties.size()) break;
                mv = empties[pos++];
            }
            board[mv] = (int8_t)p;
            last = mv;
            p = other(p);
        }
        // Full board: exactly one side is connected.
        return connected(board, RED) ? RED : BLUE;
    }

    void iterate() {
        board = rootBoard;
        path.clear();
        int idx = 0;
        int p = rootPlayer;
        int last = -1;
        path.push_back(0);

        // selection
        while (pool[idx].firstChild >= 0 && pool[idx].numChildren > 0) {
            idx = select(idx);
            board[pool[idx].move] = (int8_t)p;
            last = pool[idx].move;
            p = other(p);
            path.push_back(idx);
        }
        // expansion (after the node has been visited a few times)
        if (pool[idx].visits >= 10 && pool[idx].firstChild < 0) {
            bool ended = connected(board, other(p));
            if (!ended) {
                expand(idx, board);
                if (pool[idx].numChildren > 0) {
                    idx = select(idx);
                    board[pool[idx].move] = (int8_t)p;
                    last = pool[idx].move;
                    p = other(p);
                    path.push_back(idx);
                }
            }
        }

        int winner = playout(p, last);

        // backpropagation (+ RAVE / AMAF using the final board's ownership)
        int mover = rootPlayer;  // player who chooses among children of path[i]
        for (size_t i = 0; i < path.size(); ++i) {
            Node& nd = pool[path[i]];
            // node stats are from the view of the player who moved into nd
            int movedBy = (i == 0) ? other(rootPlayer) : other(mover);
            nd.visits += 1.f;
            if (winner == movedBy) nd.wins += 1.f;

            if (nd.firstChild >= 0) {
                for (int k = 0; k < nd.numChildren; ++k) {
                    Node& ch = pool[nd.firstChild + k];
                    if (board[ch.move] == mover) {
                        ch.raveVisits += 1.f;
                        if (winner == mover) ch.raveWins += 1.f;
                    }
                }
            }
            if (i + 1 < path.size()) mover = other(mover);
        }
    }

    // Run MCTS until the deadline. Afterwards pool[0]'s children hold the root statistics.
    long run(const vector<int8_t>& b, int player, Clock::time_point deadline) {
        pool.clear();
        pool.reserve(3'200'000);
        rootBoard = b;
        rootPlayer = player;
        newNode(-1);
        expand(0, b);
        long iters = 0;
        while (true) {
            for (int k = 0; k < 256; ++k) iterate();
            iters += 256;
            if (Clock::now() >= deadline) break;
            if (pool.size() > (size_t)3'000'000) break;  // per-thread memory guard
        }
        return iters;
    }
};

#ifndef NTHREADS
#define NTHREADS 8
#endif

// Root parallelism: every worker searches its own tree; sum the root children's stats.
static int parallelSearch(vector<Searcher>& W, const vector<int8_t>& b, int player, double seconds) {
    Clock::time_point deadline = Clock::now() + chrono::duration_cast<Clock::duration>(chrono::duration<double>(seconds));
    vector<long> iters(W.size(), 0);
    vector<thread> th;
    for (size_t t = 1; t < W.size(); ++t)
        th.emplace_back([&, t] { iters[t] = W[t].run(b, player, deadline); });
    iters[0] = W[0].run(b, player, deadline);  // main thread works too
    for (auto& x : th) x.join();

    // All workers expanded the root identically, so child i is the same move everywhere.
    const Node& r0 = W[0].pool[0];
    int best = -1;
    float bestN = -1.f, bestWins = 0.f;
    for (int i = 0; i < r0.numChildren; ++i) {
        float v = 0.f, w = 0.f;
        for (auto& s : W) {
            const Node& ch = s.pool[s.pool[0].firstChild + i];
            v += ch.visits;
            w += ch.wins;
        }
        if (v > bestN) {
            bestN = v;
            bestWins = w;
            best = W[0].pool[r0.firstChild + i].move;
        }
    }
    if (getenv("HEX_MCTS_DEBUG") && best >= 0) {
        long total = 0;
        for (long x : iters) total += x;
        fprintf(stderr, "[mcts] threads=%zu iters=%ld budget=%.2fs move=(%d,%d) winrate=%.3f\n", W.size(), total,
                seconds, best / G.n, best % G.n, bestWins / max(1.f, bestN));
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

static bool shouldSwap(const vector<int8_t>& b) {
    // Swap if the opponent's opening stone is away from the edge
    const int n = G.n;
    for (int c = 0; c < G.cells; ++c)
        if (b[c] != EMPTY) {
            int x = c / n, y = c % n;
            bool onEdge = (x == 0 || y == 0 || x == n - 1 || y == n - 1);
            return !onEdge;
        }
    return false;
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
            double budget = secLeft / max(6.0, empties * 0.35);
            budget = min(budget, 12.0);
            budget = min(budget, max(0.05, secLeft - 3.0));
            budget = max(budget, 0.05);
            move = parallelSearch(workers, b, me, budget);
        }
        if (move < 0 || b[move] != EMPTY) {
            for (int c = 0; c < G.cells; ++c)
                if (b[c] == EMPTY) {
                    move = c;
                    break;
                }
        }
        cout << fmt(move) << endl;
    }
    return 0;
}
