# Opening book

`agents/GroupXX/opening_book.inc` maps positions to moves. Every move in it was chosen by
MoHex 2.0 (Benzene, https://github.com/cgao3/benzene-vanilla-cmake, LGPL) searching that
position for 10 s on 2 threads. The swap map in `mcts.cpp` (`SWAP_11`) is MoHex's 11x11 list
from `share/swap-moves.txt`. No MoHex code is part of the bot.

How it was made:
- `make_book_base.py`: our reply as Red to every answer to our (2,0) opening, and our reply as
  Blue to every opening that is not worth swapping.
- `book_lines_agent.py`: an engine agent that plays the strong bots (last year's Group3, and this
  year's Group004, Group018, SpeedyJepaHexZero) and asks MoHex for each of our first 8 moves,
  repeated until the lines stopped changing.
- `make_book_inc.py book.jsonl book_deep.jsonl` writes the table.
