#!/bin/sh
# Compile the C++ MCTS engine next to this script.
set -e
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -Wall -pthread -o mcts-hex mcts.cpp
chmod 755 mcts-hex
