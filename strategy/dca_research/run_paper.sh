#!/bin/bash
# DCA 模拟盘看门狗：崩溃后 30s 自动重启
cd /Users/bigsong/project/QuanterSong/NexusTrader
LOG=strategy/dca_research/paper_run.log
while true; do
  echo "[watchdog] $(date '+%F %T') starting paper_dca" >> "$LOG"
  .venv/bin/python strategy/dca_research/paper_dca.py >> "$LOG" 2>&1
  echo "[watchdog] $(date '+%F %T') exited code=$?, restart in 30s" >> "$LOG"
  sleep 30
done
