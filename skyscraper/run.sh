#!/usr/bin/env bash
# One command on the lab machine: pull the latest code, build, enable robot comms,
# launch everything and start the run.
#
#   ./run.sh                 # real run, mode both (build then demolish), starts by itself
#   ./run.sh dry             # dry run: plans every move, never moves the arm
#   ./run.sh build           # real run, build only     (also: demolish)
#   ./run.sh build dry       # combine
#   ./run.sh nostart         # bring everything up but wait for /skyscraper/start
#
# Before running: robot powered on, brakes released, External Control running on the
# pendant (as in lab5). Free-drive the arm so the camera looks down at the blocks and
# the purple tape: that startup pose is the observe pose.
# Ctrl+C stops everything.
set -eo pipefail
cd "$(dirname "$0")"

MODE=both; DRY=false; START=true
for a in "$@"; do
  case "$a" in
    build|demolish|both) MODE=$a ;;
    dry) DRY=true ;;
    nostart) START=false ;;
    *) echo "unknown option: $a (use build|demolish|both|dry|nostart)"; exit 1 ;;
  esac
done

echo "== git pull"
git pull --rebase --autostash || echo "!! git pull failed, running the code already here"

echo "== build"
set +u
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash

pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

if [ "$DRY" = false ]; then
  echo "== enable_comms"
  ros2 run ur7e_utils enable_comms &
  pids+=($!)
  sleep 3
fi

echo "== launch: mode=$MODE dry_run=$DRY auto_start=$START"
ros2 launch planning skyscraper_bringup.launch.py mode:="$MODE" dry_run:="$DRY" auto_start:="$START"
