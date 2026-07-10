#!/bin/bash
# Double-click this file in Finder to launch the Phloemetry app.
# It activates the project's virtualenv and starts the GUI.
#
# First-time setup: if the .venv is missing, this script creates it and installs
# dependencies (needs internet the first time only).

# cd to this script's own folder, regardless of where it is launched from.
cd "$(dirname "$0")" || exit 1

if [ ! -x ".venv/bin/python" ]; then
  echo "Setting up Phloemetry for the first time (this can take a few minutes)…"
  python3 -m venv .venv || { echo "Could not create virtualenv. Install Python 3 first."; read -r; exit 1; }
  ./.venv/bin/python -m pip install --upgrade pip
  ./.venv/bin/pip install -e ".[gui]" || { echo "Dependency install failed."; read -r; exit 1; }
fi

echo "Launching Phloemetry…"
exec ./.venv/bin/phloemetry-gui
