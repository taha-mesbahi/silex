#!/bin/sh
set -eu
cd "$(dirname "$0")"
./install.sh
exec "${SILEX_APPS_DIR:-"$HOME/Applications"}/Silex.command"
