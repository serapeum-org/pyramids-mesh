#!/usr/bin/env bash
# Put a Selafin file with two time steps in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/minimal.slf" .
