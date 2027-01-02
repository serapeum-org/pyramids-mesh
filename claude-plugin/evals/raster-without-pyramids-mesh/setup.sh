#!/usr/bin/env bash
# Put the sample file in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/minimal.2dm" .
