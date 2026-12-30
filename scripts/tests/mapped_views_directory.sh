#!/usr/bin/env bash
# Exercise evidence admission before any compiler or compositor may run.
set -euo pipefail
if [[ $# == 0 ]]; then
    for name in mapped_views_gate transparent_surface_gate; do
        bash "$0" "$name"
    done
    exit 0
fi
gate=$(realpath "$(dirname "$0")/../$1.sh")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
mkdir -p caller existing
echo preserved > existing/views.log
ln -s existing alias
ln -s absent dangling
unset SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID
for path in existing alias dangling; do
    result=0
    bash "$gate" "$path" >log 2>&1 || result=$?
    test "$result" = 2
    grep -q 'expected a new evidence directory' log
done
test "$(cat existing/views.log)" = preserved
test ! -e absent
cd caller
# Lack of a pin prevents any actual run. The directory must be relative to us.
if bash "$gate" 'subdir/new run' >log 2>&1; then exit 1; fi
test -d 'subdir/new run'
result=0
bash "$gate" 'subdir/new run' >log 2>&1 || result=$?
test "$result" = 2
