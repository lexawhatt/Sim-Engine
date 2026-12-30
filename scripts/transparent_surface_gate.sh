#!/usr/bin/env bash
# Native alpha/resize/recovery gate; exact-source when launched by the release wrapper.
set -euo pipefail

if [[ ${1:-} == --controller ]]; then
    out=${SIM_ALPHA_EVIDENCE:?}
    fixture_pid=""
    cleanup_fixture() {
        if [[ -n "$fixture_pid" ]]; then
            kill "$fixture_pid" 2>/dev/null || true
            wait "$fixture_pid" 2>/dev/null || true
        fi
    }
    trap cleanup_fixture EXIT
    for mode in transparent opaque; do
        arguments=(--acceptance)
        if [[ "$mode" == transparent ]]; then
            arguments+=(--require-scale)
        else
            arguments+=(--opaque)
        fi
        "${SIM_ALPHA_BINARY:?}" "${arguments[@]}" > "$out/$mode.log" 2>&1 &
        fixture_pid=$!
        ready=0
        for _ in {1..160}; do
            if grep -q 'stage=recovered' "$out/$mode.log"; then
                ready=1
                break
            fi
            if ! kill -0 "$fixture_pid" 2>/dev/null; then
                wait "$fixture_pid"
                echo "$mode exited before recovery" >&2
                exit 1
            fi
            sleep 0.1
        done
        [[ "$ready" == 1 ]] || { echo "$mode did not recover" >&2; exit 1; }
        kscreen-doctor -j > "$out/$mode-outputs-before.json"
        if [[ "$mode" == transparent ]]; then
            output_id=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["outputs"][0]["id"])' < "$out/$mode-outputs-before.json")
            kscreen-doctor "output.${output_id}.scale.1.25" > "$out/scale-command.log" 2>&1
        fi
        # Wayland may treat request_inner_size as a hint. Exercise an actual
        # compositor resize of our fixture window, never any host desktop window.
        script_id=$(qdbus6 org.kde.KWin /Scripting org.kde.kwin.Scripting.loadScript "$out/resize.js" "sim-engine-alpha-$mode")
        qdbus6 org.kde.KWin "/Scripting/Script${script_id}" org.kde.kwin.Script.run
        kscreen-doctor -j > "$out/$mode-outputs-after.json"
        wait "$fixture_pid"
        fixture_pid=""
        grep -q 'stage=acceptance-complete' "$out/$mode.log"
        if [[ "$mode" == transparent ]]; then
            grep -q 'scale=1.25' "$out/$mode.log"
            grep -q 'stage=rejected-resize-preserved' "$out/$mode.log"
            grep -q 'stage=rejected-resize-rendered' "$out/$mode.log"
        fi
        qdbus6 org.kde.KWin /Scripting org.kde.kwin.Scripting.unloadScript "sim-engine-alpha-$mode"
    done
    exit 0
fi

if [[ $# != 1 || -z "$1" ]]; then
    echo "Usage: $0 NEW_EVIDENCE_DIRECTORY (must not already exist)" >&2
    exit 2
fi
out=$(realpath -ms -- "$1")
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out" || { echo "expected a new evidence directory: $out" >&2; exit 2; }
out=$(cd -- "$out" && pwd -P)
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
for command in cargo python3 timeout dbus-run-session kwin_wayland kscreen-doctor qdbus6; do
    command -v "$command" >/dev/null || { echo "missing prerequisite: $command" >&2; exit 1; }
done
: "${SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID:?pin the physical adapter for this native check}"
export SIM_ALPHA_EVIDENCE="$out"
export WGPU_BACKEND=vulkan
build_profile=debug
build_arguments=()
if [[ ${SIM_ENGINE_RELEASE_SNAPSHOT:-0} == 1 ]]; then
    build_profile=release
    build_arguments+=(--release)
fi
export SIM_ALPHA_BINARY="${CARGO_TARGET_DIR:-$project_root/target}/$build_profile/examples/transparent_overlay"
# Resolve relative CARGO_TARGET_DIR before entering a separate desktop session.
SIM_ALPHA_BINARY=$(realpath -m "$SIM_ALPHA_BINARY")
export SIM_ALPHA_BINARY
capture_source_manifest() {
    git ls-files --cached --others --exclude-standard -z -- src examples scripts tests Cargo.toml Cargo.lock README.md DOCUMENTATION.md CHANGELOG.md |
        sort -zu | while IFS= read -r -d '' file; do
            if [[ -f "$file" ]]; then printf '%s\0' "$file"; fi
        done | xargs -0 -r sha256sum
}
git rev-parse HEAD > "$out/base-revision.txt"
git status --short > "$out/working-state.txt"
git diff --binary > "$out/working.patch"
capture_source_manifest > "$out/source.sha256"
cargo build --locked "${build_arguments[@]}" --features text --example transparent_overlay > "$out/build.log" 2>&1
capture_source_manifest > "$out/source-after-build.sha256"
cmp "$out/source.sha256" "$out/source-after-build.sha256"
sha256sum "$SIM_ALPHA_BINARY" > "$out/binary.sha256"
cat > "$out/resize.js" <<'JS'
for (const window of workspace.windowList()) {
    if (window.caption.indexOf("Sim;Engine transparent overlay") >= 0) {
        window.frameGeometry = {x: 50, y: 50, width: 900, height: 600};
    }
}
JS
# UNIX socket paths are limited to 108 bytes; keep runtime short even when
# durable evidence is nested deep inside a checkout.
runtime_dir=$(mktemp -d /tmp/sim-alpha-runtime.XXXXXX)
trap 'rm -rf -- "$runtime_dir"' EXIT
mkdir "$out/config" "$out/data" "$out/cache"
set +e
timeout 120s dbus-run-session -- env \
    XDG_RUNTIME_DIR="$runtime_dir" XDG_CONFIG_HOME="$out/config" \
    XDG_DATA_HOME="$out/data" XDG_CACHE_HOME="$out/cache" \
    kwin_wayland --virtual --socket alpha --width 1280 --height 800 --scale 1 \
    --output-count 1 --no-lockscreen --no-global-shortcuts \
    --exit-with-session "$project_root/scripts/transparent_surface_gate.sh --controller" \
    > "$out/compositor.log" 2>&1
result=$?
set -e
printf '%s\n' "$result" > "$out/exit.txt"
if [[ "$result" != 0 ]]; then
    echo "native alpha gate failed; original logs retained in $out" >&2
    exit "$result"
fi
# Both completion markers are required, independently of compositor exit status.
grep -q 'stage=acceptance-complete' "$out/transparent.log"
grep -q 'stage=acceptance-complete' "$out/opaque.log"
capture_source_manifest > "$out/source-after-run.sha256"
cmp "$out/source.sha256" "$out/source-after-run.sha256"
test "$(git rev-parse HEAD)" = "$(cat "$out/base-revision.txt")"
sha256sum --check --quiet "$out/binary.sha256"
printf 'format_version=1\nvcs_sha=%s\nstatus=passed\nrelease_snapshot=%s\n' \
    "$(git rev-parse HEAD)" "${SIM_ENGINE_RELEASE_SNAPSHOT:-0}" > "$out/completion.txt"
echo "Native alpha evidence: $out"
