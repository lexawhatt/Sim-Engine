#!/usr/bin/env bash
# Isolated Wayland transitions or a separate, fixed-size timing trial.
set -euo pipefail

if [[ ${1:-} == --controller ]]; then
    out=${SIM_VIEWS_EVIDENCE:?}
    log="$out/views.log"
    if [[ $SIM_VIEWS_MODE == --measure ]]; then
        "$SIM_VIEWS_BINARY" --measure > "$log" 2>&1
        grep -q '^closed cycle=11 ' "$log"
    else
        export SIM_VIEWS_FINISH="$out/finish"
        "$SIM_VIEWS_BINARY" --acceptance --transitions > "$log" 2>&1 &
        fixture=$!
        trap 'kill "$fixture" 2>/dev/null || true' EXIT
        wait_for_frame() {
            for _ in {1..200}; do
                if tail -n "+$1" "$log" | grep -q "^presented=.*$2"; then return; fi
                kill -0 "$fixture" || break
                sleep 0.1
            done
            echo "no frame matching $2" >&2
            exit 1
        }
        window_action() {
            local id
            cat > "$out/$1.js" <<JS
for (const window of workspace.windowList()) {
    if (window.caption.indexOf("Sim Engine mapped views") >= 0) {
        $2
        print("mapped-$1 minimized=" + window.minimized);
    }
}
JS
            id=$(qdbus6 org.kde.KWin /Scripting org.kde.kwin.Scripting.loadScript "$out/$1.js" "mapped-$1")
            qdbus6 org.kde.KWin "/Scripting/Script$id" org.kde.kwin.Script.run
        }
        wait_for_frame 1 'size=(960, 540) scale=1 views=2'
        window_action wide 'window.frameGeometry = {x:50,y:50,width:1260,height:540};'
        wait_for_frame 1 'size=(1260, 540) scale=1 views=2'
        kscreen-doctor -j > "$out/outputs.json"
        output_id=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["outputs"][0]["id"])' < "$out/outputs.json")
        kscreen-doctor "output.$output_id.scale.1.25"
        wait_for_frame 1 'scale=1.25 views=2'
        window_action minimize 'window.minimized = true;'
        sleep 0.6
        next=$(($(wc -l < "$log")+1))
        # Only a confirmed minimized -> restored transition can trigger this
        # distinct size. KWin may suppress script print() in production builds.
        window_action restore 'if (window.minimized) {
            window.minimized = false;
            if (!window.minimized) window.frameGeometry = {x:50,y:50,width:960,height:540};
        }'
        wait_for_frame "$next" 'size=(1200, 675) scale=1.25 views=2'
        touch "$SIM_VIEWS_FINISH"
        wait "$fixture"
        trap - EXIT
        grep -q '^complete drawn=' "$log"
    fi
    touch "$out/complete"
    exit 0
fi

if [[ $# -lt 1 || $# -gt 2 || -z "$1" || ${2:---check} != --@(check|measure) ]]; then
    echo "Usage: $0 NEW_EVIDENCE_DIRECTORY [--check|--measure]" >&2
    exit 2
fi
# Resolve once in the caller's directory. Only the parent may already exist.
out=$(realpath -ms -- "$1")
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out" || { echo "expected a new evidence directory: $out" >&2; exit 2; }
out=$(cd -- "$out" && pwd -P)
export SIM_VIEWS_MODE=${2:---check}
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
for command in cargo python3 timeout dbus-run-session kwin_wayland kscreen-doctor qdbus6; do
    command -v "$command" >/dev/null || { echo "missing prerequisite: $command" >&2; exit 1; }
done
: "${SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID:?pin the physical adapter for this native check}"
export SIM_VIEWS_EVIDENCE="$out"
export WGPU_BACKEND=vulkan
build_profile=debug
build_arguments=()
if [[ $SIM_VIEWS_MODE == --measure ]]; then
    build_profile=release
    build_arguments+=(--release)
fi
export SIM_VIEWS_BINARY="${CARGO_TARGET_DIR:-$project_root/target}/$build_profile/examples/mapped_views"
# Resolve relative CARGO_TARGET_DIR before entering a separate desktop session.
SIM_VIEWS_BINARY=$(realpath -m "$SIM_VIEWS_BINARY")
export SIM_VIEWS_BINARY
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
cargo build --locked "${build_arguments[@]}" --features text --example mapped_views > "$out/build.log" 2>&1
capture_source_manifest > "$out/source-after-build.sha256"
cmp "$out/source.sha256" "$out/source-after-build.sha256"
sha256sum "$SIM_VIEWS_BINARY" > "$out/binary.sha256"
# UNIX socket paths are limited to 108 bytes; keep runtime short even when
# durable evidence is nested deep inside a checkout.
runtime_dir=$(mktemp -d /tmp/sim-views-runtime.XXXXXX)
trap 'rm -rf -- "$runtime_dir"' EXIT
mkdir "$out/config" "$out/data" "$out/cache"
set +e
timeout 120s dbus-run-session -- env \
    XDG_RUNTIME_DIR="$runtime_dir" XDG_CONFIG_HOME="$out/config" \
    XDG_DATA_HOME="$out/data" XDG_CACHE_HOME="$out/cache" \
    kwin_wayland --virtual --socket views --width 2560 --height 1440 --scale 1 \
    --output-count 1 --no-lockscreen --no-global-shortcuts \
    --exit-with-session "$project_root/scripts/mapped_views_gate.sh --controller" \
    > "$out/compositor.log" 2>&1
result=$?
set -e
printf '%s\n' "$result" > "$out/exit.txt"
if [[ "$result" != 0 ]]; then
    echo "native views gate failed; original logs retained in $out" >&2
    exit "$result"
fi
test -f "$out/complete"
capture_source_manifest > "$out/source-after-run.sha256"
cmp "$out/source.sha256" "$out/source-after-run.sha256"
test "$(git rev-parse HEAD)" = "$(cat "$out/base-revision.txt")"
sha256sum --check --quiet "$out/binary.sha256"
printf 'format_version=1\nvcs_sha=%s\nstatus=passed\nmode=%s\n' \
    "$(git rev-parse HEAD)" "$SIM_VIEWS_MODE" > "$out/completion.txt"
echo "Native views evidence: $out"
