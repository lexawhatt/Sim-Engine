#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
if [[ "${SIM_ENGINE_RELEASE_SNAPSHOT:-0}" != 1 ]]; then
    exec "$project_root/scripts/release_snapshot_gate.sh" \
        scripts/linux_release_gate.sh "$@"
fi

echo "[1/12] clean release revision"
start_sha=${SIM_ENGINE_RELEASE_SHA:?release snapshot did not provide an exact SHA}
output_dir=${SIM_ENGINE_RELEASE_OUTPUT_DIR:?release snapshot did not provide an output directory}
mkdir -p "$output_dir"
assert_provenance() {
    if [[ "$(git rev-parse HEAD)" != "$start_sha" ]]; then
        echo "release gate HEAD changed during the gate" >&2
        exit 1
    fi
    if [[ -n "$(git status --porcelain --untracked-files=all)" ]]; then
        echo "release gate requires a clean worktree" >&2
        exit 1
    fi
}
assert_provenance

echo "[2/12] formatting"
cargo fmt --all -- --check
bash scripts/check_source_layout.sh
bash scripts/check_source_layout.sh examples
bash scripts/check_source_layout.sh tests
bash scripts/tests/release_snapshot_gate.sh
bash scripts/tests/mapped_views_directory.sh
bash scripts/tests/dense_scene_handshake.sh
bash scripts/tests/dense_scene_semantics.sh

echo "[3/12] Rust 1.90 minimum version"
cargo +1.90.0 check --all-targets --no-default-features
cargo +1.90.0 check --all-targets --no-default-features --features fonts
cargo +1.90.0 check --all-targets
cargo +1.90.0 check --all-targets --all-features

echo "[4/12] all Linux targets"
cargo test --all-targets --all-features
cargo test --all-targets

echo "[5/12] core-only and CPU fonts"
cargo test --all-targets --no-default-features
cargo test --all-targets --no-default-features --features fonts

echo "[6/12] strict clippy"
cargo clippy --all-targets --no-default-features -- -D warnings
cargo clippy --all-targets --no-default-features --features fonts -- -D warnings
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --all-features -- -D warnings

echo "[7/12] public documentation"
cargo test --doc --no-default-features
cargo test --doc --no-default-features --features fonts
cargo test --doc --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-default-features --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc --no-default-features --features fonts --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
python3 scripts/check_documentation.py --rustdoc --consumer

echo "[8/12] strict Linux Vulkan semantics"
assert_provenance
release_sha=$start_sha
WGPU_BACKEND=vulkan \
SIM_ENGINE_SURFACE_EVIDENCE_PATH="$output_dir/linux-vulkan-surface.txt" \
SIM_ENGINE_RELEASE_SHA="$release_sha" \
SIM_ENGINE_REQUIRE_ADAPTER_IDENTITY=0 \
cargo run --release --example rendering_benchmark_suite -- --fixture adapter_probe
required_adapter_name=$(sed -n 's/^name=//p' "$output_dir/linux-vulkan-surface.txt")
required_adapter_vendor=$(sed -n 's/^vendor=//p' "$output_dir/linux-vulkan-surface.txt")
required_adapter_device=$(sed -n 's/^device=//p' "$output_dir/linux-vulkan-surface.txt")
required_adapter_pci_bus_id=$(sed -n 's/^pci_bus_id=//p' "$output_dir/linux-vulkan-surface.txt")
required_surface_format=$(sed -n 's/^surface_format=//p' "$output_dir/linux-vulkan-surface.txt")
required_surface_sample_count=$(sed -n 's/^sample_count=//p' "$output_dir/linux-vulkan-surface.txt")
test -n "$required_adapter_pci_bus_id"
WGPU_BACKEND=vulkan \
SIM_ENGINE_REQUIRE_GPU_TESTS=1 \
SIM_ENGINE_REQUIRE_VULKAN=1 \
SIM_ENGINE_REQUIRE_ADAPTER_IDENTITY=1 \
SIM_ENGINE_REQUIRED_ADAPTER_BACKEND=vulkan \
SIM_ENGINE_REQUIRED_ADAPTER_NAME="$required_adapter_name" \
SIM_ENGINE_REQUIRED_ADAPTER_VENDOR="$required_adapter_vendor" \
SIM_ENGINE_REQUIRED_ADAPTER_DEVICE="$required_adapter_device" \
SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID="$required_adapter_pci_bus_id" \
SIM_ENGINE_REQUIRE_PRODUCTION_SURFACE_FORMAT=1 \
SIM_ENGINE_GPU_SURFACE_FORMAT="$required_surface_format" \
SIM_ENGINE_GPU_SURFACE_SAMPLE_COUNT="$required_surface_sample_count" \
SIM_ENGINE_GPU_EVIDENCE_PATH="$output_dir/linux-vulkan-adapter.txt" \
SIM_ENGINE_RELEASE_SHA="$release_sha" \
cargo test --all-features \
  renderer::tests::offscreen_gpu_readback_verifies_camera_depth_and_clip_contract \
  -- --nocapture
grep -Fxq 'backend=Vulkan' "$output_dir/linux-vulkan-adapter.txt"
grep -Fxq "vcs_sha=$release_sha" "$output_dir/linux-vulkan-adapter.txt"
grep -Fxq "pci_bus_id=$required_adapter_pci_bus_id" "$output_dir/linux-vulkan-adapter.txt"
grep -Fxq "oracle_format=$required_surface_format" "$output_dir/linux-vulkan-adapter.txt"
grep -Fxq "oracle_sample_count=$required_surface_sample_count" "$output_dir/linux-vulkan-adapter.txt"
echo "GPU evidence: $output_dir/linux-vulkan-adapter.txt"

echo "[9/12] native transparent and opaque surface lifecycle"
assert_provenance
SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID="$required_adapter_pci_bus_id" \
./scripts/transparent_surface_gate.sh "$output_dir/transparent-surface"
grep -Fxq "vcs_sha=$start_sha" "$output_dir/transparent-surface/completion.txt"
grep -Fxq 'status=passed' "$output_dir/transparent-surface/completion.txt"
grep -Fxq 'release_snapshot=1' "$output_dir/transparent-surface/completion.txt"
cp "$output_dir/transparent-surface/completion.txt" "$output_dir/linux-transparent-surface.txt"

assert_provenance
SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID="$required_adapter_pci_bus_id" \
./scripts/mapped_views_gate.sh "$output_dir/mapped-views"
grep -Fxq "vcs_sha=$start_sha" "$output_dir/mapped-views/completion.txt"
grep -Fxq 'status=passed' "$output_dir/mapped-views/completion.txt"
grep -Fxq 'mode=--check' "$output_dir/mapped-views/completion.txt"
cp "$output_dir/mapped-views/completion.txt" "$output_dir/linux-mapped-views.txt"

echo "[10/12] named rendering performance matrix"
assert_provenance
WGPU_BACKEND=vulkan \
cargo run --release --features text --example text_ui_updates -- --acceptance
WGPU_BACKEND=vulkan \
cargo run --release --example texture_lifecycle_3d -- --acceptance
WGPU_BACKEND=vulkan \
SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID="$required_adapter_pci_bus_id" \
cargo run --release --features text --example layered_3d -- --acceptance
WGPU_BACKEND=vulkan \
SIM_ENGINE_REQUIRE_VULKAN=1 \
SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID="$required_adapter_pci_bus_id" \
./scripts/rendering_benchmark_matrix.sh
grep -Fxq "pci_bus_id=$required_adapter_pci_bus_id" "$output_dir/linux-vulkan-surface.txt"
grep -Fxq "pci_bus_id=$required_adapter_pci_bus_id" "$output_dir/linux-vulkan-adapter.txt"
WGPU_BACKEND=vulkan \
SIM_ENGINE_REQUIRED_ADAPTER_PCI_BUS_ID="$required_adapter_pci_bus_id" \
./scripts/dense_scene_benchmark_matrix.sh --acceptance
grep -Fxq "vcs_sha=$start_sha" "$output_dir/linux-dense-scene-performance.txt"
grep -Fxq 'status=complete' "$output_dir/linux-dense-scene-performance.txt"
grep -Fxq 'release_gate=true' "$output_dir/linux-dense-scene-performance.txt"

echo "[11/12] package boundary"
assert_provenance
git diff --check
if cargo package --offline --list \
    | grep -Eq '^(\.workbench/|\.idea/|\.github/|target/)'; then
    echo "private or generated files leaked into the package" >&2
    exit 1
fi

echo "[12/12] package verification"
cargo package --offline
assert_provenance

# The snapshot wrapper removes its temporary build tree. Keep the artifacts
# that establish this exact-source qualification before that cleanup occurs.
artifact_root="$output_dir/artifacts"
mkdir -p "$artifact_root/package" "$artifact_root/binaries"
package_id=$(cargo pkgid --offline)
package_version=${package_id##*@}
cp "${CARGO_TARGET_DIR:?}/package/sim-engine-$package_version.crate" "$artifact_root/package/"
git archive --format=tar.gz --output="$artifact_root/source.tar.gz" "$start_sha"
cp "$CARGO_TARGET_DIR/debug/examples/mapped_views" "$artifact_root/binaries/"
for example in rendering_benchmark_suite text_ui_updates texture_lifecycle_3d layered_3d dense_scene_benchmark transparent_overlay; do
    cp "$CARGO_TARGET_DIR/release/examples/$example" "$artifact_root/binaries/"
done
(
    cd "$artifact_root"
    sha256sum source.tar.gz package/*.crate binaries/* > SHA256SUMS
)
assert_provenance

echo "Linux release gate passed"
