#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    printf 'Usage: %s SWIFT_CHECKOUT {batch_ddp|mllm_tp} RESULT_JSONL\n' "$0" >&2
    exit 2
fi
checkout=$(cd "$1" && pwd -P)
test "$(git -C "$checkout" rev-parse HEAD)" = ff5128777dd3dc5538f1a95fbcc29442c327d7d2
case "$2" in
    batch_ddp|mllm_tp) script="$checkout/examples/infer/lmdeploy/$2.sh" ;;
    *) exit 2 ;;
esac
result_dir=$(cd "$(dirname "$3")" && pwd -P)
export result_path="$result_dir/$(basename "$3")"
if [[ -e "$result_path" ]]; then
    printf 'Result file already exists %s\n' "$result_path" >&2
    exit 1
fi
export real_swift=$(command -v swift)
bin=$(mktemp -d)
trap 'rm -rf "$bin"' EXIT
cat > "$bin/swift" <<'WRAPPER'
#!/usr/bin/env bash
exec "$real_swift" "$@" --result_path "$result_path"
WRAPPER
chmod +x "$bin/swift"
PATH="$bin:$PATH" bash "$script"
