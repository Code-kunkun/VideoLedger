#!/usr/bin/env bash
set -euo pipefail

benchmarks=(videomme videoodyssey lvbench longvideobench scalelong egolife
            egor1bench egomemreason mmlifelong m3benchrobot)
if (( $# < 2 )); then
    echo 'Usage: scripts/eval.sh {gemini|gpt|qwen} BENCHMARK|all [evaluation options]'
    echo "Benchmarks: ${benchmarks[*]}"
    exit 0
fi
provider=$1
selection=$2
shift 2
case "$provider" in
    gemini) package=Gemini_evaluation; default_output=output ;;
    gpt) package=GPT_evaluation; default_output=output/gpt ;;
    qwen) package=Qwen_evaluation; default_output=output/qwen ;;
    *) echo "Unknown provider '$provider'." >&2; exit 2 ;;
esac
if [[ $selection == -h || $selection == --help ]]; then
    echo "Benchmarks: ${benchmarks[*]}"
    echo 'Pass a benchmark name or all, followed by evaluation options.'
    exit 0
fi
if [[ $selection == all ]]; then
    selected=("${benchmarks[@]}")
else
    selected=("$selection")
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

run_benchmark() {
    local benchmark=$1
    shift
    local base="${DATA_ROOT:-data}/$benchmark"
    local output="${OUTPUT_ROOT:-$default_output}/$benchmark"
    local data="$base/annotations.json"
    local captions="$base/captions"
    local max_tokens=65536 max_iters=10
    local -a memory=() options=() model_options=()

    case "$benchmark" in
        videomme|lvbench) data="$base/annotations.parquet" ;;
        scalelong|egomemreason) data="$base/annotations.jsonl" ;;
        egor1bench) data="$base/annotations" ;;
        egolife|videoodyssey|longvideobench|mmlifelong|m3benchrobot) ;;
        *) echo "Unknown benchmark '$benchmark'." >&2; return 2 ;;
    esac

    case "$benchmark" in
        egolife|mmlifelong)
            memory+=(--caption-file "$base/captions.md")
            if [[ -f $base/audio.md ]]; then memory+=(--audio-file "$base/audio.md"); fi
            if [[ -d $base/clips ]]; then memory+=(--clip-root "$base/clips"); fi
            if [[ $benchmark == egolife && -f $base/clip_index.json ]]; then
                memory+=(--caption-json "$base/clip_index.json")
            fi
            ;;
        egor1bench|egomemreason)
            memory+=(--cache-dir "$base/captions")
            if [[ -d $base/audio ]]; then memory+=(--audio-cache-dir "$base/audio"); fi
            if [[ -d $base/clips ]]; then memory+=(--clip-root "$base/clips"); fi
            if [[ -d $base/clip_indices ]]; then memory+=(--caption-json-root "$base/clip_indices"); fi
            ;;
        *)
            case "$provider/$benchmark" in
                gemini/videomme|qwen/videomme|qwen/lvbench|qwen/videoodyssey)
                    if [[ -d $base/captions_qwen ]]; then captions="$base/captions_qwen"; fi
                    ;;
            esac
            memory+=(--captions-dir "$captions")
            if [[ -d $base/audio ]]; then memory+=(--audio-dir "$base/audio"); fi
            if [[ -d $base/clips ]]; then memory+=(--video-dir "$base/clips"); fi
            if [[ $benchmark != m3benchrobot && -d $base/ocr ]]; then memory+=(--ocr-dir "$base/ocr"); fi
            ;;
    esac

    case "$provider" in
        gemini)
            model_options=(--model gemini-3.1-pro-preview --thinking-level high --temperature 0.7)
            case "$benchmark" in
                egolife|egor1bench|egomemreason|longvideobench) max_iters=15 ;;
            esac
            if [[ $benchmark == m3benchrobot ]]; then max_tokens=32768; fi
            ;;
        gpt)
            model_options=(--model gpt-5)
            case "$benchmark" in
                egolife|egor1bench|egomemreason|m3benchrobot|scalelong) max_tokens=16384 ;;
            esac
            if [[ $benchmark == egomemreason ]]; then max_iters=15; fi
            ;;
        qwen)
            model_options=(--model "${QWEN_MODEL:-Qwen/Qwen3.6-27B}" --temperature 0.7)
            max_tokens=16384
            if [[ $benchmark == videomme ]]; then options+=(--no-enable-compaction); fi
            ;;
    esac
    if [[ $benchmark == mmlifelong || $benchmark == m3benchrobot ]]; then
        options+=(--judge-max-tokens 16384)
    fi
    if [[ $provider != qwen ]]; then
        case "$benchmark" in
            egor1bench|egomemreason|mmlifelong) ;;
            *) options+=(--no-localize) ;;
        esac
    fi

    python "$script_dir/../$package/run_eval_all.py" \
        --benchmark "$benchmark" --data "$data" --output-dir "$output" \
        "${model_options[@]}" \
        --max-tokens "$max_tokens" --max-iters "$max_iters" --num-workers 4 \
        "${memory[@]}" "${options[@]}" "$@"
}

for benchmark in "${selected[@]}"; do
    run_benchmark "$benchmark" "$@"
done
