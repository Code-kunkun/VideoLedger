# VideoLedger

[![Paper](https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)][paper]
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E)][huggingface]

<!-- Replace the two # placeholders with the paper and Hugging Face dataset URLs. -->

[paper]: #
[huggingface]: #

This is the official repository for the paper:

> **VideoLedger: Index-and-Revisit Memory for Long-Horizon Video Stream Understanding**

Evaluation logs will be released soon. Stay tuned!

VideoLedger evaluates Gemini, GPT and Qwen on ten video question-answering benchmarks. All three evaluators search timestamped caption, audio and OCR memories, and can retrieve visual evidence. They share the benchmark layout, read-only memory shell, checkpoint format, scoring tools and transcript viewer.

## Setup

Use Python 3.11 or newer on Linux. The model searches memory files with a BusyBox shell inside a Bubblewrap namespace. Only the current question’s enabled memory files are mounted, read-only. The shell receives an empty host environment and has its own network namespace. FFmpeg handles video downscaling and sub-clip extraction. GPT can also use OpenCV for frame sampling when it is installed.

```bash
# Debian or Ubuntu
sudo apt-get install bubblewrap busybox-static ffmpeg
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Evaluator | Connection | Visual evidence |
| --- | --- | --- |
| Gemini | Set `GEMINI_API_KEY` for the public Gemini API. | MP4 clips or sub-clips |
| GPT | Set `OPENAI_API_KEY` for the public OpenAI API. | Uniformly sampled JPEG frames, with an optional dense sampling window |
| Qwen | Set `QWEN_BASE_URL` to a multimodal OpenAI-compatible API root. The default is `http://127.0.0.1:8000/v1`. Set `QWEN_API_KEY` if the server requires authentication. | MP4 clips sent inline in `video_url` messages |

The evaluator sends each question and the evidence it retrieves to the selected model. MM-Lifelong and M3-Bench-Robot also use `OPENAI_API_KEY` for the open-ended answer judge, which receives the question, reference answer and prediction. Multiple-choice grading runs locally.

## Use the prepared data

Place the VideoLedger data snapshot under `data/` or set `DATA_ROOT` to the directory containing `videomme/`, `lvbench/` and the other benchmark folders. The snapshot supplies the annotations, timestamped text memories and egocentric clip indices. Visual retrieval becomes available when you supply the corresponding MP4 clips locally.

Check a snapshot before starting model calls. The command below reads the data locally, reports per-question text coverage, and exits before evaluation. It also works with the GPT and Qwen launchers.

```bash
bash scripts/eval.sh gemini all --check-inputs
```

The caption, audio and OCR counts report how many questions have at least one entry of that kind. For time-limited questions, the counts use the question’s cutoff. Optional audio and OCR coverage varies by benchmark. The data card gives the expected totals.

## Run an evaluation

From the repository root, run one LongVideoBench question with prepared captions.

```bash
python -m Gemini_evaluation.run_eval_all \
    --benchmark longvideobench \
    --data data/longvideobench/annotations.json \
    --captions-dir data/longvideobench/captions \
    --output-dir output/longvideobench \
    --limit 1 --num-workers 1
```

To evaluate the same inputs with another model, change the module and output directory.

```bash
python -m GPT_evaluation.run_eval_all \
    --benchmark longvideobench --data data/longvideobench/annotations.json \
    --captions-dir data/longvideobench/captions --output-dir output/gpt/longvideobench \
    --reasoning-effort high --limit 1 --num-workers 1

python -m Qwen_evaluation.run_eval_all \
    --benchmark longvideobench --data data/longvideobench/annotations.json \
    --captions-dir data/longvideobench/captions --output-dir output/qwen/longvideobench \
    --tool-mode native --limit 1 --num-workers 1
```

The CLI model defaults are `gemini-3.5-flash`, `gpt-5` and `Qwen/Qwen3.6-27B`. Use `--model` to select a model ID offered by your endpoint. Qwen also reads `QWEN_MODEL` as its default. Gemini accepts `--thinking-level` and GPT accepts `--reasoning-effort`. GPT leaves temperature at the provider default unless you pass `--temperature` for a model that supports it. GPT samples eight frames per clip by default, with a budget of 50 frames per question.

Qwen’s `native` mode reads XML tool calls, `openai` uses structured function calls, and `hybrid` accepts both. For structured calls, enable tool parsing on the server. Use `--enable-thinking`, `--visual-fps` and `--visual-max-pixels` with servers that support those settings. Conversation compaction is enabled by default and can be disabled with `--no-enable-compaction`. The model server only needs access to the video bytes sent in the request. [Qwen model and serving instructions](https://huggingface.co/Qwen/Qwen3.6-27B) · [vLLM multimodal inputs](https://docs.vllm.ai/en/stable/features/multimodal_inputs/)

## Benchmark inputs

The table lists the default paths under `$DATA_ROOT/<benchmark>/`. Each evaluator also accepts explicit paths for a local copy of a benchmark.

| Benchmark argument | Annotations | Required caption memory |
| --- | --- | --- |
| `videomme` | `annotations.parquet`, filtered to long videos | `captions/<video_uid>_30sec.md` |
| `videoodyssey` | `annotations.json`, questions grouped by video | `captions/<video_uid>_30sec.md` |
| `lvbench` | `annotations.parquet` | `captions/<video_uid>_30sec.md` |
| `longvideobench` | `annotations.json`, long-duration validation subset | `captions/<video_uid>_30sec.md` |
| `scalelong` | `annotations.jsonl`, video IDs mapped to question lists | `captions/<video_uid>_30sec.md` |
| `egolife` | `annotations.json`, one subject per run | `captions.md` |
| `egor1bench` | `annotations/manual-benchmark/` and `annotations/gemini-benchmark/`, one JSON file per identity | `captions/<identity>_30sec.md` |
| `egomemreason` | `annotations.jsonl`, public questions | `captions/<identity>_30sec.md` |
| `mmlifelong` | `annotations.json`, open-ended questions | `captions.md` |
| `m3benchrobot` | `annotations.json`, robot split | `captions/<video_uid>_30sec.md` |

For per-video inputs, `--audio-dir` reads `<video_uid>_audio.md` and `--video-dir` reads `<video_uid>/<video_uid>_clip_000.mp4`, numbered from zero in 30-second intervals. The five standard video benchmarks also accept `--ocr-dir` with `<video_uid>_ocr.md`. Add these directories as `audio/`, `clips/` and `ocr/` when using the launcher.

EgoLife uses `--subject` when supplied. Otherwise it reads the benchmark alias from `subject.txt` beside `annotations.json` or derives it from `EgoLifeQA_<subject>.json`. EgoLife and MM-Lifelong accept `audio.md` via `--audio-file`. For EgoLife visual memory, supply `clip_index.json` via `--caption-json` and `clips/` via `--clip-root`. The index records `date`, `start_time`, `end_time` and `video_path`, with clips under the supplied root. For Ego-R1-Bench and EgoMemReason, place per-identity audio in `audio/<identity>_audio.md` and clip indices in `clip_indices/<identity>/<identity>_30sec.json`. MM-Lifelong uses `clips/<day>/<day>_clip_000.mp4`.

For EgoLife, Ego-R1-Bench, EgoMemReason and M3-Bench-Robot, the evaluator filters text memories by clip end time at each question’s cutoff. Use one timestamped line per memory entry. The first example uses a per-video timestamp. The second includes an egocentric day label.

```text
- `00:00:00-00:00:30` — A cup is on the table.
- `DAY1 09:00:00-09:00:30` — A cup is on the table.
```

## Prepare local clips and memories

The following commands rebuild inputs for one video benchmark. Use MP4 filenames matching the video IDs in the annotations. The splitter creates `clips/<video_uid>/<video_uid>_clip_000.mp4` and subsequent 30-second segments. It skips completed videos on restart. Choose a fresh output directory when the inputs or settings change. For Video-MME, `--videomme-parquet` selects only the long split.

```bash
python -m videoledger.split --input raw/videos --output-dir data/lvbench/clips
python -m videoledger.split --input raw/videos --output-dir work/wav --audio-only
```

To build new memories from those clips, use a separate cache for each input set and model. These commands call the selected model service. They reuse completed clip outputs after interruptions. OCR uses Gemini. Qwen speech transcription requires a compatible ASR model with `audio_url` input, selected via `--model` and `--base-url`.

```bash
python -m videoledger.generate --kind captions --provider gemini \
    --input data/lvbench/clips --cache-dir work/gemini --output-dir data/lvbench/captions
python -m videoledger.generate --kind captions --provider qwen --detailed \
    --input data/lvbench/clips --cache-dir work/qwen --output-dir data/lvbench/captions_qwen
python -m videoledger.generate --kind ocr --provider gemini \
    --input data/lvbench/clips --cache-dir work/ocr --output-dir data/lvbench/ocr
python -m videoledger.generate --kind audio --provider qwen \
    --model "$ASR_MODEL" --base-url "$ASR_BASE_URL" \
    --input work/wav --cache-dir work/asr --output-dir data/lvbench/audio
```

For offline conversion, `videoledger.preprocess markdown` accepts numbered caption or OCR text files, ASR JSON files, or one SRT file per video. It preserves the clip numbers when an entry is missing. A subtitle belongs to the interval in which the cue starts.

```bash
python -m videoledger.preprocess markdown --kind captions \
    --input work/gemini --output-dir data/lvbench/captions
python -m videoledger.preprocess markdown --kind srt \
    --input data/m3benchrobot/subtitles --output-dir data/m3benchrobot/audio
python -m videoledger.preprocess ego \
    --input raw/subject_30sec.json --output-dir data/egolife
```

EgoLife uses the original day-based clip boundaries. Its caption JSON contains `date`, `start_time`, `end_time`, `video_path` and `text` per record, with times in `HHMMSScc` and relative MP4 paths. Add `--identity` to write the per-identity caption and index layout for Ego-R1-Bench or EgoMemReason. For MM-Lifelong, use `--by-day` with the generation or Markdown command and numeric day IDs such as `4_clip_000.txt` or `4.srt`.

## Batch presets

The launcher reads the available memory directories and runs four workers by default. When `captions_qwen/` is present, the Gemini preset uses it on Video-MME and the Qwen preset uses it on Video-MME, LVBench and VideoOdyssey. Other per-video runs use `captions/`. The single-video and per-identity benchmarks follow the table above.

The Gemini preset selects `gemini-3.1-pro-preview` with high thinking and temperature 0.7. The GPT preset selects `gpt-5`, and the Qwen preset selects `Qwen/Qwen3.6-27B` with temperature 0.7. Additional CLI flags override the presets. Set `DATA_ROOT` and `OUTPUT_ROOT` to change the base directories. To compare alternative captions, pass `--captions-dir` and a separate `--output-dir`.

```bash
bash Gemini_evaluation/scripts/eval.sh videomme --num-workers 2
bash GPT_evaluation/scripts/eval.sh videomme --num-workers 2
bash Qwen_evaluation/scripts/eval.sh videomme --num-workers 2
bash scripts/eval.sh qwen all
```

## Results

Each run writes a `<tag>.checkpoint.jsonl`, ordered predictions in `<tag>.json` and per-category accuracy in `<tag>.summary.json`. Repeating the same command resumes from the checkpoint. Use a fresh output directory when changing inputs or comparing configurations. EgoMemReason’s public split has no reference answers. Use its submission file for leaderboard scoring.

```bash
python -m videoledger.submission \
    --input "output/egomemreason/<tag>.checkpoint.jsonl" \
    --output output/egomemreason/submission.json
```

Qwen additionally exports per-question predictions to `<tag>.submission.jsonl`. The submission command above builds the leaderboard JSON array from any evaluator’s checkpoint.

Pass `--save-transcripts` during evaluation to record the conversation. Transcripts store attachment metadata in place of media bytes. When Qwen compacts its context, the transcript contains the summary and the retained turns. Open the resulting file with the local viewer, which listens on loopback by default and loads a matching checkpoint if available.

```bash
python -m videoledger.viewer \
    --data "output/longvideobench/<tag>_transcripts.jsonl"
```

Checkpoints, cutoff views and transcripts can contain questions, answers and retrieved memory text. Keep them in your local output directory.
