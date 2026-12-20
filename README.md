# VideoLedger

[![Paper](https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)][paper]
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E)][huggingface]

[paper]: https://arxiv.org/abs/2612.22519
[huggingface]: https://huggingface.co/datasets/code-kunkun/VideoLedger_data

This is the official repository for the paper:

> **VideoLedger: Index-and-Revisit Memory for Long-Horizon Video Stream Understanding**

VideoLedger evaluates Gemini, GPT and Qwen on ten video question-answering benchmarks. The default evaluation combines **caption + audio + video revisit**. The model searches timestamped visual descriptions and speech transcripts, then revisits the relevant source clips when it needs more detail. [OCR](#optional-ocr-extension) is an optional extension for reading on-screen text.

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

Place the [VideoLedger data snapshot][huggingface] under `data/` or set `DATA_ROOT` to its root when using the batch launcher. The snapshot includes annotations, text memories and clip indices. **Video revisit requires local MP4 clips.** The snapshot does not include videos. See [Prepare local clips and memories](#prepare-local-clips-and-memories) to split source videos.

For LongVideoBench, the default evaluation uses the following inputs under `data/longvideobench/`.

| Input | Path | Python argument |
| --- | --- | --- |
| Caption | `captions/<video_uid>_30sec.md` | `--captions-dir` |
| Audio transcript | `audio/<video_uid>_audio.md` | `--audio-dir` |
| Video revisit | `clips/<video_uid>/<video_uid>_clip_000.mp4` and subsequent clips | `--video-dir` |

Check text coverage offline before calling a model. The batch launcher automatically includes OCR when it finds an `ocr/` directory on a supported benchmark. Pass `--no-ocr` to reproduce the default configuration with the downloaded snapshot.

```bash
bash scripts/eval.sh gemini all --no-ocr --check-inputs
```

The counts show how many questions have at least one text entry in each category. For time-limited questions, only entries ending by the cutoff count. Audio coverage varies by video. With `--no-ocr`, expect `OCR=0`. See the [data card][huggingface] for coverage by benchmark. This check does not verify MP4 availability.

## Run an evaluation

Choose a model and run its command from the repository root. Each example evaluates the first LongVideoBench question with all three inputs. The Python entry points leave OCR off unless you pass `--ocr-dir`.

**Gemini**

```bash
python -m Gemini_evaluation.run_eval_all \
    --benchmark longvideobench \
    --data data/longvideobench/annotations.json \
    --captions-dir data/longvideobench/captions \
    --audio-dir data/longvideobench/audio \
    --video-dir data/longvideobench/clips \
    --output-dir output/longvideobench \
    --limit 1 --num-workers 1
```

**GPT**

```bash
python -m GPT_evaluation.run_eval_all \
    --benchmark longvideobench \
    --data data/longvideobench/annotations.json \
    --captions-dir data/longvideobench/captions \
    --audio-dir data/longvideobench/audio \
    --video-dir data/longvideobench/clips \
    --output-dir output/gpt/longvideobench \
    --reasoning-effort high --limit 1 --num-workers 1
```

**Qwen**

```bash
python -m Qwen_evaluation.run_eval_all \
    --benchmark longvideobench \
    --data data/longvideobench/annotations.json \
    --captions-dir data/longvideobench/captions \
    --audio-dir data/longvideobench/audio \
    --video-dir data/longvideobench/clips \
    --output-dir output/qwen/longvideobench \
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

For `videomme`, `videoodyssey`, `lvbench`, `longvideobench`, `scalelong` and `m3benchrobot`, use the [per-video input layout](#use-the-prepared-data) under the corresponding benchmark directory. Number 30-second clips from zero for each video.

EgoLife uses `--subject` when supplied. Otherwise it reads the benchmark alias from `subject.txt` beside `annotations.json` or derives it from `EgoLifeQA_<subject>.json`. EgoLife and MM-Lifelong accept `audio.md` via `--audio-file`. For EgoLife visual memory, supply `clip_index.json` via `--caption-json` and `clips/` via `--clip-root`. The index records `date`, `start_time`, `end_time` and `video_path`, with clips under the supplied root. For Ego-R1-Bench and EgoMemReason, place per-identity audio in `audio/<identity>_audio.md` and clip indices in `clip_indices/<identity>/<identity>_30sec.json`. MM-Lifelong uses `clips/<day>/<day>_clip_000.mp4`.

For EgoLife, Ego-R1-Bench, EgoMemReason and M3-Bench-Robot, the evaluator filters text memories by clip end time at each question’s cutoff. Use one timestamped line per memory entry. The first example uses a per-video timestamp. The second includes an egocentric day label.

```text
- `00:00:00-00:00:30` — A cup is on the table.
- `DAY1 09:00:00-09:00:30` — A cup is on the table.
```

## Prepare local clips and memories

The following commands rebuild the LongVideoBench inputs used in the evaluation examples. Use MP4 filenames matching the video IDs in the annotations. The splitter creates `clips/<video_uid>/<video_uid>_clip_000.mp4` and subsequent 30-second segments. It skips completed videos on restart. Choose a fresh output directory when the inputs or settings change. For Video-MME, `--videomme-parquet` selects only the long split.

```bash
python -m videoledger.split --input raw/videos --output-dir data/longvideobench/clips
python -m videoledger.split --input raw/videos --output-dir work/wav --audio-only
```

To build new memories from those clips, use a separate cache for each input set and model. These commands call the selected model service. They reuse completed clip outputs after interruptions. Qwen speech transcription requires a compatible ASR model with `audio_url` input, selected via `--model` and `--base-url`.

```bash
python -m videoledger.generate --kind captions --provider gemini \
    --input data/longvideobench/clips --cache-dir work/gemini --output-dir data/longvideobench/captions
python -m videoledger.generate --kind captions --provider qwen --detailed \
    --input data/longvideobench/clips --cache-dir work/qwen --output-dir data/longvideobench/captions_qwen
python -m videoledger.generate --kind audio --provider qwen \
    --model "$ASR_MODEL" --base-url "$ASR_BASE_URL" \
    --input work/wav --cache-dir work/asr --output-dir data/longvideobench/audio
```

For offline conversion, `videoledger.preprocess markdown` accepts numbered caption or OCR text files, ASR JSON files, or one SRT file per video. It preserves the clip numbers when an entry is missing. A subtitle belongs to the interval in which the cue starts.

```bash
python -m videoledger.preprocess markdown --kind captions \
    --input work/gemini --output-dir data/longvideobench/captions
python -m videoledger.preprocess markdown --kind srt \
    --input data/m3benchrobot/subtitles --output-dir data/m3benchrobot/audio
python -m videoledger.preprocess ego \
    --input raw/subject_30sec.json --output-dir data/egolife
```

EgoLife uses the original day-based clip boundaries. Its caption JSON contains `date`, `start_time`, `end_time`, `video_path` and `text` per record, with times in `HHMMSScc` and relative MP4 paths. Add `--identity` to write the per-identity caption and index layout for Ego-R1-Bench or EgoMemReason. For MM-Lifelong, use `--by-day` with the generation or Markdown command and numeric day IDs such as `4_clip_000.txt` or `4.srt`.

## Batch presets

The launcher runs four workers by default. It detects audio transcripts and local clips when present. Use `--no-ocr` to run the default **caption + audio + video revisit** configuration even when the dataset contains OCR files.

When `captions_qwen/` is present, the Gemini preset uses it on Video-MME and the Qwen preset uses it on Video-MME, LVBench and VideoOdyssey. Other per-video runs use `captions/`. The single-video and per-identity benchmarks follow the table above.

The Gemini preset selects `gemini-3.1-pro-preview` with high thinking and temperature 0.7. The GPT preset selects `gpt-5`, and the Qwen preset selects `Qwen/Qwen3.6-27B` with temperature 0.7. Additional CLI flags override the presets. Set `DATA_ROOT` and `OUTPUT_ROOT` to change the base directories. To compare alternative captions, pass `--captions-dir` and a separate `--output-dir`.

```bash
bash Gemini_evaluation/scripts/eval.sh videomme --no-ocr --num-workers 2
bash GPT_evaluation/scripts/eval.sh videomme --no-ocr --num-workers 2
bash Qwen_evaluation/scripts/eval.sh videomme --no-ocr --num-workers 2
bash scripts/eval.sh qwen all --no-ocr
```

## Optional OCR extension

OCR adds searchable on-screen text, such as signs, subtitles and interface labels, alongside the three default inputs. The evaluators support OCR on `videomme`, `videoodyssey`, `lvbench`, `longvideobench` and `scalelong` when `ocr/<video_uid>_ocr.md` is available.

For the [Python examples](#run-an-evaluation), add `--ocr-dir data/longvideobench/ocr` and choose a separate `--output-dir`. With the batch launcher, omit `--no-ocr` to use the benchmark’s `ocr/` directory. This example keeps the OCR run in its own output directory.

```bash
bash scripts/eval.sh gemini longvideobench \
    --output-dir output/longvideobench-ocr --limit 1 --num-workers 1
```

If you need to generate OCR memory, run the Gemini OCR step on local clips.

```bash
python -m videoledger.generate --kind ocr --provider gemini \
    --input data/longvideobench/clips --cache-dir work/ocr --output-dir data/longvideobench/ocr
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

## Citation

If you use VideoLedger in your research, please cite our paper.

```bibtex
@misc{liu2026videoledgerindexandrevisitmemorylonghorizon,
  title = {VideoLedger: Index-and-Revisit Memory for
           Long-Horizon Video Stream Understanding},
  author = {Yikun Liu and Haicheng Wang and Fan Zhang and Zequn Yang
            and Yuan Liu and Zhongyin Zhao and Le Tian and Xiao Zhou
            and Jiangchao Yao and Yanfeng Wang and Weidi Xie},
  year = {2026},
  eprint = {2612.22519},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.22519}
}
```
