"""Build an EgoMemReason leaderboard submission from an evaluation checkpoint.

The output is a JSON array of records such as
    {"example_id": 1, "predicted_answer": "A"}

Each input line in the checkpoint jsonl is expected to contain at least:
    - example_id (int) or ID (str/int fallback)
    - predicted_letter (str, single letter)  OR  response (str, last letter
      will be used as a fallback when predicted_letter is missing/empty)
    - choices (list[str], optional) -- used to validate the letter range
"""

import argparse
import json
import re
import string
import sys
from pathlib import Path

from .storage import retry_storage, write_text


LETTERS = string.ascii_uppercase


def extract_letter(record):
    """Return a single uppercase letter prediction or None."""
    letter = record.get("predicted_letter")
    if isinstance(letter, str):
        letter = letter.strip().upper()
        if len(letter) == 1 and letter in LETTERS:
            return letter

    # Fallback: try to recover a letter from the response text.
    response = record.get("response")
    if isinstance(response, str) and response.strip():
        # Look for the last standalone letter token (A-J etc.) in the response.
        # We scan from the end so we pick the model's final answer.
        matches = re.findall(r"\b([A-J])\b", response.upper())
        if matches:
            return matches[-1]
    return None


def get_example_id(record):
    """Resolve example_id as an integer when possible."""
    if "example_id" in record and record["example_id"] is not None:
        try:
            return int(record["example_id"])
        except (TypeError, ValueError):
            return record["example_id"]
    if "ID" in record and record["ID"] is not None:
        try:
            return int(record["ID"])
        except (TypeError, ValueError):
            return record["ID"]
    return None


def validate_letter(letter, choices):
    """If choices is a non-empty list, ensure letter is within range."""
    if not choices or not isinstance(choices, list):
        return letter
    n = len(choices)
    if n <= 0 or n > len(LETTERS):
        return letter
    valid = set(LETTERS[:n])
    if letter in valid:
        return letter
    return None


@retry_storage
def build_submission(input_path, default_letter="A", strict=False):
    submission = []
    seen_ids = {}
    skipped = 0
    fallback_used = 0

    with open(input_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[warn] line {line_no}: invalid json ({e})", file=sys.stderr)
                skipped += 1
                continue

            ex_id = get_example_id(rec)
            if ex_id is None:
                print(f"[warn] line {line_no}: missing example_id, skipping", file=sys.stderr)
                skipped += 1
                continue

            letter = extract_letter(rec)
            letter = validate_letter(letter, rec.get("choices"))

            if letter is None:
                if strict:
                    print(f"[warn] line {line_no}: example_id={ex_id} has no valid letter, skipping",
                          file=sys.stderr)
                    skipped += 1
                    continue
                letter = default_letter
                fallback_used += 1

            if ex_id in seen_ids:
                # Keep the first occurrence; warn on conflicts.
                if seen_ids[ex_id] != letter:
                    print(f"[warn] duplicate example_id={ex_id} with different letters "
                          f"({seen_ids[ex_id]} vs {letter}); keeping first", file=sys.stderr)
                continue
            seen_ids[ex_id] = letter
            submission.append({"example_id": ex_id, "predicted_answer": letter})

    # Sort by example_id when possible for stable output.
    try:
        submission.sort(key=lambda x: int(x["example_id"]))
    except (TypeError, ValueError):
        submission.sort(key=lambda x: str(x["example_id"]))

    return submission, skipped, fallback_used


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", "-i", required=True,
                        help="Path to checkpoint .jsonl produced by the eval script.")
    parser.add_argument("--output", "-o", required=True,
                        help="Path to write the submission .json file.")
    parser.add_argument("--default-letter", default="A",
                        help="Letter to use when no valid prediction is found "
                             "(default: A). Ignored if --strict is set.")
    parser.add_argument("--strict", action="store_true",
                        help="Skip records with no valid prediction instead of "
                             "filling with --default-letter.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_file():
        print(f"[error] input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    submission, skipped, fallback_used = build_submission(
        input_path, default_letter=args.default_letter.strip().upper(),
        strict=args.strict,
    )

    retry_storage(output_path.parent.mkdir)(parents=True, exist_ok=True)
    write_text(output_path, json.dumps(submission, ensure_ascii=False, indent=2))

    print(f"[ok] wrote {len(submission)} predictions to {output_path}")
    if skipped:
        print(f"[ok] skipped {skipped} records")
    if fallback_used:
        print(f"[ok] used --default-letter for {fallback_used} records")


if __name__ == "__main__":
    main()
