#!/usr/bin/env python
"""
Classify emails from a text file or a directory of text files.

For each email it prints the sender's name, the receiver's name and a
classification (Phishing / Spam / Legitimate). Django is not required.

Usage (run from the project folder):
    export GEMINI_API_KEY="your-key"
    python classify_emails.py emails.txt
    python classify_emails.py ./inbox/
    python classify_emails.py ./inbox/ --recursive --output results.csv
    python classify_emails.py emails.txt --split separator # emails split by --- lines
    python classify_emails.py emails.txt --no-llm          # local model only

How emails are separated (--split):
    line (default)       every non-empty line is its own email.
    separator            a line made only of --- or === (3 or more) splits one
                         file into several emails. A file with no such line is
                         a single email.
    none                 each file is exactly one email.
"""
import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path

from emailapp.extraction import classify_messages, extract_names

# Only the one-line warning below is useful in the CLI, not a traceback.
logging.getLogger("emailapp").setLevel(logging.CRITICAL)

SEPARATOR_RE = re.compile(r"^\s*(?:-{3,}|={3,})\s*$", re.MULTILINE)
# Emails from the same file sent to Gemini in one call (saves API quota).
BATCH_SIZE = 10
FIELDS = ["file", "email_no", "sender", "receiver", "classification", "reason", "method"]


def find_files(path, recursive, pattern):
    if path.is_file():
        return [path]
    if path.is_dir():
        files = path.rglob(pattern) if recursive else path.glob(pattern)
        return sorted(f for f in files if f.is_file())
    raise FileNotFoundError(f"No such file or directory: {path}")


def split_emails(content, mode):
    if mode == "none":
        parts = [content]
    elif mode == "line":
        parts = content.splitlines()
    elif mode == "separator":
        parts = SEPARATOR_RE.split(content)
    else:
        parts = [content]
    return [p.strip() for p in parts if p.strip()]


def write_output(rows, out_path):
    out = Path(out_path)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def print_table(rows):
    headers = ["File", "#", "Sender", "Receiver", "Classification"]
    data = [[r["file"], str(r["email_no"]), r["sender"], r["receiver"], r["classification"]]
            for r in rows]
    widths = [max(len(h), *(len(row[i]) for row in data)) for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for row in data:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify emails from text files.")
    parser.add_argument("path", help="A text file, or a directory of text files")
    parser.add_argument("--split", choices=["separator", "line", "none"], default="line",
                        help="How to split a file into emails (default: line)")
    parser.add_argument("--pattern", default="*.txt", help="File pattern for directories (default: *.txt)")
    parser.add_argument("--recursive", action="store_true", help="Also search subdirectories")
    parser.add_argument("--output", metavar="FILE", help="Save results to a .csv or .json file")
    parser.add_argument("--no-llm", action="store_true", help="Skip Gemini; use the local model only")
    args = parser.parse_args(argv)

    try:
        files = find_files(Path(args.path), args.recursive, args.pattern)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not files:
        print(f"No files matching {args.pattern} found in {args.path}", file=sys.stderr)
        return 1

    # Read everything first. Emails are grouped per file, BATCH_SIZE at a time
    # (a file with fewer emails is sent as one smaller batch).
    batches = []
    for file in files:
        content = file.read_text(encoding="utf-8", errors="replace")
        emails = list(enumerate(split_emails(content, args.split), start=1))
        for k in range(0, len(emails), BATCH_SIZE):
            batches.append((file, emails[k:k + BATCH_SIZE]))

    rows = []
    use_llm = not args.no_llm
    failures_in_a_row = 0
    MAX_FAILURES = 3
    interrupted = False

    try:
        for b, (file, batch) in enumerate(batches, start=1):
            first, last = batch[0][0], batch[-1][0]
            print(f"[batch {b}/{len(batches)}] {file.name} emails {first}-{last} "
                  f"({len(batch)} in one call) ...", file=sys.stderr, flush=True)
            texts = [text for _, text in batch]
            results = classify_messages(texts, use_llm=use_llm)

            if use_llm and any("unavailable" in method for _, _, method in results):
                failures_in_a_row += 1
                warning = next(m for _, _, m in results if "unavailable" in m)
                print(f"  Warning: {warning}", file=sys.stderr, flush=True)
                if failures_in_a_row >= MAX_FAILURES:
                    use_llm = False
                    print(f"  Gemini failed {MAX_FAILURES} batches in a row; using the local "
                          "model for the remaining emails.", file=sys.stderr, flush=True)
            elif use_llm:
                failures_in_a_row = 0

            for (number, email_text), (label, reason, method) in zip(batch, results):
                sender, receiver = extract_names(email_text)
                rows.append({
                    "file": file.name,
                    "email_no": number,
                    "sender": sender,
                    "receiver": receiver,
                    "classification": label,
                    "reason": reason,
                    "method": method,
                })
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted - saving the results so far.", file=sys.stderr)

    if not rows:
        print("No emails found (the files were empty).", file=sys.stderr)
        return 1

    print_table(rows)
    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    print("\nTotal: {} email(s) - {}".format(
        len(rows), ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))))

    if args.output:
        write_output(rows, args.output)
        print(f"Saved results to {args.output}")
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
