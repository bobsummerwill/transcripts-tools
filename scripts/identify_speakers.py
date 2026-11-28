#!/usr/bin/env python3
"""
Speaker identification: SPEAKER_XX -> real names.

Reads a transcript in the pipeline format (**[MM:SS] SPEAKER_XX:** text),
takes the opening minutes (where people introduce themselves), and asks
Gemini 4 Hydrogen to produce a speakers.json mapping:

    {
      "SPEAKER_01": {
        "name": "Art Malkov",
        "confidence": "high",
        "evidence": "So I'm Art Malkov, former CMO of Pundi X"
      },
      ...
    }

Default engine: gemini-4-hydrogen via the direct Google Gemini API
(GEMINI_API_KEY) — cheap ($1.50/$7.50 per 1M tokens), free-tier eligible.

For a zero-cost local alternative, pass --endpoint pointing at any
OpenAI-compatible server (e.g. the home-lab llama.cpp rig):

    python3 scripts/identify_speakers.py transcript.md \
        --endpoint http://100.103.20.81:8080/v1 --model deepseek-v4.1-flash

Usage:
    python3 scripts/identify_speakers.py <transcript.md> [--minutes N]
        [--output speakers.json] [--apply] [--model ID] [--endpoint URL]
        [--dry-run]

Options:
    --minutes N   Opening minutes to send for identification (default 15)
    --output      Where to write speakers.json (default: alongside input)
    --apply       Also write <transcript>_named.md with SPEAKER_XX labels
                  replaced by the identified names
    --model       Model ID (default gemini-4-hydrogen; ignored with
                  --endpoint, whose default is deepseek-v4.1-flash)
    --endpoint    OpenAI-compatible base URL (e.g. llama.cpp llama-server);
                  skips the Google API entirely
    --dry-run     Print the excerpt that would be sent, skip the API call
"""

import os
import re
import sys
import json
import argparse
import time
from pathlib import Path

# Match pipeline turns: **[MM:SS] SPEAKER_XX:** text  or  **SPEAKER_XX:** text
TURN_RE = re.compile(
    r'\*\*\[?(?:(\d+:\d{2}(?::\d{2})?))?\]?\s*(SPEAKER_\d+):\*\*\s*(.*?)(?=\n\n|\n?\*\*\[|\Z)',
    re.S,
)

SYSTEM_PROMPT = (
    "You identify speakers in transcripts from self-introductions and context. "
    "You answer with JSON only."
)

INSTRUCTION_TEMPLATE = """Below is the opening excerpt of a transcript where speakers appear as anonymous labels (SPEAKER_00, SPEAKER_01, ...).

Identify the real name of each speaker when the recording itself makes it clear — a self-introduction ("I'm X", "my name is X"), or a host introducing them ("let's welcome X", "next we have X"). Use ONLY what the excerpt states; do not guess from world knowledge.

Return ONLY a JSON object, no markdown fences, no commentary:

{{
  "SPEAKER_00": {{"name": "<real name or null>", "confidence": "high|medium|low", "evidence": "<short quote from the excerpt>"}},
  ...
}}

Rules:
- "high": the person explicitly introduces themselves or is directly introduced by name.
- "medium": strongly implied (e.g. consistently addressed by name by others).
- "low": tentative only; prefer null over speculation.
- name: null when you cannot identify them. Never invent a name.

Transcript excerpt:

{transcript}"""


def parse_turns(text):
    """Return [(timestamp_str_or_None, speaker, text)] in file order."""
    turns = []
    for m in TURN_RE.finditer(text):
        ts, speaker, body = m.group(1), m.group(2), m.group(3)
        body = " ".join(body.split())
        if body:
            turns.append((ts, speaker, body))
    return turns


def ts_to_seconds(ts):
    if not ts:
        return None
    parts = ts.split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None
    return None


def build_excerpt(text, minutes):
    """Speaker-labeled turns from the opening `minutes`, or the head of the file."""
    turns = parse_turns(text)
    if not turns:
        head = "\n".join(text.splitlines()[:200])
        return head, []

    limit = minutes * 60
    selected = []
    for ts, speaker, body in turns:
        secs = ts_to_seconds(ts)
        if secs is None or secs <= limit:
            selected.append((ts, speaker, body))
        else:
            break

    if not selected:
        selected = turns[:40]

    excerpt_lines = []
    for ts, speaker, body in selected:
        prefix = f"[{ts}] " if ts else ""
        excerpt_lines.append(f"{prefix}{speaker}: {body}")
    return "\n\n".join(excerpt_lines), selected


def extract_json(raw):
    """Robustly extract the first JSON object from a model reply."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model reply")
    return json.loads(text[start:end + 1])


def run_with_retries(fn, max_attempts=3, base_delay=5.0):
    """Retry transient-looking failures (429/timeout/5xx) with backoff."""
    transient = re.compile(
        r"(rate.?limit|429|too many requests|timeout|timed out|"
        r"connection (error|reset|refused)|temporarily unavailable|"
        r"server (error|overloaded)|50[023]|overloaded)",
        re.IGNORECASE,
    )
    last = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as e:
            last = e
            if not transient.search(str(e)) or attempt == max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(f"  ⚠ Transient error (attempt {attempt}/{max_attempts}), retrying in {delay:.0f}s")
            time.sleep(delay)
    raise last


def call_google(prompt, model):
    """Direct Google Gemini API via google-genai."""
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set (https://aistudio.google.com/apikey)")

    client = genai.Client(api_key=api_key)

    def _call():
        response = client.models.generate_content(
            model=model,
            contents=[{"role": "user", "parts": [{"text": prompt}]}],
            config={
                "system_instruction": SYSTEM_PROMPT,
                "max_output_tokens": 4096,
                "temperature": 0.0,
            },
        )
        parts = getattr(getattr(response.candidates[0], "content", None), "parts", None) \
            if getattr(response, "candidates", None) else None
        if not parts:
            raise RuntimeError(f"Empty response from {model}")
        return "".join(getattr(p, "text", "") or "" for p in parts)

    return run_with_retries(_call)


def call_openai_compatible(prompt, model, endpoint):
    """Any OpenAI-compatible server (e.g. llama.cpp llama-server)."""
    from openai import OpenAI

    client = OpenAI(base_url=endpoint, api_key="no-key-required")

    def _call():
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=4096,
            temperature=0.0,
            stream=True,
        )
        out = []
        for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                text = getattr(delta, "content", None)
                if text:
                    out.append(text)
        return "".join(out)

    return run_with_retries(_call)


def main():
    parser = argparse.ArgumentParser(
        description="Identify speakers (SPEAKER_XX -> names) via an opening-excerpt LLM pass"
    )
    parser.add_argument("transcript", help="Transcript .md in the pipeline format")
    parser.add_argument("--minutes", type=int, default=15,
                        help="Opening minutes to send for identification (default 15)")
    parser.add_argument("--output", default=None,
                        help="speakers.json output path (default: alongside the transcript)")
    parser.add_argument("--apply", action="store_true",
                        help="Also write <transcript>_named.md with names substituted in")
    parser.add_argument("--model", default=os.environ.get("GEMINI_SPEAKER_MODEL", "gemini-4-hydrogen"),
                        help="Model ID (default: gemini-4-hydrogen)")
    parser.add_argument("--endpoint", default=None,
                        help="OpenAI-compatible base URL (e.g. llama.cpp server) instead of Google API")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the excerpt that would be sent; skip the API call")
    args = parser.parse_args()

    transcript_path = Path(args.transcript)
    if not transcript_path.exists():
        print(f"Error: transcript not found: {transcript_path}")
        sys.exit(1)

    text = transcript_path.read_text(encoding="utf-8")
    excerpt, selected = build_excerpt(text, args.minutes)
    speakers_seen = sorted({s for _, s, _ in selected}) or sorted({s for _, s, _ in parse_turns(text)})

    if not speakers_seen:
        print("Error: no SPEAKER_XX labels found in the transcript.")
        sys.exit(1)

    print(f"Speakers in excerpt: {', '.join(speakers_seen)}")
    print(f"Excerpt: {len(excerpt.splitlines())} turns, {len(excerpt)} chars "
          f"(first {args.minutes} min)")

    if args.dry_run:
        print("\n--- EXCERPT PREVIEW (first 800 chars) ---")
        print(excerpt[:800])
        print("--- END PREVIEW ---")
        print("Dry run: no API call made.")
        return

    prompt = INSTRUCTION_TEMPLATE.format(transcript=excerpt)

    print(f"Identifying speakers with "
          f"{'OpenAI-compatible ' + args.model + ' @ ' + args.endpoint if args.endpoint else args.model + ' (direct Google Gemini API)'} ...")

    try:
        if args.endpoint:
            model = args.model if args.model != "gemini-4-hydrogen" else "deepseek-v4.1-flash"
            raw = call_openai_compatible(prompt, model, args.endpoint)
        else:
            raw = call_google(prompt, args.model)
    except Exception as e:
        print(f"Error: speaker identification failed: {e}")
        sys.exit(1)

    try:
        mapping = extract_json(raw)
    except Exception as e:
        print(f"Error: could not parse model reply as JSON: {e}")
        print("--- raw reply (first 400 chars) ---")
        print(raw[:400])
        sys.exit(1)

    # Normalize + keep only speakers actually present
    speakers = {}
    for speaker, info in mapping.items():
        if speaker not in speakers_seen:
            continue
        if isinstance(info, dict):
            name = info.get("name") or None
            speakers[speaker] = {
                "name": name,
                "confidence": info.get("confidence") or "low",
                "evidence": (info.get("evidence") or "")[:200],
            }
        elif isinstance(info, str):
            speakers[speaker] = {"name": info or None, "confidence": "medium",
                                  "evidence": ""}

    out_path = Path(args.output) if args.output else transcript_path.parent / "speakers.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(speakers, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Saved: {out_path}")

    for speaker in speakers_seen:
        info = speakers.get(speaker, {})
        name = info.get("name")
        conf = info.get("confidence", "-")
        print(f"  {speaker}: {name or '(unidentified)'}  [{conf}]"
              + (f"  — \"{info['evidence']}\"" if info.get("evidence") else ""))

    if args.apply:
        named = {}
        for speaker, info in speakers.items():
            if info.get("name"):
                named[speaker] = info["name"]
        if not named:
            print("\nNo confidently-named speakers; skipping --apply.")
            return

        def sub(m):
            speaker = m.group(2)
            return f"**[{m.group(1)}] {named.get(speaker, speaker)}:**" if m.group(1) \
                else f"**{named.get(speaker, speaker)}:**"

        new_text = re.sub(
            r'\*\*\[?(?:(\d+:\d{2}(?::\d{2})?))?\]?\s*(SPEAKER_\d+):\*\*',
            sub, text)
        named_path = transcript_path.with_name(transcript_path.stem + "_named.md")
        tmp = named_path.with_suffix(".md.tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, named_path)
        print(f"✓ Named transcript: {named_path} "
              f"({len(named)}/{len(speakers_seen)} speakers substituted)")


if __name__ == "__main__":
    main()
