# Identify Speakers

Map anonymous `SPEAKER_XX` labels to real names using an opening-excerpt LLM pass, producing a reviewable `speakers.json` and (optionally) a fully named transcript.

## Usage

```
/speakers <transcript.md> [--minutes N] [--apply]
```

## Arguments

- `<transcript.md>` - Transcript in the pipeline format (`**[MM:SS] SPEAKER_XX:** text`)
- `--minutes N` - Opening minutes to analyze (default 15 — where introductions happen)
- `--apply` - Also write `<transcript>_named.md` with names substituted in
- `--model` - Model ID (default: `gemini-4-hydrogen` via `GEMINI_API_KEY`)
- `--endpoint` - OpenAI-compatible server URL (e.g. `http://100.103.20.81:8080/v1` for the home-lab llama.cpp rig) — skips the Google API, defaults to `deepseek-v4.1-flash`
- `--dry-run` - Print the excerpt that would be sent; no API call

## Instructions

When the user invokes this command:

1. **Validate the transcript exists**

2. **Run identification** (default: Gemini 4 Hydrogen — cheap, structured output):
   ```bash
   python3 scripts/identify_speakers.py <transcript.md> [--minutes 15] [--apply]
   ```

   Zero-cost local alternative (home-lab llama.cpp server):
   ```bash
   python3 scripts/identify_speakers.py <transcript.md> --endpoint http://100.103.20.81:8080/v1 --apply
   ```

3. **Report results**:
   - `speakers.json` alongside the transcript: `{SPEAKER_XX: {name, confidence, evidence}}`
   - Each speaker with confidence + the exact quote that identified them
   - If `--apply`: the named transcript path

## Output

```
<episode>/
  speakers.json                          # Reviewable mapping with evidence quotes
  <transcript>_named.md                  # (--apply) names substituted in
```

## Verification (live, 2026-11-28)

Run against `strato-ico-community-ama_assemblyai_opus.md` (7 speakers self-introduce
in the first 3 minutes): **7/7 identified with high confidence**, evidence quotes
correct, named transcript rendered. Via the llama.cpp endpoint; the Gemini
Hydrogen route is the default and activates once Google AI prepay credits
are topped up.
