# Deep Repository Review: `bobsummerwill/transcripts`

*Reviewed by Gemini 4 Neon — November 28, 2026*

---

## 1. Executive Summary

This repository started as a pragmatic, battle-tested podcast transcription pipeline (`strato-net/strato-transcripts`, focused on *Early Days of Ethereum* and *STRATO / Onchain Oracles*) and evolved organically through rapid model benchmarking, GPU hardware bring-up, and video captioning experiments.

**What works well and is worth preserving:**
- **Empirical rigor**: `outputs/quality_report.md` is genuinely valuable engineering — testing 15 episodes × 3 transcribers × 3 LLMs proved why AssemblyAI beat local/cloud WhisperX on diarization and why frontier LLMs diverge sharply on verbatim retention vs. condensation.
- **Practical guardrails**: `strip_ai_preamble()`, output length/timestamp sanity checks, and deterministic canonical spelling normalization are the right instincts for production transcript pipelines.
- **Honest workaround tracking**: `WORKAROUNDS.md` documents upstream issues/PRs cleanly rather than hiding patches.

**What needs an overhaul (now that this is your general-purpose `bobsummerwill/transcripts` fork):**
1. **Models & ASR stack are severely outdated (some literally retired)**: `claude-opus-4-1-20250805` is retired and 3.75× more expensive than Claude Opus 5.5; OpenRouter/OpenAI/Gemini/Grok/Qwen/local Ollama model IDs are 1–3 generations behind; AssemblyAI still uses legacy defaults + deprecated `word_boost`; `google-generativeai==0.8.5` is deprecated and unused; Replicate `whisperx-cloud` costs $2.88/hr (~12× more than AssemblyAI's current flagship!) for the worst diarization in your own benchmarks.
2. **Several silent, high-impact bugs in the active code**:
   - The glossary loader silently truncates alphabetically to `people[:30]` and `terms[:50]` — throwing away **89% of your people list (`C–Z`)** and **68% of your terms list (`F–Z`)** before the LLM ever sees them.
   - `transcript_to_srt.py` and `process_video.sh` are **completely broken** for new episodes (they require `*_words.json`, which `process_single_transcribe_and_diarize.py` stopped generating).
   - Timestamp regexes in `strip_ai_preamble()` and `validate_output_quality()` only match `MM:SS` and silently miss all `H:MM:SS` timestamps past 59:59.
   - `README.md`, `WORKAROUNDS.md`, `.claude/commands/setup.md`, and 3 shell scripts still reference the deleted `install_packages_and_venv.sh`.
   - Hardcoded STRATO/Ethereum regex rules globally rewrite `"James Bond"` → `"Kieren James-Lubin"`, `"Kieran"` → `"Kieren"`, and `"samuel"` → `"Summerwill"` on *every* transcript.
3. **Mixed concerns & 114 MB of repo bloat**: Pipeline code (280 KB) is buried inside a 114 MB repo containing 60 MB of committed raw/A-B transcript blobs (`*_words.json` up to 8.5 MB each), 52 MB of `.git` history, and an unrelated 3.8 MB `gpu_benchmarks/` suite (including a committed 3.6 MB x86_64 ELF binary `vkpeak`).
4. **Fragile environment management**: 772 lines of Ubuntu-24.04/macOS-14-only shell scripts doing line-number `sed` edits (`412s/...`) and runtime monkey-patches inside `site-packages/` — broken on Arch/Omarchy, Ubuntu 26.04, and macOS 15+.

---

## 2. Repository Inventory & Structural Snapshot

| Area | Size | Files / Dirs | Notes |
|------|------|--------------|-------|
| `.git/` | 52 MB | — | Heavy from historical `*_words.json` & binary commits |
| `intermediates/` | 42 MB | 251 files / 86 dirs | Mix of `.md`, huge `*_words.json` (up to 8.5 MB each), `.srt`/`.ass`, `test_audio/` |
| `outputs/` | 18 MB | 404 files / 82 dirs | Mix of canonical transcripts and 9–13× historical A/B model matrices |
| `gpu_benchmarks/` | 3.8 MB | ~35 files | Unrelated GPU benchmarker + committed 3.6 MB `bin/vkpeak` ELF + accidental nested `gpu_benchmarks/gpu_benchmarks/results/` |
| `scripts/` | 280 KB | 22 scripts | 9 Python scripts + 13 Bash scripts; no tests, no `pyproject.toml` |
| `.claude/` | 68 KB | 14 files | 13 slash commands + 1 skill (several out of sync with actual scripts) |
| Root docs/config | ~40 KB | 8 files | `README.md`, `AI_PROVIDERS.md`, `VIDEO_PROCESSING.md`, `WORKAROUNDS.md`, `requirements.txt`, `setup_env.sh.example`, `.gitignore`, `LICENSE` |

**Corpus naming hygiene issues spotted in `intermediates/` & `outputs/`:**
- Inconsistent prefixes for the same show: `onchain-oracles-*`, `online-oracles-*`, and `Online Oracles_ Everyday Crypto Spending & Crypto Credit Cards` (spaces, uppercase, `&`, and `_` — which breaks underscore-splitting scripts).
- Duplicate episode numbering: two `episode012-*` (`fabian-vogelsteller`, `martin-becze`), two `episode013-*` (`alex-van-de-sande`, `zsolt-felfoldi`), three `episodeNNN-*` placeholders.
- Count drift: 86 directories in `intermediates/` vs. 82 in `outputs/`, plus `intermediates/test_audio/`.

---

## 3. Outdated Models & Transcription Stack (Late-2026 Reality Check)

### 3.1 Cloud Speech-to-Text & Diarization

| Engine | Current in Repo | Status / Issues | Late-2026 Recommendation |
|--------|-----------------|-----------------|--------------------------|
| **AssemblyAI** | `assemblyai==0.46.0`, no `speech_models` specified, deprecated `word_boost` + `boost_param='high'`; README cites `$1.08/hr` | Legacy default model; no language detection; drops word-level JSON; 5× outdated pricing in docs | **Primary Cloud ASR — Upgrade to `assemblyai-stt-3-7`** (with `["assemblyai-stt-3-7", "universal-2"]` fallback). **$0.21/hr + $0.02/hr diarization = $0.23/hr** (~5× cheaper than docs!). Lowest DER among major APIs (~10.7%). Supports both **`keyterms_prompt`** (up to 1,000 exact-spelled names/terms, ≤6 words each) **and** natural-language **`prompt`** (up to 1,500 words of domain/style guidance) + `language_detection=True`. |
| **ElevenLabs Scribe v2** | Not present | — | **Strong Cloud Alternative #2 (`scribe_v2`)**. ~$0.22–$0.40/hr, 90+ languages, up to 10-hour files / 3 GB, strong multilingual accuracy, diarization, keyterm prompting, and non-speech audio event tags. |
| **Deepgram Nova-3** | Not present | — | **Fast/Cheap Batch Option (`nova-3`)**. ~$0.26/hr ($0.0043/min) with diarization included, `language=multi` code-switching. Higher DER (~17.4%) than AssemblyAI-STT-3.7, so best as a fast/cheap fallback or cross-check. |
| **WhisperX Cloud (Replicate)** | `thomasmol/whisper-diarization:1495a9cd...` (`$2.88/hr`) | **12× more expensive** than AssemblyAI-STT-3.7 while scoring **worst** (Grade C+) on diarization in your own `outputs/quality_report.md` | **Remove entirely.** Zero economic or quality justification left. |

### 3.2 Local GPU Speech-to-Text & Diarization

Your own `outputs/quality_report.md` found local WhisperX (`large-v3` + `pyannote 3.1`) had a **21% catastrophic corruption rate** (hallucinated `"Thank you"` loops and `"!!!"` strings), ran at ~3× realtime (~20 min/hr), and required 3 fragile `site-packages/` patches + locking the OS to Ubuntu 24.04.

In late 2026, open-source local ASR/diarization has moved far past Whisper `large-v3` + `pyannote 3.1`:

| Role | Current in Repo | Late-2026 Local Upgrade Options | Why It's Better |
|------|-----------------|----------------------------------|-----------------|
| **Local ASR (Accuracy leader)** | `whisperx` + `large-v3` (hardcoded `language="en"`) | **`Qwen3-ASR-1.7B`** (Apache 2.0, served via `vLLM` or Python) | ~5.4% avg WER, 52 languages/dialects, built-in language ID & timestamps, no Whisper repetition hallucinations. |
| **Local ASR (Throughput leader)** | `whisperx` + `large-v3` (~3× realtime) | **`NVIDIA Parakeet TDT 0.6B v3`** (NeMo / `sherpa-onnx` / `Speaches`) | Hundreds-to-thousands × realtime on modern NVIDIA GPUs, 25 European languages, native timestamps, immune to Whisper hallucination loops. |
| **Local ASR (All-in-one diarized)** | WhisperX + glued pyannote overlap | **`VibeVoice-ASR`** | Purpose-built for multi-speaker meetings with native speaker labeling — eliminates the fragile ASR↔diarization alignment glue. |
| **Local ASR (99-lang Whisper fallback)** | `whisperx` `large-v3` | **`faster-whisper` 1.2+ (`large-v3-turbo`)** or **`whisper.cpp`** with **Silero VAD** | 6× faster than `large-v3`, dramatically fewer hallucinations when gated by Silero VAD (`vad_filter=True`), no WhisperX patch baggage. |
| **Local Diarization** | `pyannote/speaker-diarization-3.1` (`pyannote.audio==4.0.1`) | **`pyannote/speaker-diarization-community-1`** (pyannote 4.0 gen, CC-BY-4.0) or **NVIDIA Sortformer** | `community-1` replaces 3.1 with powerset segmentation + WeSpeaker + VBx clustering — major DER improvement with no speaker cap. |

### 3.3 New Capability Worth Adding: Multimodal Audio-Direct Pass

Every model in the current pipeline only sees *raw text* after ASR has already mangled proper nouns. For example, in `outputs/strato-ico-community-ama/strato-ico-community-ama_assemblyai_opus.md` lines 13 & 15:
> `Hi, yeah, I'm James from SDR` / `And I'm Natasha from SDR` (actually *Jim / Natasha from STRATO* — neither ASR nor text-only Opus recovered `"STRATO"` from `"SDR"`).

With late-2026 native-audio 1M-context models (**Gemini 4 Hydrogen** at $1.50/$7.50 or **Gemini 4 Neon** at $3/$15 via the `google-genai` File API), you can either:
1. Run an **audio-grounded repair pass** (pass the audio + ASR draft + glossary together so the model can *hear* accented names and overlapping speakers), or
2. Use native audio transcription directly for short (<30 min) or heavily accented clips where traditional ASR struggles.

### 3.4 Post-Processing LLMs (Hosted & Local)

| Slot | Current in Repo | Problem Today (Nov 2026) | Recommended Replacement | Context / Max Out | Standard Price (in / out per 1M) | Batch Price (50% off) |
|------|-----------------|--------------------------|-------------------------|-------------------|----------------------------------|-----------------------|
| **opus** (Primary quality) | `claude-opus-4-1-20250805` (Direct Anthropic) | **RETIRED from Claude API**; 200K/32K limits; was $15/$75 (**3.75× pricier**) | **`claude-opus-5-5`** (default) or **`claude-fable-5-2`** (flagship ceiling) | 1M / 128K | `$4 / $20` (Fable 5.2: `$8 / $40`) | `$2 / $10` (`$4 / $20`) |
| **sonnet** *(add)* | Not configured | Missing fast high-quality Anthropic tier | **`claude-sonnet-5-5`** | 1M / 128K | `$2 / $10` | `$1 / $5` |
| **gemini** | `google/gemini-3.1-pro-preview` (OpenRouter) | Old preview model; extra OpenRouter fee; deprecated unused `google-generativeai` in reqs | **`gemini-4-neon`** (Direct via `google-genai` SDK; covered by your Google AI Pro monthly credits!) or **`gemini-4-hydrogen`** (fast/free tier) | 1M / up to 1M (long decode) | `$3 / $15` (Hydrogen: `$1.50 / $7.50`; Carbon: `$4 / $20` from Dec 1) | `$1.50 / $7.50` (`$0.75 / $3.75`) |
| **gpt** | `gpt-5.4` (Direct OpenAI) | Superseded by GPT-6.2 series (cheaper AND stronger) | **`gpt-6.2-sol`** (workhorse) or **`gpt-6.2-astra`** (flagship) | 1M+ / 128K | `$2 / $10` (Astra: `$8 / $40`) | `$1 / $5` (`$4 / $20`) |
| **grok** | `x-ai/grok-4` (OpenRouter) | 256K ctx, $3/$15, heavy reasoning burn | **`grok-4.7`** | 500K | `$2 / $6` *(2.5× cheaper output!)* | — |
| **qwen** | `qwen/qwen3.5-plus-02-15` (OpenRouter) | Feb 2026 snapshot | **`qwen3.8-max`** (or `qwen3.8-flash` at `$0.15/$0.47`) | 1M | `$2 / $6` | — |
| **deepseek** *(add)* | Local R1-70B only | Missing ultra-cheap high-quality hosted tier | **`deepseek-flash`** (DeepSeek V4.1 Flash) or **`deepseek-v4-pro`** | 1M | `$0.30 / $1.20` (`$0.15 / $0.60` off-peak) | — |
| **utility / QA** *(add)* | None (expensive frontier models used for everything) | Overpaying for speaker-map extraction / QA passes | **`claude-haiku-5-5`** (`$0.10/$0.50`) or **`gpt-6-luna`** (`$0.10/$0.50`) | 1M | `$0.10 / $0.50` | `$0.05 / $0.25` |
| **local / home-lab** | Hardcoded Ollama + `validate_dual_3090()` + 32K `num_ctx` (`glm-4.7-flash`, `deepseek-r1:70b`, `qwen3:72b`, `mixtral:8x7b`, `llama3.3:70b`) | Rejects any non-3090 GPU; 32K `num_ctx` truncates 60-min podcasts; ancient 2024–2025 local weights | **Generic OpenAI-compatible `--local-url` (`LOCAL_BASE_URL`)** pointing to `llama.cpp`, `vLLM`, or `ollama` (e.g., your `camel + donkey` rig running **DeepSeek V4.1 Flash**, **Gemma 4 31B/26B**, **Qwen3.5/3.8**, or **GLM-5** with ≥128K context) | 128K–262K+ | Free (local hardware) | — |

> **Cost tip for bulk backfills:** Transcript cleanup is an *output-heavy* workload (~15K input tokens + ~15K output tokens per 60–90 min episode). Using Anthropic/OpenAI/Google **Batch APIs** cuts post-processing spend by **50%** — e.g. a 1-hour episode drops to **~$0.18 on Opus 5.5 Batch**, **~$0.09 on Sonnet 5.5 / GPT-6.2 Sol Batch**, or **~$0.01 on DeepSeek V4.1 Flash off-peak** (vs. **~$1.35** on retired Opus 4.1!).

---

## 4. Concrete Bugs & Broken Flows Found in the Codebase

### Critical / Silently Corrupting

1. **Glossary truncated alphabetically — drops 89% of people and 68% of terms (`scripts/process_single_post_process.py:438-477`)**
   - `intermediates/ethereum_people.txt` has **277** alphabetically sorted lines; `intermediates/ethereum_technical_terms.txt` has **157** alphabetically sorted lines.
   - `build_context_summary()` slices `people[:30]` and `terms[:50]`.
   - **Impact:** Only people starting with `A–B` and terms starting with `A–E` ever reach the LLM. Vitalik Buterin, Gavin Wood, Joseph Lubin, Jeffrey Wilcke, Viktor Trón, Kieren James-Lubin, Solidity, Rollups, MetaMask, Hardhat, Foundry, Geth, Gas, PoS/PoW, and Web3 are all silently discarded!
   - Furthermore, `ethereum_people.txt` contains near-duplicates (`Adam B Levine` / `Adam B. Levine`, `Alex Van De Sande` / `Alex van de Sande`).

2. **Subtitle & video caption pipeline is completely broken (`scripts/process_single_transcribe_and_diarize.py`, `scripts/transcript_to_srt.py:346-350`, `scripts/process_video.sh:108,161`)**
   - `transcript_to_srt.py` raises `ValueError("Word-level timing JSON is required...")`, yet `process_single_transcribe_and_diarize.py` no longer writes `*_words.json` for *any* transcriber.
   - Even when `*_words.json` exists, `transcript_to_srt.py` **ignores the LLM-corrected markdown text** (`outputs/..._opus.md`) and emits raw ASR words from `*_words.json` (lines 250–265, 373–386) — one single flashing word per subtitle cue (`split_text_to_lines()` and `split_into_sentences()` are dead code!).
   - `align_words_with_corrections.py` exists to bridge corrected markdown back to word timestamps, but is never invoked by `process_video.sh` and uses `difflib.SequenceMatcher(..., autojunk=True)` (default), which ignores common words (`the`, `and`, `to`, `a`, `I`) on lists >200 tokens and crashes with `ZeroDivisionError` if `total == 0`.

3. **Destructive error cleanup deletes prior good outputs (`scripts/process_single_post_process.py:841-864`)**
   - If you re-run post-processing on an episode that already has a valid `outputs/<ep>/<ep>_<asr>_<llm>.md` and the API throws a transient error (429 rate limit, timeout, network drop), the `except` block **unlinks `output_md`**, wiping out your previously saved good transcript. Fix: write atomically to a `.tmp` file and `os.replace()` only after success.

4. **Regexes fail on transcripts ≥ 1 hour (`scripts/process_single_post_process.py:716,730,773`)**
   - `format_timestamp()` emits `H:MM:SS` once audio passes 59:59 (`1:00:00`), but `strip_ai_preamble()` matches `r'\*\*\[\d+:\d+\]\s*SPEAKER_'` and `validate_output_quality()` counts `r'\[\d+:\d+\]'`.
   - **Impact:** Every timestamp from hour 2 onward is invisible to validation (false timestamp-loss warnings, or silent truncation past 60 minutes going uncounted). Fix: `r'\[\d+:\d{2}(?::\d{2})?\]'`.

5. **Global hardcoded name-mangling regexes (`scripts/common.py:142-160`, `scripts/transcript_to_srt.py:14-61`)**
   - `CANONICAL_NAME_CORRECTION_RULES` runs unconditionally on *every* transcript (both ASR and post-processed!) and replaces:
     - `\bJames\s+Bond\b` → `"Kieren James-Lubin"` (silently corrupts any real reference to James Bond!)
     - `\bKieran\b` → `"Kieren"` (corrupts anyone actually named Kieran!)
     - `\bStrato\b` → `"STRATO"`
   - `transcript_to_srt.py` also globally maps `'samuel'` → `'Summerwill'` and `'jakob'` → `'Jacob'`.
   - These **must** live inside opt-in per-show/per-domain profile files, never global hardcoded code.

6. **`test_context_limits.py` is a ~$15–$25+ cost trap with an O(N²) CPU bug (`scripts/test_context_limits.py:75,139-157,374,385-389`)**
   - Line 374 prints `Estimated cost: ~$0.01-0.10 total`, while actually sending **1.86M input tokens per 1M-context model** (plus 510K to Opus 4.1 at $15/M = ~$7.65 for Opus alone!).
   - `generate_test_payload()` calls `tiktoken.encode(current_text)` from scratch inside a `while` loop on every ~60-token append (~16,000 re-tokenizations of growing megabyte strings to build a 1M-token payload).
   - Lines 385–389 mutate `providers` while iterating over it (`providers.remove(p)`), skipping elements after any invalid provider.

### Functional / Reliability Bugs

7. **Broken CLI flags & shell injection (`scripts/process_single.sh`, `scripts/process_single_transcribe_and_diarize.py`, `scripts/process_video.sh`, `scripts/process_all_videos.sh`)**
   - `--force` in `process_single_transcribe_and_diarize.py:249` is parsed and **never referenced** (always re-runs and overwrites existing work).
   - `process_single.sh:113` passes `--batch-size` to `process_single_transcribe_and_diarize.py`, which doesn't accept `--batch-size` (immediate `argparse` crash).
   - `.claude/commands/full-pipeline.md:31` passes `--force` to `process_single.sh`, which rejects it as unknown.
   - `process_single.sh:119` and `process_video.sh:141,165` execute commands via `eval` on interpolated filenames and `--title` strings (breaks on quotes/`$`/spaces; shell injection hazard).
   - `process_all_videos.sh:29-33,51` flattens `"$@"` into unquoted `$EXTRA_ARGS`, breaking multi-word `--title "Episode 7 - Jacob"`.
   - `extract_audio.sh:21,27` omits `-y` (hangs on existing file) and hardcodes `.mp4` stripping (`${INPUT%.mp4}` fails on `.mkv`/`.mov`/`.webm`).

8. **AssemblyAI SDK misuse (`scripts/process_single_transcribe_and_diarize.py:727-783`)**
   - `transcriber.transcribe()` already blocks until completion; the `while transcript.status not in ...: time.sleep(5)` loop never refreshes `transcript` (would hang forever if non-blocking).
   - `ord(utterance.speaker) - ord('A')` crashes with `TypeError` if >26 speakers or non-single-letter speaker IDs occur.
   - Splitting each utterance into sentences stamps every sentence with the utterance's single `start_time`, and `save_raw_transcript_from_text()` immediately merges them all back together — pointless dead work.
   - Passes unchecked `custom_vocab` (434 terms) to legacy `word_boost` without checking phrase word limits (≤6 words) or model compatibility.

9. **Local WhisperX VRAM & format bugs (`scripts/process_single_transcribe_and_diarize.py:447-573`)**
   - Hardcodes `language="en"` (fails on Spanish/Portuguese/multilingual talks).
   - Loads `pyannote/speaker-diarization-3.1` onto GPU **before** deleting the Whisper `model` from VRAM (unnecessary OOMs on 8–12 GB GPUs).
   - Only converts `.mp3` to 16 kHz mono WAV for pyannote (line 516) — `.m4a`, `.opus`, `.flac`, `.ogg`, `.webm` fail or hit decoder bugs.
   - Segments with zero diarization overlap silently default to `SPEAKER_00` instead of nearest turn or `UNKNOWN`.

10. **Broken setup scripts & doc drift (`README.md`, `scripts/install_venv.sh`, `scripts/install_packages.sh`, `.claude/commands/`)**
    - `README.md:9`, `WORKAROUNDS.md:36,252`, `requirements.txt:7`, `.claude/commands/setup.md:26`, `process_all.sh:92`, `process_video.sh:29`, `process_all_videos.sh:20` all tell users to run `./scripts/install_packages_and_venv.sh`, which **does not exist**.
    - `install_venv.sh:9` says `"Does NOT require sudo"`, yet lines 252–279 still invoke `sudo apt update && sudo apt install -y ...`.
    - Both `install_packages.sh` and `install_venv.sh` abort on anything other than Ubuntu 24.04 or macOS 14 Sonoma — locking out Arch/Omarchy, Ubuntu 26.04, Debian, Fedora, and macOS 15+.
    - `install_venv.sh:487` patches `whisperx/asr.py` at **hardcoded line 412** (`sed -i '412s/...'`) and creates `venv-nvidia/bin/activate_cuda.sh` which nothing ever sources.
    - `process_single_post_process.py:1080` runs `--mode local` with `--parallel 0` (all jobs concurrently), hammering Ollama in parallel despite `AI_PROVIDERS.md:79` claiming sequential execution.
    - `transcribe_whisperx_cloud()` leaks an unclosed file handle (`'file': open(audio_path, 'rb')`) and looks for a nonexistent `custom_terms.txt`.
    - `transcript_to_srt.py:240` splits on `_` (`filepath.stem.split('_')[0]`), breaking on filenames with underscores, and writes raw ASS color tags (`{\c&HFFF000&}`) into `.srt` files.
    - `test_ai_providers.py:336-358` doesn't actually call AssemblyAI (always passes if any non-empty string is set), and `test_ollama()` strips `:tag` (`model_name.split(':')[0]`), reporting pulled quantized models as missing.
    - `extract_people.py` & `extract_terms.py` hardcode sibling repo `../EarlyDaysOfEthereum/source/` and glob nonexistent `outputs/*_transcript_with_speakers.txt`.

---

## 5. Prompt, Output Format & Editorial Quality Improvements

Reading `scripts/process_single_post_process.py` alongside `outputs/quality_report.md` and `outputs/strato-ico-community-ama/strato-ico-community-ama_assemblyai_opus.md` highlights five high-leverage editorial upgrades:

1. **Fix contradictory paragraph rules in the prompt**:
   - Line 314 says *"All speech from one speaker before another speaks = ONE paragraph"* while line 364 says *"Each speaker turn can be multiple paragraphs"*. Result: 350-word unbroken walls of text in `strato-ico-community-ama_assemblyai_opus.md` (lines 31, 55, 71). Pick one clear rule: break speaker turns >120 words at natural topic/thought boundaries with blank lines.

2. **Introduce pluggable Domain Profiles instead of hardcoded Ethereum/STRATO prompts**:
   - Move `SYSTEM_PROMPT`, glossary (`people`, `terms`, `projects`), canonical regex corrections, and AssemblyAI `prompt`/`keyterms_prompt` into YAML profile files:
     ```text
     profiles/
       default.yaml          # Generic, domain-agnostic
       ethereum.yaml         # Early Days of Ethereum
       strato.yaml           # STRATO / BlockApps / Mercata
       rootstock.yaml        # Rootstock Labs / Bitcoin DeFi
     ```
   - Pass `--profile rootstock` (or auto-detect from episode metadata) so unrelated videos never get Ethereum prompts or `"James Bond" -> "Kieren James-Lubin"` rewrites.

3. **Add an optional Speaker Identification pass (`speakers.json`)**:
   - In `strato-ico-community-ama`, all 7 speakers explicitly introduce themselves in the first 3 minutes (`SPEAKER_01` = Art Malkov, `SPEAKER_02` = Kieren, `SPEAKER_05` = Bob Summerwill, etc.), yet the transcript remains `SPEAKER_00..SPEAKER_06` throughout because the prompt forbids naming speakers.
   - Fix: run a fast, cheap structured-output pass (e.g., `claude-haiku-5-5` or `gemini-4-hydrogen` on the first ~15 minutes + glossary) that emits `speakers.json` (`{"SPEAKER_01": {"name": "Art Malkov", "confidence": "high", "evidence": "So I'm Art Malkov..."}}`), reviewable/editable by hand, and optionally render named transcripts.

4. **Add smart turn-boundary chunking + retry/backoff + token/cost reporting**:
   - In `outputs/quality_report.md`, even Opus truncated `episode013-zsolt` (missing the last 9 minutes), and Gemini condensed 18K-word episodes down to 31–59%.
   - Even with 1M-token input windows, **output degradation & condensation scale with single-shot output length**. Splitting transcripts >8,000–10,000 words on speaker turn boundaries (with 2–3 turns of read-only overlap context for continuity) eliminates truncation, eliminates Gemini condensation, keeps output well inside every model's sweet spot, and makes local 128K models work effortlessly.
   - Add exponential backoff retries on 429/5xx/stream errors, and print actual input/output/cached tokens + USD cost per run.

5. **Make structured JSON the canonical intermediate, and render Markdown/SRT/VTT/ASS from it**:
   - Store a clean canonical schema per episode (`transcript.json`: `metadata`, `speakers`, `turns[{start, end, speaker, text, words[]}]`).
   - Post-process turn-by-turn (or chunked structured edits) while preserving exact start/end timestamps deterministically in code — **models can no longer drop or hallucinate timestamps**!
   - Render `.md`, clean `.srt` (grouped into 2-line ≤42-char readable phrases, no raw ASS tags), `.vtt` (for web players), and colored `.ass` (optional word-highlight karaoke or phrase captions) from that single source of truth.

---

## 6. Architecture, Tooling & Repo Hygiene Recommendations

1. **Decouple pipeline code from data corpus (and remove `gpu_benchmarks/`)**:
   - **Remove `gpu_benchmarks/`** (move to its own repo if still useful) — it adds 3.8 MB including a 3.6 MB compiled `vkpeak` binary, an accidental nested `gpu_benchmarks/gpu_benchmarks/` directory, and 6 `.claude/commands/gpu-*.md` commands unrelated to transcription.
   - **Decide whether `bobsummerwill/transcripts` is the *tool* or the *corpus***:
     - Best practice: keep this repo as a clean, reusable **tool** (`<2 MB`), and store finished transcripts in per-project repos (e.g., `strato-transcripts`, `early-days-of-ethereum`, `rootstock-transcripts`) or a separate `corpus/` repo.
     - If you keep transcripts in this repo, stop committing multi-megabyte `*_words.json` files (or gzip/LFS them) and prune the 9–13× redundant historical A/B variants (`_whisperx-cloud_grok.md`, `_ai_mistral_words.json`, `test_audio/`) now that `outputs/quality_report.md` already captured the findings.

2. **Replace `requirements.txt` + `install_venv.sh` + `setup_env.sh` + bash wrappers with a modern Python package (`uv` + `pyproject.toml`)**:
   - Single `pyproject.toml` managed by **`uv`** (fast, reproducible `uv.lock`, works identically on Arch/Omarchy, Ubuntu, macOS):
     - Default install (`uv sync`): lightweight cloud-only stack (`assemblyai`, `anthropic`, `google-genai`, `openai`, `pydantic`, `typer`, `rich`, `python-dotenv`, `tenacity`) — installs in ~3 seconds, zero PyTorch/CUDA pain!
     - Optional extra (`uv sync --extra local-asr`): local GPU ASR (`faster-whisper` / `nemo` / `pyannote.audio` / `sherpa-onnx`) only when actually needed.
   - Replace `source setup_env.sh` with standard `.env` (loaded automatically via `python-dotenv`).
   - Replace `process_single.sh`, `process_all.sh`, `process_video.sh`, `process_all_videos.sh`, `extract_audio.sh`, `extract_all_audio.sh` with **one unified CLI** (`transcripts` via `typer`):
     ```bash
     transcripts ingest <url-or-file>        # yt-dlp / ffmpeg -> 16kHz mono Opus/FLAC
     transcripts transcribe <audio> --asr assemblyai --profile rootstock
     transcripts polish <transcript> --llm opus --profile rootstock --identify-speakers
     transcripts caption <video> --format ass --burn
     transcripts run <url-or-file> --profile rootstock   # end-to-end
     transcripts doctor                      # real API/env/ffmpeg connectivity check
     ```
   - Transcode extracted speech audio to **16 kHz mono Opus (48 kbps)** or **FLAC** instead of 128–192 kbps stereo MP3: 3–4× smaller uploads to cloud ASR with equal or better speech fidelity.

3. **Single source of truth for model registry**:
   - Replace the 6 duplicated model tables across `process_single_post_process.py`, `test_ai_providers.py`, `test_context_limits.py`, `README.md`, `AI_PROVIDERS.md`, and `setup_env.sh.example` with one `models.toml` (or `src/transcripts/models.py` registry) that all commands and `--list-models` read dynamically.
   - Unify OpenRouter + direct provider SDKs (`anthropic`, `google-genai`, `openai`, generic OpenAI-compatible local URL) cleanly behind a small `Provider` protocol with streaming, retries, and usage/cost accounting.

4. **Add a minimal `pytest` suite & update agent docs**:
   - Zero tests currently exist. Even 15–20 fast offline unit tests (timestamp parsing/formatting including `>=1h`, preamble stripping, quality validator, chunk splitting/merging, glossary/profile loading, SRT/ASS cue grouping, CLI argument parsing) would have caught almost every bug in Section 4.
   - Refresh `.claude/commands/` and add a concise root `AGENTS.md` so Claude Code, OpenCode, and Antigravity all invoke the exact current CLI cleanly.

---

## 7. Suggested Phased Modernization Roadmap

### Phase 0 — Immediate Fixes (1–2 hours, huge payoff)
- [ ] Fix `people[:30]` / `terms[:50]` truncation and clean up duplicates in glossary loading.
- [ ] Fix `H:MM:SS` regex in `strip_ai_preamble()` and `validate_output_quality()`.
- [ ] Stop deleting existing `output_md` on API exception (atomic write via temp file).
- [ ] Upgrade hosted model IDs immediately:
  - `opus`: `claude-opus-4-1-20250805` → `claude-opus-5-5` (1M/128K, 3.75× cheaper)
  - `gemini`: direct `google-genai` → `gemini-4-neon` / `gemini-4-hydrogen`
  - `gpt`: `gpt-5.4` → `gpt-6.2-sol` (or `gpt-6.2-astra`)
  - `grok`: `x-ai/grok-4` → `x-ai/grok-4.7`
  - `qwen`: `qwen/qwen3.5-plus-02-15` → `qwen/qwen3.8-max`
  - Add `sonnet` (`claude-sonnet-5-5`) and `deepseek` (`deepseek-flash`)
- [ ] Upgrade AssemblyAI call to `speech_models=["assemblyai-stt-3-7", "universal-2"]`, `keyterms_prompt`, `language_detection=True`, save word-level JSON again, and fix the poll loop / speaker index bug.
- [ ] Move hardcoded STRATO/Ethereum name replacements (`James Bond`, `Kieran`, `Strato`, `samuel`) out of global code into an opt-in profile.

### Phase 1 — Clean Tooling & Unified CLI (half day)
- [ ] Add `pyproject.toml` + `uv.lock` (cloud-first default, optional `[local-asr]` extra); remove deprecated `google-generativeai` and Replicate `whisperx-cloud`.
- [ ] Consolidate model definitions into one `models.toml` + single `transcripts` Typer CLI (replacing 13 brittle shell scripts and broken `eval` calls).
- [ ] Replace `validate_dual_3090()` + hardcoded Ollama with generic `--local-url` OpenAI-compatible inference (works directly with your `camel + donkey` endpoint and ≥128K context).
- [ ] Add turn-boundary chunking + retry/backoff + token/cost reporting + Batch API flag (`--batch`) for 50% cheaper backfills.

### Phase 2 — Editorial & Subtitle Upgrades (1 day)
- [ ] Domain profiles (`profiles/default.yaml`, `rootstock.yaml`, `ethereum.yaml`, `strato.yaml`) driving both ASR `prompt`/`keyterms_prompt` and LLM post-processing.
- [ ] Optional speaker-identification pass (`speakers.json` with confidence + evidence quotes).
- [ ] Optional multimodal audio-grounded repair pass using Gemini 4 Hydrogen/Neon on audio directly.
- [ ] Fix subtitle generation: align corrected text cleanly (per-segment anchored alignment, `autojunk=False`), output readable 2-line phrase cues in `.srt`/`.vtt`/`.ass` (strip ASS tags from `.srt`).

### Phase 3 — Local ASR Refresh & Repo Hygiene (optional, 1 day)
- [ ] Replace WhisperX + `large-v3` + `pyannote 3.1` with a modern local backend (`Qwen3-ASR-1.7B` or `Parakeet TDT 0.6B v3` + `pyannote/speaker-diarization-community-1`, or `VibeVoice-ASR`) — retiring `WORKAROUNDS.md` and the 772-line Ubuntu-24.04-only `install_venv.sh`.
- [ ] Extract or remove `gpu_benchmarks/` (and its 3.6 MB `vkpeak` binary).
- [ ] Decide whether to split transcripts into a separate corpus repo (or prune redundant A/B outputs & huge `*_words.json` blobs).
- [ ] Add `pytest` unit tests and sync `README.md` + `.claude/commands/` + `AGENTS.md`.
