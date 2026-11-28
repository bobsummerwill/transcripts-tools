#!/usr/bin/env python3
"""
AI transcript post-processor.
Batch process transcripts with multiple AI providers.
Supports hosted models via direct provider APIs/OpenRouter and local models
served by a llama.cpp OpenAI-compatible server (llama-server).
"""

import os
import sys
import json
import time
from pathlib import Path
import argparse

# Import shared utilities
from common import (Colors, success, failure, skip, validate_api_key,
                    cleanup_gpu_memory)

# ============================================================================
# Retry Helper
# ============================================================================

def run_with_retries(fn, max_attempts=3, base_delay=5.0):
    """Run fn() with exponential backoff on transient-looking failures.

    Retries on connection errors, timeouts, rate limits (429) and 5xx server
    errors; any other exception propagates immediately.

    Returns:
        Whatever fn() returns on success.
    """
    import re as _re

    transient_patterns = _re.compile(
        r"(rate.?limit|429|too many requests|timeout|timed out|"
        r"connection (error|reset|refused)|temporarily unavailable|"
        r"server (error|overloaded)|50[023]|overloaded)",
        _re.IGNORECASE,
    )

    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            msg = str(e)
            is_transient = bool(transient_patterns.search(msg))
            if not is_transient or attempt == max_attempts:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(f"      ⚠ Transient error (attempt {attempt}/{max_attempts}), retrying in {delay:.0f}s: {msg[:120]}")
            time.sleep(delay)
    raise last_exc


# ============================================================================
# Model Configuration: Hosted + Local (llama.cpp llama-server)
# ============================================================================
# Hosted models use direct provider APIs where configured, plus OpenRouter for
# shared OpenAI-compatible routes.
#
# HOSTED MODELS:
# ┌───────────┬─────────────────────┬───────────────────────────────────┬─────────┐
# │ Processor │ Model               │ Provider Route                    │ Context │
# ├───────────┼─────────────────────┼───────────────────────────────────┼─────────┤
# │ opus      │ Claude Opus 5.5     │ Direct Anthropic API              │ 1M      │
# │ sonnet    │ Claude Sonnet 5.5   │ Direct Anthropic API              │ 1M      │
# │ gemini    │ Gemini 4 Neon       │ Direct Google Gemini API          │ 1M      │
# │ grok      │ Grok 4.7            │ OpenRouter                        │ 500K    │
# │ qwen      │ Qwen3.8 Max         │ OpenRouter                        │ 1M      │
# │ deepseek  │ DeepSeek V4.1 Flash │ OpenRouter                        │ 1M      │
# │ gpt       │ GPT-6.2 Sol         │ Direct OpenAI API                 │ 1M+     │
# └───────────┴─────────────────────┴───────────────────────────────────┴─────────┘
#
# LOCAL MODELS (llama.cpp llama-server, OpenAI-compatible, fit on 48GB):
# ┌────────────────┬─────────────────────┬──────────────────────────────┐
# │ Processor      │ Model               │ llama.cpp model ID           │
# ├────────────────┼─────────────────────┼──────────────────────────────┤
# │ deepseek-local │ DeepSeek V4.1 Flash │ deepseek-v4.1-flash          │
# │ glm            │ GLM-4.7-Flash       │ glm-4.7-flash                │
# │ qwen-local     │ Qwen3 72B            │ qwen3-72b                    │
# │ mistral-local  │ Mixtral 8x7B         │ mixtral-8x7b                 │
# │ llama-local    │ Llama 3.3 70B        │ llama-3.3-70b                │
# └────────────────┴─────────────────────┴──────────────────────────────┘
# Point LOCAL_BASE_URL at your llama-server (e.g. http://100.103.20.81:8080/v1).
#
# See AI_PROVIDERS.md for full documentation.
# ============================================================================

# OpenRouter-routed models (single OPENROUTER_API_KEY).
# Gemini goes direct via the google-genai SDK instead (see GOOGLE_DIRECT_CONFIG).
OPENROUTER_MODELS = {
    'grok': 'x-ai/grok-4.7',            # Grok 4.7 - 500K context, $2/$6
    'qwen': 'qwen/qwen3.8-max',          # Qwen3.8 Max - 1M context, $2/$6
    'deepseek': 'deepseek/deepseek-flash',  # DeepSeek V4.1 Flash - 1M context, $0.30/$1.20
}

# Max output tokens per model (some models need higher limits)
OPENROUTER_MAX_TOKENS = {
    'grok': 32768,      # Grok uses internal reasoning, needs more tokens
    'qwen': 64000,      # Qwen3.8 Max supports large output
    'deepseek': 64000,  # DeepSeek V4.1 Flash supports large output
    'default': 8192,    # Default for others
}

# Local model mapping (llama.cpp llama-server model IDs).
# The server must be started with these models loaded (e.g. your
# camel + donkey rig serving deepseek-v4.1-flash). Point local mode
# at the server with LOCAL_BASE_URL (default: your home-lab endpoint).
LOCAL_BASE_URL = os.environ.get('LOCAL_BASE_URL', 'http://100.103.20.81:8080/v1')

LOCAL_MODELS = {
    'deepseek-local': 'deepseek-v4.1-flash',  # DeepSeek V4.1 Flash (home lab)
    'glm': 'glm-4.7-flash',                    # GLM-4.7-Flash
    'qwen-local': 'qwen3-72b',                  # Qwen3 72B dense
    'mistral-local': 'mixtral-8x7b',            # Mixtral 8x7B MoE
    'llama-local': 'llama-3.3-70b',            # Llama 3.3 70B
}

LOCAL_MAX_OUTPUT_TOKENS = int(os.environ.get('LOCAL_MAX_OUTPUT_TOKENS', '65536'))

# Models that require hosted APIs (no local option for 48GB)
HOSTED_ONLY_MODELS = {
    'opus', 'sonnet', 'gemini', 'grok', 'qwen', 'deepseek', 'gpt',
}

# Direct API endpoints (bypass OpenRouter for specific providers)
# Use when you have a direct API key - better reliability than OpenRouter for new models
DIRECT_API_CONFIG = {
    'gpt': {
        'env_var': 'OPENAI_API_KEY',
        'base_url': 'https://api.openai.com/v1',
        'model_id': os.environ.get('OPENAI_MODEL', 'gpt-6.2-sol'),
        'max_output_tokens': 128000,
        'token_param': 'max_completion_tokens',
    },
}

# Direct Anthropic config for Opus. This uses Anthropic's native Messages API,
# not the OpenAI-compatible client used by OpenRouter/OpenAI.
ANTHROPIC_DIRECT_CONFIG = {
    'opus': {
        'env_var': 'ANTHROPIC_API_KEY',
        'model_id': os.environ.get('ANTHROPIC_MODEL', 'claude-opus-5-5'),
        'max_output_tokens': int(os.environ.get('ANTHROPIC_MAX_TOKENS', '128000')),
    },
    'sonnet': {
        'env_var': 'ANTHROPIC_API_KEY',
        'model_id': os.environ.get('ANTHROPIC_SONNET_MODEL', 'claude-sonnet-5-5'),
        'max_output_tokens': int(os.environ.get('ANTHROPIC_MAX_TOKENS', '128000')),
    },
}

# Direct Google Gemini config via the google-genai SDK (GEMINI_API_KEY).
# Preferred over OpenRouter: no middleman, paid-tier model access
# (gemini-4-neon / gemini-4-hydrogen), and your Google AI subscription
# monthly API credits apply.
GOOGLE_DIRECT_CONFIG = {
    'gemini': {
        'env_var': 'GEMINI_API_KEY',
        'model_id': os.environ.get('GEMINI_MODEL', 'gemini-4-neon'),
        'max_output_tokens': int(os.environ.get('GEMINI_MAX_TOKENS', '65536')),
    },
}

PROCESSOR_ALIASES = {
    'gpt54': 'gpt',
    'gpt-5.4': 'gpt',
    'gpt5.4': 'gpt',
    'gpt62': 'gpt',
    'gpt-6.2': 'gpt',
    'gpt6.2': 'gpt',
}


# ============================================================================
# GPU Validation for Local Mode
# ============================================================================

def validate_local_server():
    """Validate the llama.cpp server that local mode targets.

    Local mode is served by a llama.cpp llama-server running on any
    CUDA/Apple/AMD/CPU machine (or a remote rig). This client only needs
    to reach its OpenAI-compatible endpoint, so here we verify
    reachability and that at least one configured model is loaded.
    """
    import urllib.request
    import urllib.error

    try:
        req = urllib.request.Request(LOCAL_BASE_URL.rstrip('/') + "/models", method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            import json as _json
            served = [m.get("id") for m in _json.load(resp).get("data", [])]
    except urllib.error.URLError as e:
        print(f"ERROR: llama.cpp server not reachable at {LOCAL_BASE_URL}: {e.reason}")
        print("Your llama-server host may be down; make sure it is up,")
        print("or point LOCAL_BASE_URL at the right host.")
        sys.exit(1)

    if not served:
        print(f"ERROR: llama.cpp server at {LOCAL_BASE_URL} has no models loaded.")
        sys.exit(1)

    print(f"✅ llama.cpp server OK at {LOCAL_BASE_URL}")
    print(f"   Served models: {', '.join(served)}")





# ============================================================================
# Utility Functions
# ============================================================================


def extract_transcriber_from_filename(filepath):
    """Parse transcriber name from intermediate filename."""
    filename = Path(filepath).stem

    # CHECK LONGER NAMES FIRST to avoid substring matching issues
    # (whisperx-cloud must be checked before whisperx)
    for service in ['whisperx-cloud', 'assemblyai', 'whisperx']:
        if f'_{service}' in filename:
            basename = filename.replace(f'_{service}', '')
            return basename, service

    return filename, "whisperx"


def save_processed_files(output_dir, basename, transcriber, processor, content, input_content=None):
    """Save txt (clean) and md (with timestamps).

    Input format from AI: **[MM:SS] SPEAKER_XX:** paragraph text
    Output MD: Same as input (preserved)
    Output TXT: SPEAKER_XX: paragraph text (no timestamps, no markdown)

    Args:
        output_dir: Output directory
        basename: Episode base name
        transcriber: Transcriber name (whisperx, assemblyai, etc.)
        processor: Processor name (opus, glm, etc.)
        content: AI-generated content
        input_content: Original input (used to fix GLM format issues)
    """
    import re

    # Create episode-specific subdirectory
    episode_dir = Path(output_dir) / basename
    episode_dir.mkdir(parents=True, exist_ok=True)

    md_path = episode_dir / f"{basename}_{transcriber}_{processor}.md"

    # Clean up content (remove trailing whitespace)
    content_lines = [line.rstrip() for line in content.split('\n')]
    content_clean = '\n'.join(content_lines)

    # Atomic write: write to a temp file in the same directory, then replace.
    # A crash or failure mid-write can never destroy an existing good output.
    tmp_path = md_path.with_suffix(md_path.suffix + '.tmp')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        f.write(content_clean)
    os.replace(tmp_path, md_path)

    return md_path


# ============================================================================
# Shared instruction template for all AI providers
# ============================================================================
SYSTEM_PROMPT = "You are an expert transcript editor."

INSTRUCTION_TEMPLATE = """You are an expert transcript editor.

========================================================================
CRITICAL: OUTPUT ONLY THE TRANSCRIPT - NO THINKING/REASONING/ANALYSIS
========================================================================
If you are a reasoning model:
- Do NOT output your chain-of-thought
- Do NOT output any analysis, planning, or step-by-step thinking
- Do NOT output numbered lists of what you will do
- Do NOT output any text that is not the final transcript
- Your ENTIRE response must be ONLY the cleaned transcript

MANDATORY FORMAT - EVERY speaker turn MUST look EXACTLY like this:
**[00:01] SPEAKER_XX:** Text here...

Your output MUST:
1. Start with **[ (asterisk asterisk open-bracket)
2. Have timestamp in MM:SS or H:MM:SS format inside brackets, exactly as in the input
3. Have SPEAKER_XX after the bracket
4. Have colon and closing asterisks: :**
5. Then the spoken text

WRONG FORMAT (do NOT use):
- SPEAKER_XX: Text...  (missing timestamp and bold)
- [00:01] SPEAKER_XX: Text...  (missing asterisks)
- **SPEAKER_XX:** Text...  (missing timestamp)

If your output starts with ANYTHING other than **[ you have FAILED.
========================================================================

Raw Transcript (from speech recognition):
{transcript}

PRIMARY OBJECTIVE: Create a clean, readable transcript that preserves ALL dialogue and content.

CRITICAL OUTPUT RULES - READ FIRST

**DO NOT** add any preamble, introduction, or meta-commentary. Examples of what NOT to write:
- "Here is the cleaned transcript..."
- "Below is Part 1 of the transcript..."
- "I have processed the transcript following the guidelines..."
- Any analysis, reasoning, or explanation of your changes
- Numbered steps or planning
- Chain-of-thought or thinking process

**START IMMEDIATELY** with the first speaker label: **[MM:SS] SPEAKER_XX:** followed by their speech.
Your output should contain ONLY the formatted transcript, nothing else.

CRITICAL CONTENT PRESERVATION RULES

1. **PRESERVE COMPLETE CONTENT** - Do NOT summarize, condense, or skip any dialogue
   - Every discussion point must be retained
   - Every technical explanation must be preserved
   - Every example and anecdote must remain

2. **OUTPUT LENGTH REQUIREMENT** - Your output should be approximately the SAME length as the input
   - If input has ~15,000 words, output should have ~13,000-17,000 words (90-110%)
   - Significantly shorter output means you've removed too much content
   - This is non-negotiable - check your word count before finalizing

3. **TIMESTAMPS** - Handle based on what's in the input:
   - IF the input HAS timestamps [MM:SS] or [H:MM:SS]: PRESERVE them EXACTLY as they appear
     - Do NOT modify, recalculate, or regenerate timestamps
     - If input has [00:32], output must have [00:32]
     - If input has [1:02:34], output must have [1:02:34]
     - Only ONE timestamp per speaker paragraph (at the beginning)
   - IF the input has NO timestamps: Do NOT add any timestamps
     - Just output: **SPEAKER_XX:** followed by text
     - Do NOT generate fake timestamps

4. **PARAGRAPHS**
   - Merge consecutive speech from one speaker into a single speaker turn
   - The timestamp is the START time of that speaker's turn
   - Within a long turn, break into multiple paragraphs at natural topic boundaries
   - Separate paragraphs with blank lines; do not repeat the speaker label

WHAT TO FIX (Corrections Only)

* Technical term, product, and project name spellings and capitalization
  Examples: "etherium" -> "Ethereum", "nfts" -> "NFTs", "bit coin" -> "Bitcoin"
  Only fix spellings you are confident about from the conversation's own context.

* Proper names - correct obvious mis-transcriptions using the conversation's context
  - If a name is introduced in the recording ("I'm X"), spell it consistently
  - If uncertain, keep the raw text rather than guessing

* Punctuation and sentence structure for readability
  Examples: Add periods, commas, capitalize sentences

WHAT TO REMOVE (Cleanup Only - Be Selective)

* Excessive filler words (when they impede readability)
  Remove: "um", "uh", "you know", "like" (when used excessively)
  Keep: Natural conversation flow - don't over-sanitize

* False starts and stammering
  Example: "I was- I mean I was going to say..." -> "I was going to say..."

* Obvious repetitions
  Example: "the the contract" -> "the contract"

WHAT TO PRESERVE (Critical - Never Remove)

* ALL substantive dialogue and discussion points
* ALL technical explanations, code examples, and demonstrations
* ALL speaker labels (SPEAKER_01, SPEAKER_02, etc. - do not add actual names)
* Timestamps (one per speaker paragraph)
* Natural conversation flow and authentic speaking patterns
* Context and background information
* Questions and answers
* Reactions and commentary

CORRECT FORMAT EXAMPLE:
```
**[00:01] SPEAKER_00:** So, hello.

**[00:02] SPEAKER_01:** Hello.

**[00:03] SPEAKER_00:** So, yes, welcome back. We are recording here today and I have a lot of questions for you.

We first met a couple of years ago at a conference, and that was a really memorable week.

**[00:38] SPEAKER_01:** Oh, yeah, thank you for the intro and good question.
```

INCORRECT FORMAT TO AVOID:
```
**SPEAKER_01:**
[00:01] First line here.
[00:05] Second line here.
```
This is WRONG - do not put speaker and timestamp on separate lines, and do NOT have multiple timestamps per speaker turn.

VALIDATION CHECKLIST (Before Submitting)

1. Count words in input transcript
2. Count words in your output
3. Verify output is 90-110% of input length
4. Verify format: **[MM:SS] SPEAKER_XX:** followed by their speech (can be multiple paragraphs)
5. Verify ONE timestamp per speaker turn (at the start of their first paragraph)
6. Verify no major discussion points were removed
7. Verify paragraphs are separated by blank lines

If your output is significantly shorter than input, you have removed too much content.
Go back and restore the missing dialogue.

Output the corrected transcript in the exact format specified above."""

def build_prompt(transcript):
    """Build complete prompt from template."""
    return INSTRUCTION_TEMPLATE.format(transcript=transcript)


def _text_len(value):
    """Length of a streamed text field, tolerating str/None/list shapes."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        return sum(len(v) for v in value if isinstance(v, str))
    return 0


def _raise_if_empty_stream(result, api_label, reasoning_chars=0,
                           finish_reason=None, thoughts_tokens=0):
    """Fail loudly when a stream produced no content but the model did work.

    Reasoning models that write only to reasoning_content (or that spend their
    whole budget thinking) otherwise look like a silent empty result. See
    issue #3.
    """
    if result:
        return

    hints = []
    if reasoning_chars:
        hints.append(
            f"the model wrote {reasoning_chars} chars to reasoning_content "
            "(thinking is deliberately not saved to transcripts)"
        )
    if thoughts_tokens:
        hints.append(f"the model spent {thoughts_tokens} tokens thinking and emitted no answer")
    if finish_reason:
        hints.append(f"finish_reason={finish_reason!r}")
    detail = "; ".join(hints) if hints else "the stream carried no text at all"

    raise RuntimeError(
        f"{api_label} returned empty content — {detail}. "
        "If this is a reasoning model, use the non-reasoning variant (see issue #3)."
    )


def process_with_local_model(transcript, processor):
    """Process transcript using a local llama.cpp server via its
    OpenAI-compatible API (llama-server), with streaming.

    Args:
        transcript: The raw transcript text to process
        processor: Processor name from LOCAL_MODELS

    Returns:
        Processed transcript text
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package not installed. Install with: pip install openai")

    model_name = LOCAL_MODELS.get(processor)
    if not model_name:
        raise ValueError(f"Processor '{processor}' not available locally.")

    client = OpenAI(base_url=LOCAL_BASE_URL, api_key="no-key-required")
    prompt = build_prompt(transcript)

    print(f"      Processing locally with {model_name} @ {LOCAL_BASE_URL}: ", end='', flush=True)

    result = ""
    chunk_count = 0

    stream = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        max_tokens=LOCAL_MAX_OUTPUT_TOKENS,
        stream=True,
    )

    reasoning_chars = 0
    finish_reason = None

    for chunk in stream:
        if chunk.choices:
            choice = chunk.choices[0]
            delta = choice.delta
            # Only capture content, NOT reasoning_content (chain-of-thought
            # which pollutes transcripts; llama.cpp exposes it separately).
            # It is counted so an empty answer can be explained.
            reasoning_chars += _text_len(getattr(delta, "reasoning_content", None))
            text = getattr(delta, "content", None)
            if text:
                result += text
                chunk_count += 1
                if chunk_count % 100 == 0:
                    print(".", end='', flush=True)
            finish_reason = choice.finish_reason or finish_reason

    print(" ✓")
    _raise_if_empty_stream(result, f"local model '{model_name}'",
                           reasoning_chars, finish_reason)
    return result


def process_with_openrouter(transcript, api_key, processor):
    """Process transcript using any model via OpenRouter with streaming.

    OpenRouter provides unified access to all major AI models with a single API key.
    See OPENROUTER_MODELS for the mapping of processor names to model IDs.

    Args:
        transcript: The raw transcript text to process
        api_key: OpenRouter API key
        processor: Processor name (grok, qwen, deepseek)

    Returns:
        Processed transcript text
    """
    if processor in ANTHROPIC_DIRECT_CONFIG:
        raise ValueError(f"{processor} uses the direct Anthropic API only; set ANTHROPIC_API_KEY")
    if processor in GOOGLE_DIRECT_CONFIG:
        raise ValueError(f"{processor} uses the direct Google Gemini API only; set GEMINI_API_KEY")

    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package not installed. Install with: pip install openai")

    # Get model ID for this processor
    model_id = OPENROUTER_MODELS.get(processor)
    if not model_id:
        raise ValueError(f"Unknown processor: {processor}")

    # Get max tokens for this model
    max_tokens = OPENROUTER_MAX_TOKENS.get(processor, OPENROUTER_MAX_TOKENS['default'])

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )
    prompt = build_prompt(transcript)

    print(f"      Processing: ", end='', flush=True)

    result = ""
    chunk_count = 0

    # OpenRouter uses standard OpenAI-compatible API
    stream = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        max_tokens=max_tokens,
        stream=True,
        # OpenRouter-specific headers can be passed via extra_headers if needed
        extra_headers={
            "HTTP-Referer": "https://github.com/bobsummerwill/transcripts-tools",
            "X-Title": "transcripts-tools"
        }
    )

    reasoning_chars = 0
    finish_reason = None

    for chunk in stream:
        if chunk.choices:
            choice = chunk.choices[0]
            delta = choice.delta
            # Only capture content, NOT reasoning (reasoning models output thinking which pollutes transcripts)
            reasoning_chars += _text_len(getattr(delta, "reasoning_content", None)) \
                + _text_len(getattr(delta, "reasoning", None))
            text = delta.content
            if text:
                result += text
                chunk_count += 1
                if chunk_count % 100 == 0:
                    print(".", end='', flush=True)
            finish_reason = choice.finish_reason or finish_reason

    print(" ✓")
    _raise_if_empty_stream(result, f"OpenRouter model '{model_id}'",
                           reasoning_chars, finish_reason)
    return result


def process_with_direct_api(transcript, api_key, processor):
    """Process transcript using direct provider API (bypasses OpenRouter).

    Some providers work better with direct API access,
    especially for newly released models that may not be fully integrated
    with OpenRouter yet.

    Args:
        transcript: The raw transcript text to process
        api_key: Direct API key for the provider
        processor: Processor name

    Returns:
        Processed transcript text
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package not installed. Install with: pip install openai")

    config = DIRECT_API_CONFIG.get(processor)
    if not config:
        raise ValueError(f"No direct API config for processor: {processor}")

    client = OpenAI(
        api_key=api_key,
        base_url=config['base_url']
    )
    prompt = build_prompt(transcript)

    print(f"      Processing (direct API): ", end='', flush=True)

    result = ""
    chunk_count = 0

    request_kwargs = {
        'model': config['model_id'],
        'messages': [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        'stream': True,
    }
    token_param = config.get('token_param', 'max_tokens')
    request_kwargs[token_param] = config['max_output_tokens']

    stream = client.chat.completions.create(**request_kwargs)

    reasoning_chars = 0
    finish_reason = None

    for chunk in stream:
        if chunk.choices:
            choice = chunk.choices[0]
            delta = choice.delta
            # Only capture content, NOT reasoning_content (that's chain-of-thought which pollutes transcripts)
            reasoning_chars += _text_len(getattr(delta, "reasoning_content", None)) \
                + _text_len(getattr(delta, "reasoning", None))
            text = delta.content
            if text:
                result += text
                chunk_count += 1
                if chunk_count % 100 == 0:
                    print(".", end='', flush=True)
            finish_reason = choice.finish_reason or finish_reason

    print(" ✓")
    _raise_if_empty_stream(result, f"{config['model_id']} (direct API)",
                           reasoning_chars, finish_reason)
    return result

def process_with_anthropic_direct(transcript, api_key, processor):
    """Process transcript using Anthropic's native Messages API."""
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("anthropic package not installed. Install with: pip install anthropic")

    config = ANTHROPIC_DIRECT_CONFIG.get(processor)
    if not config:
        raise ValueError(f"No Anthropic direct API config for processor: {processor}")

    client = Anthropic(api_key=api_key)
    prompt = build_prompt(transcript)

    print(f"      Processing (direct Anthropic API): ", end='', flush=True)

    result = ""
    chunk_count = 0

    with client.messages.stream(
        model=config['model_id'],
        max_tokens=config['max_output_tokens'],
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": prompt}
        ],
    ) as stream:
        for text in stream.text_stream:
            if text:
                result += text
                chunk_count += 1
                if chunk_count % 100 == 0:
                    print(".", end='', flush=True)

    print(" ✓")
    _raise_if_empty_stream(result, f"Anthropic model '{config['model_id']}'")
    return result


def process_with_google_direct(transcript, api_key, processor):
    """Process transcript using the direct Google Gemini API via google-genai streaming."""
    config = GOOGLE_DIRECT_CONFIG.get(processor)
    if not config:
        raise ValueError(f"No Google direct API config for processor: {processor}")

    try:
        from google import genai
    except ImportError:
        raise ImportError("google-genai package not installed. Install with: pip install google-genai")

    client = genai.Client(api_key=api_key)
    prompt = build_prompt(transcript)

    print(f"      Processing (direct Google Gemini API): ", end='', flush=True)

    result = ""
    chunk_count = 0

    stream = client.models.generate_content_stream(
        model=config['model_id'],
        contents=[
            {"role": "user", "parts": [{"text": prompt}]},
        ],
        config={
            "system_instruction": SYSTEM_PROMPT,
            "max_output_tokens": config['max_output_tokens'],
        },
    )

    thoughts_tokens = 0

    for chunk in stream:
        usage = getattr(chunk, "usage_metadata", None)
        if usage is not None:
            thoughts_tokens = (getattr(usage, "thoughts_token_count", None)
                               or thoughts_tokens)
        candidates = getattr(chunk, "candidates", None)
        if not candidates:
            continue
        parts = getattr(candidates[0].content, "parts", None) if getattr(candidates[0], "content", None) else None
        if not parts:
            continue
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                result += text
                chunk_count += 1
                if chunk_count % 100 == 0:
                    print(".", end='', flush=True)

    print(" ✓")
    _raise_if_empty_stream(result, f"Gemini model '{config['model_id']}'",
                           thoughts_tokens=thoughts_tokens)
    return result


def strip_ai_preamble(text):
    """Strip any thinking/preamble from AI output, keeping only the transcript.

    Many AI models (especially reasoning models like GPT-5, Gemini, Kimi) output
    their chain-of-thought before the actual transcript. This function finds
    the first proper transcript marker (**[) and removes everything before it.

    Args:
        text: Raw AI output that may contain preamble

    Returns:
        Cleaned transcript starting with **[MM:SS] SPEAKER_XX:**
    """
    import re

    # Look for the first proper transcript line: **[MM:SS] SPEAKER_
    # This pattern matches: **[00:00] SPEAKER_00:**
    match = re.search(r'\*\*\[\d+:\d{2}(?::\d{2})?\]\s*SPEAKER_', text)

    if match:
        # Found a proper transcript start - strip everything before it
        cleaned = text[match.start():]
        stripped_chars = match.start()
        if stripped_chars > 0:
            # Log how much was stripped (useful for debugging)
            stripped_preview = text[:min(100, stripped_chars)].replace('\n', ' ')
            print(f"      [Stripped {stripped_chars} chars of preamble: \"{stripped_preview}...\"]")
        return cleaned

    # No proper transcript marker found - try alternative patterns
    # Some models might use [MM:SS] SPEAKER_ without the bold
    match = re.search(r'\[\d+:\d{2}(?::\d{2})?\]\s*SPEAKER_', text)
    if match:
        cleaned = text[match.start():]
        stripped_chars = match.start()
        if stripped_chars > 0:
            print(f"      [Stripped {stripped_chars} chars of preamble (no bold)]")
        return cleaned

    # Last resort: look for SPEAKER_ at start of line
    match = re.search(r'^SPEAKER_', text, re.MULTILINE)
    if match:
        cleaned = text[match.start():]
        stripped_chars = match.start()
        if stripped_chars > 0:
            print(f"      [Stripped {stripped_chars} chars of preamble (no timestamp)]")
        return cleaned

    # Couldn't find any transcript markers - return as-is (validation will catch this)
    return text


def estimate_tokens(text):
    """Estimate tokens (words × 1.3)."""
    return int(len(text.split()) * 1.3)

HALLUCINATION_MIN_WORDS = 300


def detect_hallucination(text):
    """Flag whisper-style hallucination patterns; returns a list of issues.

    Whisper failure modes (upstream issue #68) survive a text-only cleanup pass
    as punctuation walls ("!!!!!!!!!!!!"), phrase loops (the same four words
    emitted dozens of times) or near-zero lexical diversity.

    Real speech repeats short interjections ("yeah", "right") constantly, so the
    thresholds are set to ignore normal conversation and only catch loops.
    """
    import re
    from collections import Counter

    issues = []
    tokens = re.findall(r"[a-z']+", text.lower())
    if len(tokens) < HALLUCINATION_MIN_WORDS:
        return issues

    # 1. Punctuation walls (aggregated: a loop produces hundreds of them)
    walls = [match.group(0) for match in re.finditer(r'([!?.,])\1{9,}', text)]
    if walls:
        longest = max(walls, key=len)
        issues.append(
            f"punctuation wall: {len(walls)} run(s) of 10+ repeated marks "
            f"(longest {len(longest)}x '{longest[0]}')")
    bursts = len(re.findall(r'[!?]{3,}', text))
    if bursts >= 5:
        issues.append(f"{bursts} exclamation/question bursts of 3+ characters")

    # 2. Looped 4-word phrases
    shingles = Counter(
        tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)
    )
    if shingles:
        shingle, count = shingles.most_common(1)[0]
        total = sum(shingles.values())
        if count >= 15 and count / total >= 0.01:
            issues.append(
                f"phrase loop: \"{' '.join(shingle)}\" repeated {count}x "
                f"({count / total * 100:.1f}% of all 4-word sequences)")

    # 3. Duplicated turns (after stripping timestamps and speaker labels)
    turn_prefix = re.compile(r'^\s*\*\*\[?\d[\d:]*\]?\s*SPEAKER_\d+:\*\*\s*')
    bodies = [' '.join(turn_prefix.sub('', line).lower().split())
              for line in text.splitlines()]
    bodies = [body for body in bodies if len(body.split()) >= 3]
    if len(bodies) >= 20:
        counts = Counter(bodies)
        duplicated = sum(n for n in counts.values() if n > 1)
        share = duplicated / len(bodies)
        if share > 0.5:
            top, count = counts.most_common(1)[0]
            issues.append(
                f"repetitive output: {share * 100:.0f}% of turns are duplicates "
                f"(most common repeated {count}x: \"{top[:60]}\")")

    # 4. Lexical diversity. Real speech bottoms out around 0.10 for very long
    # episodes (18k+ tokens of filler-heavy discussion), so 0.08 catches loops
    # without flagging genuine long transcripts.
    if len(tokens) >= 500:
        diversity = len(set(tokens)) / len(tokens)
        if diversity < 0.08:
            issues.append(
                f"low lexical diversity: only {diversity * 100:.1f}% of words are unique")

    return issues


def validate_output_quality(input_text, output_text, provider):
    """Validate output quality before saving."""
    import re
    
    issues = []
    
    # Check 1: Word count ratio (should be 85-115% of input)
    input_words = len(input_text.split())
    output_words = len(output_text.split())
    
    if input_words > 0:
        ratio = output_words / input_words
        if ratio < 0.85:
            issues.append(f"Content loss: only {ratio*100:.0f}% of original length ({output_words}/{input_words} words)")
        elif ratio > 1.15:
            issues.append(f"Content expansion: {ratio*100:.0f}% of original length ({output_words}/{input_words} words)")
    
    # Check 2: Timestamp preservation
    input_timestamps = len(re.findall(r'\[\d+:\d{2}(?::\d{2})?\]', input_text))
    output_timestamps = len(re.findall(r'\[\d+:\d{2}(?::\d{2})?\]', output_text))
    
    if input_timestamps > 0:
        ts_ratio = output_timestamps / input_timestamps
        if ts_ratio < 0.95:
            lost = input_timestamps - output_timestamps
            issues.append(f"Lost {lost} timestamps ({ts_ratio*100:.0f}% preserved)")
        elif ts_ratio > 1.05:
            added = output_timestamps - input_timestamps
            issues.append(f"Added {added} timestamps ({ts_ratio*100:.0f}% of original) - likely regenerated or over-segmented")
    
    # Check 3: Minimum output length (prevent empty/truncated outputs)
    if output_words < 100:
        issues.append(f"Output too short: only {output_words} words")
    
    # Check 4: Speaker label preservation
    input_speakers = len(re.findall(r'SPEAKER_\d+', input_text))
    output_speakers = len(re.findall(r'SPEAKER_\d+', output_text))
    
    if input_speakers > 0 and output_speakers == 0:
        issues.append("All speaker labels removed")

    # Check 5: hallucination signatures (fatal when unambiguous)
    hallucination = detect_hallucination(output_text)
    issues.extend(hallucination)
    severe = bool(hallucination) and (
        any(issue.startswith("punctuation wall") for issue in hallucination)
        or len(hallucination) >= 2
    )

    return len(issues) == 0, issues, severe

def process_single_combination(transcript_path, provider, api_keys, mode='hosted',
                            save_hallucinated=False):
    """Process single transcript with single provider.

    Args:
        transcript_path: Path to transcript file
        provider: Processor name (opus, gemini, glm, etc.)
        api_keys: Dict with optional 'openrouter' and 'direct' keys for hosted mode
        mode: 'hosted' (direct APIs/OpenRouter) or 'local' (llama.cpp llama-server)
    """
    start_time = time.time()

    # Load transcript
    with open(transcript_path, 'r', encoding='utf-8') as f:
        transcript = f.read()

    basename, transcriber = extract_transcriber_from_filename(transcript_path)
    # Note: outputs are stored under outputs/<basename>/...
    output_md = Path("outputs") / basename / f"{basename}_{transcriber}_{provider}.md"

    # Process with local model, direct API, or OpenRouter based on mode and available keys
    corrected = None

    try:
        if mode == 'local':
            corrected = process_with_local_model(transcript, provider)
        elif provider in api_keys.get('anthropic', {}):
            corrected = run_with_retries(
                lambda: process_with_anthropic_direct(transcript, api_keys['anthropic'][provider], provider))
        elif provider in api_keys.get('google', {}):
            corrected = run_with_retries(
                lambda: process_with_google_direct(transcript, api_keys['google'][provider], provider))
        elif provider in api_keys.get('direct', {}):
            # Use direct API if available (better for newly released models)
            corrected = run_with_retries(
                lambda: process_with_direct_api(transcript, api_keys['direct'][provider], provider))
        else:
            corrected = run_with_retries(
                lambda: process_with_openrouter(transcript, api_keys['openrouter'], provider))

        # Strip any thinking/preamble from the output (reasoning models often include this)
        if corrected:
            corrected = strip_ai_preamble(corrected)
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"      {failure(f'Processing failed ({elapsed:.1f}s): {e}')}")
        # The existing output file (if any) is left untouched: failures never
        # destroy previously completed work.
        return None, elapsed
    
    if not corrected:
        elapsed = time.time() - start_time
        print(f"      {failure(f'Processing failed ({elapsed:.1f}s): No output generated')}")
        return None, elapsed
    
    # Validate output quality
    valid, issues, severe = validate_output_quality(transcript, corrected, provider)

    if severe and not save_hallucinated:
        print(f"      ✗ Rejected: hallucination signature in the cleaned output")
        for issue in issues:
            print(f"        • {issue}")
        print("      → Not saved (existing output untouched). Re-run, or pass "
              "--save-hallucinated to keep it.")
        elapsed = time.time() - start_time
        return None, elapsed

    if not valid:
        print(f"      ⚠ Quality validation failed:")
        for issue in issues:
            print(f"        • {issue}")
        print(f"      → Saving output with quality warning")
    else:
        print(f"      ✓ Quality validation passed")
    
    # Save using utility function (basename/transcriber already extracted above)
    # Pass input transcript so GLM format can be fixed if needed
    output_path = save_processed_files(
        "outputs",
        basename,
        transcriber,
        provider,
        corrected,
        input_content=transcript
    )
    
    elapsed = time.time() - start_time
    
    if valid:
        print(f"      ✓ Saved: {output_path} ({elapsed:.1f}s)")
    else:
        print(f"      ⚠ Saved: {output_path} ({elapsed:.1f}s) - REVIEW RECOMMENDED")
    
    return output_path, elapsed

def main():
    parser = argparse.ArgumentParser(
        description="Post-process transcripts with multiple AI providers",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("transcripts", nargs='+', help="Transcript file path(s)")
    parser.add_argument("--processors", required=True,
                       help="Comma-separated processors. Hosted: opus,sonnet,gemini,grok,qwen,deepseek,gpt. Local-only: glm,deepseek-local,qwen-local,mistral-local,llama-local")
    parser.add_argument("--mode", choices=['hosted', 'local'], default='hosted',
                       help="Run models via hosted APIs (OpenRouter/direct, default) or a local llama.cpp server (local)")
    parser.add_argument("--parallel", type=int, default=0, metavar='N',
                       help="Number of parallel workers (default: 0 = all jobs in parallel). Use 1 for sequential.")
    parser.add_argument("--save-hallucinated", action='store_true',
                       help="Keep output even when the hallucination guard fires (default: reject and report)")

    args = parser.parse_args()

    # Parse processors
    processors = [PROCESSOR_ALIASES.get(p.strip(), p.strip()) for p in args.processors.split(',')]
    # All valid processor names (hosted + local-only)
    valid_processors = {
        # Hosted (direct Anthropic / direct Google / OpenRouter + direct API)
        'opus', 'sonnet', 'gemini', 'grok', 'qwen', 'deepseek', 'gpt',
        # Local-only (llama.cpp llama-server)
        'glm', 'deepseek-local', 'qwen-local', 'mistral-local', 'llama-local',
    }

    for proc in processors:
        if proc not in valid_processors:
            print(f"Error: Unknown processor '{proc}'")
            print(f"Valid options: {', '.join(sorted(valid_processors))}")
            sys.exit(1)

    api_keys = {}

    # Handle local vs hosted mode
    if args.mode == 'local':
        print("\n" + "="*70)
        print("LOCAL MODE - Running models via llama.cpp server")
        print("="*70)

        # Validate the llama.cpp server (the home-lab rig does the GPU work)
        validate_local_server()

        # Validate all requested processors support local mode
        unsupported = [p for p in processors if p not in LOCAL_MODELS]
        if unsupported:
            print(f"\nERROR: Processor(s) not available locally: {', '.join(unsupported)}")
            print(f"\nAvailable local models (llama.cpp server):")
            for name in sorted(LOCAL_MODELS):
                print(f"  {name:<15} → {LOCAL_MODELS[name]}")
            print(f"\nUse --mode hosted for: {', '.join(sorted(HOSTED_ONLY_MODELS))}")
            sys.exit(1)

        # Show which local models will be used
        print(f"\nLocal models via llama.cpp server at {LOCAL_BASE_URL}:")
        for proc in processors:
            model_name = LOCAL_MODELS.get(proc, 'unknown')
            print(f"  {proc}: {model_name}")

    else:
        # Hosted mode (default) - use direct provider APIs and OpenRouter
        # Validate no local-only processors are requested
        local_only = [p for p in processors if p in LOCAL_MODELS and p not in OPENROUTER_MODELS]
        if local_only:
            print(f"\nERROR: Processor(s) only available in local mode: {', '.join(local_only)}")
            print(f"\nThese are local-only models served by the llama.cpp server (LOCAL_BASE_URL).")
            print(f"Use --mode local to run these.")
            sys.exit(1)

        # Check for direct Anthropic API keys. Opus/Sonnet use Anthropic directly;
        # they must not fall back to OpenRouter.
        api_keys['anthropic'] = {}
        anthropic_key_errors = []
        for proc in processors:
            if proc in ANTHROPIC_DIRECT_CONFIG:
                env_var = ANTHROPIC_DIRECT_CONFIG[proc]['env_var']
                anthropic_key = os.environ.get(env_var, '').strip()
                if anthropic_key:
                    api_keys['anthropic'][proc] = anthropic_key
                else:
                    anthropic_key_errors.append((proc, env_var))

        # Check for direct Google Gemini API key (gemini).
        api_keys['google'] = {}
        google_key_errors = []
        for proc in processors:
            if proc in GOOGLE_DIRECT_CONFIG:
                env_var = GOOGLE_DIRECT_CONFIG[proc]['env_var']
                google_key = os.environ.get(env_var, '').strip()
                if google_key:
                    api_keys['google'][proc] = google_key
                else:
                    google_key_errors.append((proc, env_var))

        if google_key_errors:
            print()
            for proc, env_var in google_key_errors:
                print(f"Error: {proc} requires {env_var} to be set.")
            print("Gemini uses the direct Google Gemini API only and does not fall back to OpenRouter.")
            sys.exit(1)

        if anthropic_key_errors:
            print()
            for proc, env_var in anthropic_key_errors:
                print(f"Error: {proc} requires {env_var} to be set.")
            print("Opus uses the direct Anthropic API only and does not fall back to OpenRouter.")
            sys.exit(1)

        # Check for direct API keys (bypass OpenRouter for specific providers)
        api_keys['direct'] = {}
        direct_key_errors = []
        for proc in processors:
            if proc in DIRECT_API_CONFIG:
                env_var = DIRECT_API_CONFIG[proc]['env_var']
                direct_key = os.environ.get(env_var, '').strip()
                if direct_key:
                    api_keys['direct'][proc] = direct_key
                elif proc not in OPENROUTER_MODELS:
                    direct_key_errors.append((proc, env_var))

        if direct_key_errors:
            print()
            for proc, env_var in direct_key_errors:
                print(f"Error: {proc} requires {env_var} to be set.")
            print("Add the missing direct-provider API key(s) and retry.")
            sys.exit(1)

        requires_openrouter = [
            p for p in processors
            if p not in api_keys['direct'] and p not in api_keys['anthropic']
            and p not in api_keys['google']
        ]
        if requires_openrouter:
            openrouter_key, error = validate_api_key('OPENROUTER_API_KEY')
            if error:
                print(f"\nError: {error}")
                print(f"OPENROUTER_API_KEY is required for: {', '.join(sorted(requires_openrouter))}")
                print("Get your API key from: https://openrouter.ai/keys")
                sys.exit(1)

            api_keys['openrouter'] = openrouter_key

        # Show which models will be used
        print("\nModels:")
        for proc in processors:
            if proc in api_keys.get('anthropic', {}):
                config = ANTHROPIC_DIRECT_CONFIG[proc]
                print(f"  {proc}: {config['model_id']} (direct Anthropic API via {config['env_var']})")
            elif proc in api_keys.get('google', {}):
                config = GOOGLE_DIRECT_CONFIG[proc]
                print(f"  {proc}: {config['model_id']} (direct Google Gemini API via {config['env_var']})")
            elif proc in api_keys.get('direct', {}):
                config = DIRECT_API_CONFIG[proc]
                print(f"  {proc}: {config['model_id']} (direct API via {config['env_var']})")
            else:
                model_id = OPENROUTER_MODELS.get(proc, 'unknown')
                print(f"  {proc}: {model_id} (OpenRouter)")
    
        
    # Process all combinations
    total = len(args.transcripts) * len(processors)
    success_count = 0
    failed_count = 0
    combo_num = 0
    combo_times = []
    
    print("="*70)
    print(f"Processing {len(args.transcripts)} transcript(s) × {len(processors)} processor(s) = {total} combinations")
    print("="*70)
    print()
    
    pipeline_start = time.time()

    # Build list of (transcript_path, processor) jobs
    jobs = []
    for transcript_path in args.transcripts:
        transcript_path = Path(transcript_path)

        if not transcript_path.exists():
            print(f"✗ Transcript not found: {transcript_path}")
            failed_count += len(processors)
            continue

        for processor in processors:
            jobs.append((transcript_path, processor))

    def run_job(job_info):
        tp, proc = job_info
        job_start = time.time()
        result, elapsed = process_single_combination(
            str(tp), proc, api_keys, mode=args.mode,
            save_hallucinated=args.save_hallucinated,
        )
        return tp.name, proc, result, elapsed

    if args.mode == 'local':
        # llama-server serves one model at a time on the rig; run sequentially
        # unless the user explicitly asks for more workers.
        parallel_workers = args.parallel if args.parallel > 0 else 1
    else:
        parallel_workers = args.parallel if args.parallel > 0 else len(jobs)
    if parallel_workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading

        print(f"Running {len(jobs)} jobs with {parallel_workers} parallel workers\n")

        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
            futures = {executor.submit(run_job, job): job for job in jobs}
            for future in as_completed(futures):
                tp_name, proc, result, elapsed = future.result()
                combo_num += 1
                with lock:
                    if result:
                        success_count += 1
                        combo_times.append((tp_name, proc, elapsed))
                        print(f"[{combo_num}/{total}] {tp_name} + {proc} ✓ ({elapsed:.1f}s)")
                    else:
                        failed_count += 1
                        print(f"[{combo_num}/{total}] {tp_name} + {proc} ✗")
    else:
        for tp, proc in jobs:
            combo_num += 1
            print(f"[{combo_num}/{total}] {tp.name} + {proc}")

            result, elapsed = process_single_combination(
                str(tp), proc, api_keys, mode=args.mode,
                save_hallucinated=args.save_hallucinated,
            )

            if result:
                success_count += 1
                combo_times.append((tp.name, proc, elapsed))
            else:
                failed_count += 1

            print()

    # Summary with timing
    pipeline_elapsed = time.time() - pipeline_start
    
    print("="*70)
    print("✓ Post-Processing Complete")
    print("="*70)
    print(f"Total combinations: {total}")
    print(f"Successful: {success_count}")
    print(f"Failed: {failed_count}")
    print()
    print(f"Total time: {pipeline_elapsed:.1f}s ({pipeline_elapsed/60:.1f}min)")
    
    if combo_times:
        print()
        print("Per-combination timing:")
        for transcript, processor, elapsed in combo_times:
            print(f"  {transcript} + {processor}: {elapsed:.1f}s")
        
        if len(combo_times) > 1:
            avg_time = sum(t[2] for t in combo_times) / len(combo_times)
            print(f"\n  Average: {avg_time:.1f}s per combination")
    
    print()
    print("Output files in: ./outputs/")
    print("="*70)
    
    sys.exit(0 if failed_count == 0 else 1)

if __name__ == "__main__":
    main()
