# Serving the language models

The language-model arms call a model through one of three providers (`llm/providers.py`):
LM Studio for every run of the paper, OpenRouter and Anthropic for new runs on a hosted model.
Nothing else in the code builds a model or a client.

## What a run depends on

Six inputs were each measured to change the numbers, and every run records them in
`runs_manifest.csv`: the **seed list**, the **provider**, the **model and its quantisation**, the
**prompt version**, the number of **workers** (parallel calls) and the **operating target**.
Temperature is 0 throughout.

Even with all six fixed, a language-model run does not repeat exactly. The same prompt can give a
different decision when two rates are nearly tied (about once in 220 control calls on the
hardware of record), and the adaptive arms carry such a flip into their lessons or rules. The
six inputs fix the distribution of a run, not its trajectory: compare re-runs with the deposited
runs statistically. LLM-Tuner, served serially, is the exception; two repeats matched its run of
record byte for byte.

## Local: LM Studio

The model of record is Ministral 8B Instruct 2512, GGUF quantised to Q4_K_M, served by
[LM Studio](https://lmstudio.ai) on an Apple M5 (10 cores, 24 GB). The LM Studio version was not
recorded.

Download the Q4_K_M file of `mistralai/Ministral-3-8B-Instruct-2512-GGUF` (LM Studio's model
search finds it), check its SHA-256 against the table below, then:

```bash
lms load ministral-3-8b-instruct-2512@q4_k_m --context-length 8192 --parallel 4
lms server start                                              # http://127.0.0.1:1234/v1
```

- **Pin the quantisation.** LM Studio loads a model on demand, and with several variants
  downloaded the bare name picks one silently. The registry ids carry the variant (`@q4_k_m`).
- **Four slots, four workers.** `--parallel 4` must match the 4 workers of LLM-Step, LLM-Lessons
  and LLM-Rules; LLM-Tuner calls serially, and so does a run on a hosted provider.
- **One copy.** `lms load` on a model that is already loaded creates a duplicate (`lms ps` shows
  it).
- **The server is checked first.** A runner stops before day 0 if nothing answers at
  `LMSTUDIO_BASE_URL`; a server lost during a run makes each call fail and count as a failure.
- `LMSTUDIO_BASE_URL` points the runners at another OpenAI-compatible server, for example
  llama.cpp serving the same file.

The model files of record, with their SHA-256:

| Model | Registry id | File | SHA-256 | Used by |
|---|---|---|---|---|
| Ministral 8B | `ministral-8b` | `Ministral-3-8B-Instruct-2512-Q4_K_M.gguf` (5,198,911,904 bytes) | `33e7a72cf5e6e2cfc2f2847075acc013d68bba023e35310cef86b5cf8fdca761` | all local arms |
| Qwen3.5 9B | `qwen3.5-9b` | `Qwen3.5-9B-Q4_K_M.gguf` (5,627,044,256 bytes; `lmstudio-community/Qwen3.5-9B-GGUF`) | `cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13` | the reflection test |

Measured on the hardware of record: 1.03 s per control call serially; 2.12 calls/s with four
workers.

## Hosted: OpenRouter and Anthropic

No run of the paper uses a hosted model, but the runners can, for example to try a larger model
in an arm. Copy `.env.example` to `.env` and fill in the key (`OPENROUTER_API_KEY` or
`ANTHROPIC_API_KEY`); `.env` is git-ignored.

LLM-Step, LLM-Tuner and LLM-Rules take `--provider` and `--model`, LLM-Lessons `--model`; the
defaults are the runs of record (`PROVIDER`, `MODEL` in `protocol/config.py`). The registry (`MODEL_REGISTRY` in `llm/providers.py`)
maps a logical name to each provider's id, for example `ministral-8b` to
`mistralai/ministral-8b-2512` on OpenRouter, and pins one hosted model by its dated snapshot:
`claude-haiku-4.5`, `claude-haiku-4-5-20251001` on Anthropic. Any other id is passed through
unchanged.

Hosted models change and are retired without notice, and the local and hosted builds of one model
are not the same file: compare a hosted run with the local runs of record statistically, not
byte for byte.
