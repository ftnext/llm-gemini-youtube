# llm-gemini-youtube

[![PyPI](https://img.shields.io/pypi/v/llm-gemini-youtube.svg)](https://pypi.org/project/llm-gemini-youtube/)
[![Changelog](https://img.shields.io/github/v/release/ftnext/llm-gemini-youtube?include_prereleases&label=changelog)](https://github.com/ftnext/llm-gemini-youtube/releases)
[![Tests](https://github.com/ftnext/llm-gemini-youtube/actions/workflows/test.yml/badge.svg)](https://github.com/ftnext/llm-gemini-youtube/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/ftnext/llm-gemini-youtube/blob/main/LICENSE)

LLM plugin for [agentic YouTube video understanding with Gemini](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-agentic-video-in-gemini/).

The plugin enables agentic processing for every video. It uses the Gemini Interactions API with an API key and the GenerateContent API with Gemini Enterprise Agent Platform. Gemini can selectively inspect the frames, audio, and transcript needed to answer the prompt instead of processing the whole video at a fixed frame rate.

## Installation

Install this plugin in the same environment as [LLM](https://llm.datasette.io/).

```bash
llm install llm-gemini-youtube
```

## Configuration

Configure **either** a Gemini Developer API key (quickest way to get started) **or** Google Cloud. You do not need both.

### Gemini Developer API (Google AI Studio)

Configure the API key using LLM's standard key mechanism (or set the `LLM_GEMINI_KEY` environment variable):

```bash
llm keys set gemini
```

API-key requests use the Interactions API with `processing="agentic"`.

References:
- [Video understanding](https://aistudio.google.com/docs/video-understanding)
- [Pricing (Gemini Developer API)](https://aistudio.google.com/docs/pricing)

### Google Cloud (Gemini Enterprise Agent Platform)

The Google Gen AI SDK can route requests through Gemini Enterprise Agent Platform using its standard environment variables:

```bash
export GOOGLE_GENAI_USE_ENTERPRISE=1
export GOOGLE_CLOUD_PROJECT='your-project-id'
export GOOGLE_CLOUD_LOCATION='global'
gcloud auth application-default login
```

When Google Cloud is enabled, `LLM_GEMINI_KEY` does not need to be set. The SDK uses Application Default Credentials together with the configured project and location, and requests use the GenerateContent API with `media_processing="AGENTIC"`.

References:
- [Video understanding](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/video-understanding)
- [Pricing (Agent Platform / Model Garden)](https://cloud.google.com/model-garden/pricing)

## Usage

```bash
llm -m gemini-helium-yt -a 'https://www.youtube.com/watch?v=9hE5-98ZeCg' 'Can you summarize this video?'

llm -m gemini-4-hydrogen-yt -a 'https://www.youtube.com/watch?v=9hE5-98ZeCg' 'Can you summarize this video?'

llm -m gemini-3.8-flash-yt -a 'https://www.youtube.com/watch?v=9hE5-98ZeCg' 'What are the examples given at 01:05 and 01:19 supposed to show us?'

llm -m gemini-3.5-flash-lite-yt -a 'https://www.youtube.com/watch?v=9hE5-98ZeCg' 'Transcribe the audio from this video, giving timestamps for salient events in the video. Also provide visual descriptions.'
```

Supported YouTube URL formats are `youtube.com/watch?v=`, `youtu.be/`, and `youtube.com/shorts/`. The Gemini Developer API supports public videos only (not private or unlisted); Google Cloud also allows videos owned by the signed-in Google Cloud account.

With Google Cloud enabled, you can also control the video media resolution via `-o resolution` (`low`, `medium`, or `high`) to balance detail and token cost:

```bash
llm -m gemini-4-hydrogen-yt -o resolution low -a 'https://www.youtube.com/watch?v=9hE5-98ZeCg' 'Can you summarize this video?'
```

With a newer version of LLM that supports `models options` (upgrade LLM if the command is unavailable), you can set a default resolution for a model:

```bash
llm models options set gemini-4-hydrogen-yt resolution low
```

Currently, `-o resolution` is only supported when Google Cloud (Gemini Enterprise Agent Platform) is enabled. Because saved options apply per model, clear the saved default with `llm models options clear <model> resolution` if you switch back to the Gemini Developer API.

Token usage is recorded on responses and can be displayed with `llm -u` / `--usage` or viewed later with `llm logs -u`.

Supported models (if you are unsure which to start with, `gemini-helium-yt`, `gemini-4-hydrogen-yt`, and `gemini-3.8-flash-yt` are good defaults—see the pricing links above for token rates):

| Model | Gemini Developer API (Google AI Studio) | Google Cloud (Gemini Enterprise Agent Platform) |
| --- | --- | --- |
| `gemini-4-carbon-yt` | [`gemini-4-carbon`](https://aistudio.google.com/docs/models/gemini-4-carbon) | [`gemini-4-carbon`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-carbon) |
| `gemini-4-neon-yt` | [`gemini-4-neon`](https://aistudio.google.com/docs/models/gemini-4-neon) | [`gemini-4-neon`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-neon) |
| `gemini-helium-yt` | [`gemini-helium`](https://aistudio.google.com/docs/models/gemini-helium) | [`gemini-helium`](https://docs.cloud.google.com/gemini-platform/docs/models/gemini/helium) |
| `gemini-4-argon-yt` | [`gemini-4-argon`](https://aistudio.google.com/docs/models/gemini-4-argon) | [`gemini-4-argon`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-argon) |
| `gemini-4-hydrogen-yt` | [`gemini-4-hydrogen`](https://aistudio.google.com/docs/models/gemini-4-hydrogen) | [`gemini-4-hydrogen`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/4-hydrogen) |
| `gemini-3.8-flash-yt` | [`gemini-3.8-flash`](https://aistudio.google.com/docs/models/gemini-3.8-flash) | [`gemini-3.8-flash`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-8-flash) |
| `gemini-3.7-flash-yt` | [`gemini-3.7-flash`](https://aistudio.google.com/docs/models/gemini-3.7-flash) (deprecated; routes to `gemini-3.8-flash`) | [`gemini-3.7-flash`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-7-flash) |
| `gemini-3.6-flash-yt` | [`gemini-3.6-flash`](https://aistudio.google.com/docs/models/gemini-3.6-flash) | [`gemini-3.6-flash`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-6-flash) |
| `gemini-3.5-flash-lite-yt` | [`gemini-3.5-flash-lite`](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) | [`gemini-3.5-flash-lite`](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-flash-lite) |

## Development

To set up this plugin locally, first checkout the code. Then create a new virtual environment:

```bash
cd llm-gemini-youtube
python -m venv venv
source venv/bin/activate
```

Now install the dependencies and test dependencies:

```bash
python -m pip install -e '.[test]'
```

To run the tests:

```bash
python -m pytest
```

## Project history

- The 0.0.x series provided server-side YouTube URL processing. That capability was later adopted upstream by `simonw/llm-gemini` in [PR #112: Add support for media_resolution and processing Youtube URLs server-side](https://github.com/simonw/llm-gemini/pull/112).
- Starting with the 0.1.x series, this project was rebooted to focus exclusively on Google's [agentic video understanding with Gemini](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-agentic-video-in-gemini/).
