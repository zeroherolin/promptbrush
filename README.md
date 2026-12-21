# promptbrush

**English** | [简体中文](README.zh-CN.md)

Paint with prompts: a single-file CLI and Python library for OpenAI-compatible `/v1/images` APIs. Generate images from a prompt, or edit one or more reference images.

To mark regions in a browser and keep every edit in a version tree, see [brushgraft](https://github.com/zeroherolin/brushgraft), which is built on promptbrush.

```bash
promptbrush 'a corgi wearing an astronaut helmet, Pixar style'
promptbrush -i cat.png -i hat.png 'put this hat on this cat'
```

## Features

- Pass images or a directory with `-i` to edit them; without `-i` it generates.
- `-n N` sends N single-image requests, 4 at a time, so one failure doesn't cost the others.
- Retries with backoff, waiting as long as `Retry-After` asks (up to a minute). A request refused before any work began (no connection, 429, 502, 503, Cloudflare 520–523) is retried up to four times; one that may have been made and billed (a timeout, 500, 504, 524) is sent again once. Certificate and proxy errors, 525/526 and an exhausted quota aren't retried.
- Sizes, reference images and the output directory are checked locally, before anything is paid for.
- Logs go to stderr; stdout lists only the saved files, one per line.
- `create_image` returns image bytes for use from Python; see [Python library](#python-library).
- One file, one dependency (`requests`), Python 3.10+.

## Installation

```bash
git clone https://github.com/zeroherolin/promptbrush.git
cd promptbrush
pip install -e .          # or: pip install git+https://github.com/zeroherolin/promptbrush.git
cp config.example .env    # then fill in your API key
```

| Variable | Description |
| --- | --- |
| `PROMPTBRUSH_API_KEY` | Required |
| `PROMPTBRUSH_BASE_URL` | Base URL up to `/v1`; default `https://api.openai.com/v1` |

Environment variables override `.env`, which is read from the directory of `promptbrush.py`. When installed into site-packages, use environment variables.

## Usage

```text
promptbrush [prompt ...] [-i PATH] [-s SIZE] [-n NUM] [-m MODEL] [-o DIR]
```

| Option | Default | Description |
| --- | --- | --- |
| `prompt` | | Prompt text; read from `prompt.md` next to the script when omitted |
| `-i, --image` | | Reference image or directory; repeatable; switches to edit mode |
| `-s, --size` | `1600x1200` | `WIDTHxHEIGHT` or `auto` |
| `-n, --num` | `1` | Number of images, 1 to 10 |
| `-m, --model` | `gpt-image-2.5-flare` | Model name |
| `-o, --output` | `.` | Output directory |

```bash
promptbrush -s 3840x2160 -n 2 -o out/ 'a misty canal town at dawn'
promptbrush -i ./refs/ 'a lighthouse in the style of these images'
promptbrush 'a cat' > saved.txt    # stdout is one saved path per line
```

Exit codes: `0` at least one image saved, `1` nothing saved or an invalid value (a size, a path), `2` malformed options, `130` Ctrl+C. Set `NO_COLOR` to turn off colored logs.

## Models

Measured in December 2026 on one OpenAI-compatible relay; what's available depends on your provider.

| Model | Time | Output size | Aligned in edits | Notes |
| --- | --- | --- | --- | --- |
| `gpt-image-2` | 15–40s | Exact, 16×16–8192×8192 | Yes | Most lenient moderation |
| `gpt-image-2.5` | 15–30s | Exact, 16×16–8192×8192 | Yes | |
| `gpt-image-2.5-flare` | 15–30s | Exact, 16×16–8192×8192 | Yes | **Default** |
| `gpt-image-2.5-sunburst` | 20–50s | Exact, 16×16–8192×8192 | Yes | Best quality |
| `gpt-image-2.6` | 15–40s | Exact, 16×16–8192×8192 | Yes | |
| `gpt-image-2.6-flare` | 15–30s | Exact, 16×16–8192×8192 | Yes | |
| `gpt-image-2.6-sunburst` | 15–35s | Exact, 16×16–8192×8192 | Yes | |
| `gemini-3-pro-image` | 15–35s | Aspect ratio (10 ratios) + 1K/2K/4K | Yes | Nano Banana Pro |
| `gemini-3-pro-image-preview` | 15–35s | Aspect ratio + 1K/2K/4K | Yes | |
| `gemini-3.1-flash-image` | 15–30s | Aspect ratio + 1K/2K/4K | Yes | Fastest |
| `gemini-3.1-flash-image-preview` | 15–30s | Aspect ratio + 1K/2K/4K | Yes | |
| `gemini-nano-banana-2.1` | 20–45s | Aspect ratio + 1K/2K/4K | Yes | |
| `gemini-nano-banana-3` | 15–35s | Aspect ratio + 1K/2K/4K | Yes | |

"Aligned" means an edit keeps the original framing, so the result can be compared or pasted back pixel by pixel. The `gpt-image-2*` models render the requested `-s` size exactly: measured from 16×16 to 8192×8192 and 16384×1024 (16:1), including sizes that aren't multiples of 16 (1000×1000, 800×800). promptbrush sends any size and only warns beyond that measured range; `fit_size` keeps edits within it. The Gemini models ignore `-s`, but take `aspect_ratio` (the nearest of 1:1, 2:3, 3:2, 3:4, 4:3, 4:5, 5:4, 9:16, 16:9, 21:9; 21:9 is the widest) and `image_size` ("1K", "2K" or "4K", chosen by pixel count: up to 1.5 MP is 1K, up to 8 MP is 2K, above is 4K) — `size_request` maps `-s` to both; with the original's ratio their edits keep its framing. A 2K 3:2 output is 2528×1696 (measured; some `gemini-3.1-flash-image` calls return 1264×848). None of the listed models respects `mask`. With 10 input images (the image edited, an annotated copy and 8 references, each named in the prompt by its position), the `gpt-image-2*` and Gemini models used the reference the prompt named; promptbrush still refuses more input images for a model with `ModelInfo.images` below the count (`check_images`). On this relay `gpt-image-1`, `gpt-image-1.5`, `gemini-2.5-flash-image`, `gemini-2.5-flash-image-hd`, `gemini-2.5-flash-image-preview` and `gemini-3.1-flash-lite-image` kept answering 403, 402 or 500 across retries, so they aren't listed. The table is also available as `promptbrush.MODELS` and at the end of `--help`.

## Python library

```python
import promptbrush as pb

gen = pb.create_image("a corgi wearing an astronaut helmet", size="1536x1024")

photo = open("cat.png", "rb").read()
gen = pb.create_image("give the cat a red knitted hat", images=[photo],
                      size=pb.fit_size(1600, 1200))  # same aspect as the photo
open("out.png", "wb").write(gen.images[0])
```

Each call sends one request, with retries built in. Invalid input raises `ValueError` before anything is sent, API failures (including a response without an image) raise `pb.ImageAPIError` with `.status`, `.code` and `.moderated`, and `with pb.log_sink(callback):` captures the log lines.

## Notes

- A request sent again after a timeout or a 524 may be billed twice: the server may have finished the first one.
- An image link in a response is downloaded over http(s) only, up to 64 MB.
- Moderation blocks come as HTTP 451 from the relay measured, as `400 moderation_blocked` from OpenAI; pass rates differ a lot between models.

## Development

```bash
python -m unittest -v test_promptbrush    # offline, about a second
```

## License

MIT — see [LICENSE](LICENSE).
