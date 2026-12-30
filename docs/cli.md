# Command line and configuration

The `chandra-ocr` package installs three commands: `chandra` converts files, `chandra_vllm` starts a
vLLM server, and `chandra_app` starts a web viewer. Run any of them with `--help` for the full list
of options.

## `chandra`

Process single files or entire directories:

```bash
# Single file, with vllm server (see below for how to launch vllm)
chandra input.pdf ./output --method vllm

# Print Markdown directly to stdout
chandra input.pdf --stdout

# Process all files in a directory (recursively) with local model
chandra ./documents ./output --method hf --recursive

# Install bundled AI agent skill for Claude Code, Cursor, Codex, or Antigravity
chandra --install-skill
```

Options:

- `--method [hf|vllm]`: Inference method (default: `vllm`)
- `--page-range TEXT`: Page range for PDFs (e.g., `"1-5,7,9-12"`)
- `--max-output-tokens INTEGER`: Max tokens per page
- `--max-workers INTEGER`: Parallel workers for vLLM
- `--max-retries INTEGER`: Max retries for vLLM inference
- `--include-images/--no-images`: Extract and save images (default: include)
- `--include-headers-footers/--no-headers-footers`: Include page headers/footers (default: exclude)
- `--save-html/--no-html`: Save HTML output files (default: save)
- `--save-chunks/--no-chunks`: Save layout block chunks sidecar `<stem>_chunks.json` (default: save)
- `--paginate-output`: Insert a separator between pages: the page number and 48 dashes in Markdown, `<!-- Page N -->` in HTML
- `--recursive`, `-r`: Recursively search subdirectories when input is a directory
- `--stdout`: Write Markdown output directly to stdout
- `--vllm-api-base TEXT`: Override `VLLM_API_BASE` URL
- `--vllm-api-key TEXT`: Override `VLLM_API_KEY`
- `--vllm-model-name TEXT`: Override `VLLM_MODEL_NAME`
- `--batch-size INTEGER`: Pages per batch (default: 28 for vllm, 1 for hf)
- `--skill` / `--install-skill`: Print or install the bundled Chandra AI agent skill

### Output

Each processed file creates a subdirectory with:

- `<filename>.md` - Markdown output
- `<filename>.html` - HTML output
- `<filename>_metadata.json` - Metadata (page info, token count, etc.)
- `<filename>_chunks.json` - Layout block chunks with bounding boxes and labels
- Extracted images are saved directly in the output directory

In Markdown code blocks, `<pre>if x:<br>    y()</pre>` yields `"if x:\n    y()"` between the fences. The converter preserves existing spaces without adding the two trailing spaces used for hard breaks in paragraphs.

## `chandra_vllm`

For production deployments or batch processing, use the vLLM server:

```bash
chandra_vllm
```

This launches a Docker/Podman container bound to `127.0.0.1:8000` with GPU-aware inference
settings. Pick your GPU with `--gpu` (default `h100`; also `h200`, `b200`, `gh200`, `a100`,
`l40s`, `rtx4090`, `rtx5090` and others, see `chandra_vllm --help`). Other flags: `--host`,
`--port`, `--runtime`, `--sudo`, and `--mtp` (MTP speculative decoding, off by default). The
server's settings and the equivalent `docker run` command are in
[self-hosting.md](self-hosting.md).

`chandra_vllm` and the `vllm` method read these environment variables:

- `VLLM_API_BASE`: Server URL (default: `http://localhost:8000/v1`)
- `VLLM_API_KEY`: API key for remote vLLM/OpenAI servers (default: `EMPTY`)
- `VLLM_MODEL_NAME`: Model name for the server (default: `chandra`)
- `VLLM_GPUS`: GPU device IDs (default: `0`)

You can also start your own vllm server with the `datalab-to/chandra-ocr-2` model.

## `chandra_app`

Launch the self-contained interactive web viewer (zero extra dependencies) with SVG bounding-box
overlays, live backend switching (`vllm` / `hf`), and `Preview`, `Markdown`, `HTML`,
`Layout Blocks`, `Raw Tokens`, and `JSON` inspection tabs:

```bash
chandra_app --host 127.0.0.1 --port 8000
```

Its default port is also 8000. If `chandra_vllm` is running on the same machine, pick another port
for the viewer, for example `chandra_app --port 8080`.

## Configuration

Settings can be configured via environment variables or a `local.env` file:

```bash
# Model settings
MODEL_CHECKPOINT=datalab-to/chandra-ocr-2
MAX_OUTPUT_TOKENS=12384

# vLLM settings
VLLM_API_BASE=http://localhost:8000/v1
VLLM_MODEL_NAME=chandra
VLLM_GPUS=0
```

Every setting in `chandra/settings.py` can be set this way, for example `IMAGE_DPI` (default 192)
or `TORCH_DEVICE` for the `hf` method.
