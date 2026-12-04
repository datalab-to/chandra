# Changelog

Releases before October 2026 are summarized in one line each. Their full notes are on the
[GitHub releases page](https://github.com/datalab-to/chandra/releases).

## 0.3.0 - 2026-11-16

Breaking:

- The legacy `chandra_screenshot` Flask server is removed.
- `chandra_vllm` binds to `127.0.0.1:8000` by default and no longer runs Docker with `sudo` unless
  you pass `--sudo`. Use `--host` and `--port` to listen elsewhere.

New:

- `chandra_app` is a new interactive web viewer that needs no extra dependencies and replaces the
  Streamlit demo. Upload PDFs or images, show layout boxes, labels and reading order, switch
  between the `vllm` and `hf` backends, and view the Markdown, HTML, blocks and JSON output.
- `--stdout` prints Markdown to standard output, and `--recursive` (`-r`) processes nested folders.
- Each run saves `<filename>_chunks.json` with per-page layout chunks next to the output. Turn it
  off with `--no-chunks`.
- `--vllm-api-base`, `--vllm-api-key` and `--vllm-model-name` set the vLLM connection from the CLI.
- `chandra --skill` prints the bundled agent skill, and `chandra --install-skill` installs it for
  Claude Code, Cursor, Codex or Antigravity.
- `chandra_vllm` supports Podman (`--runtime`) and adds GPU presets for `b200`, `h200`, `gh200`,
  `rtx5090` and `rtx4090`.
- `.tif` and `.avif` inputs, and an optional `page_range` in `load_pdf_images`.

Fixed:

- Headers, footers and inline-formatted blocks no longer run together on one Markdown line.
- Ordered lists are no longer numbered twice (`1. 1.`).
- HTML output is sanitized: script, iframe, object and style tags, `on*=` handlers and
  `javascript:` URLs are removed.
- PDFs are recognized by extension when MIME detection fails.
- Images keep the right aspect ratio when resized to the model's 28px grid.
- Running on CPU or Apple Silicon (MPS) no longer fails with meta-tensor offload errors.

## 0.2.0 - 2026-03-18

- Chandra OCR 2: a 4B-parameter model (down from 9B) with about twice the throughput, 85.9% on
  olmOCR-bench and better multilingual accuracy.

## 0.1.8 - 2025-10-26

- Better image resizing and rendering, and errors are reported per page.

## 0.1.7 - 2025-10-22

- Adds the model license and code cleanup.

## 0.1.6 - 2025-10-21

- Fixes batch sizes and the output folder for converted files.

## 0.1.4 - 2025-10-21

- Fixes the vLLM token setting.

## 0.1.3 - 2025-10-21

- Fixes the attention implementation setting.

## 0.1.2 - 2025-10-21

- Fixes the attention implementation setting.

## 0.1.1 - 2025-10-21

- Pins the model to a stable version on Hugging Face.

## 0.1.0 - 2025-10-21

- First release of Chandra OCR.
