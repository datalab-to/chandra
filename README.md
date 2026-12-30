<p align="center">
  <img src="assets/datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">Datalab</h1>
<p align="center">
  <strong>State of the art models for document intelligence</strong>
</p>
<p align="center">
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg" alt="Code License"></a>
  <a href="https://www.datalab.to/pricing?utm_source=gh-chandra&utm_medium=readme"><img src="https://img.shields.io/badge/Model%20License-OpenRAIL--M-blue.svg" alt="Model License"></a>
  <a href="https://www.datalab.to/community?utm_source=gh-chandra&utm_medium=readme"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
  <a href="https://huggingface.co/datalab-to/chandra-ocr-2"><img src="https://img.shields.io/badge/Models-Hugging%20Face-yellow" alt="Models"></a>
</p>
<p align="center">
  <a href="https://www.datalab.to/?utm_source=gh-chandra&utm_medium=readme"><img src="https://img.shields.io/badge/Homepage-datalab.to-blue" alt="Homepage"></a>
  <a href="https://docs.datalab.to"><img src="https://img.shields.io/badge/Docs-Read%20the%20docs-blue" alt="Docs"></a>
  <a href="https://www.datalab.to/playground?utm_source=gh-chandra&utm_medium=readme"><img src="https://img.shields.io/badge/Datalab%20Playground-Try%20it-orange" alt="Datalab Playground"></a>
</p>

<hr/>

# Chandra OCR 2

Chandra OCR 2 is a state of the art OCR model that converts images and PDFs into structured HTML/Markdown/JSON while preserving layout information. It runs on a vLLM server or locally with Hugging Face transformers.

- Tops external olmocr benchmark (85.8) and significant improvement in internal multilingual benchmarks (77.8% across 43 languages, Chandra 1: 69.4%)
- Convert documents to markdown, html, or json with detailed layout information
- Support for 90+ languages ([benchmarks](docs/benchmarks.md#multilingual))
- Excellent handwriting support
- Reconstructs forms accurately, including checkboxes
- Strong performance with tables, math, and complex layouts
- Extracts images and diagrams, and adds captions and structured data
- Two inference modes: local (HuggingFace) and remote (vLLM server)

<img src="assets/examples/math/handwritten_math.png" width="600px"/>

### News

- 3/2026 - Chandra 2 is here with significant improvements to math, tables, layout, and multilingual OCR
- 10/2025 - Chandra 1 launched

### Examples

| Type | Name                     | Link                                                                                                        |
|------|--------------------------|-------------------------------------------------------------------------------------------------------------|
| Math | CS229 Textbook           | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/math/cs229.png)                    |
| Math | Handwritten Math         | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/math/handwritten_math.png)         |
| Math | Chinese Math             | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/math/chinese_math.png)             |
| Tables | Statistical Distribution | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/tables/complex_tables.png)         |
| Tables | Financial Table          | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/tables/financial_table.png)        |
| Forms | Registration Form        | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/forms/handwritten_form.png)        |
| Forms | Lease Form               | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/forms/lease_filled.png)            |
| Handwriting | Cursive Writing          | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/handwriting/cursive_writing.png)   |
| Handwriting | Handwritten Notes        | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/handwriting/handwritten_notes.png) |
| Languages | Arabic                   | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/languages/arabic.png)              |
| Languages | Japanese                 | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/languages/japanese.png)            |
| Languages | Hindi                    | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/languages/hindi.png)               |
| Languages | Russian                  | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/languages/russian.png)             |
| Other | Charts                   | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/other/charts.png)                  |
| Other | Chemistry                | [View](https://github.com/datalab-to/chandra/blob/master/assets/examples/other/chemistry.png)               |

## Try Datalab's Managed Platform

Our managed platform uses an improved Chandra and other models, with higher accuracy than the open weights, opt-in zero data retention, SOC 2 Type 2, and custom BAAs. For high volume workloads, our batch processing service has processed 1B+ pages in a day at peak; we manage the infrastructure so your workloads finish on time. The Datalab API turns documents into verifiable knowledge your agents act on: every result traces back to its page and position, and one API can parse, extract, fill and edit documents.

Get started with **about 5,000 free convert pages every month** (work email): [sign up](https://www.datalab.to/?utm_source=gh-chandra&utm_medium=readme) (takes under 30 seconds) or try Chandra in our [public playground](https://www.datalab.to/playground?utm_source=gh-chandra&utm_medium=readme). Commercial self-hosting requires a license; see [Commercial usage](#commercial-usage). For on-prem licensing, [contact us](https://www.datalab.to/contact?utm_source=gh-chandra-onprem&utm_medium=readme).

## Quickstart

```shell
pip install chandra-ocr

# With vLLM (recommended, lightweight install)
chandra_vllm
chandra input.pdf ./output

# Print Markdown directly to stdout
chandra input.pdf --stdout

# With HuggingFace (requires torch + transformers)
pip install "chandra-ocr[hf]"
chandra input.pdf ./output --method hf

# Interactive Web Viewer (zero extra dependencies)
chandra_app
```

`chandra_vllm` needs an NVIDIA GPU and Docker or Podman. On first run it pulls the `vllm/vllm-openai:v0.17.0` image and the `datalab-to/chandra-ocr-2` weights (about 10.6 GB), which are cached in `~/.cache/huggingface`. The `hf` method downloads the same weights.

## Tested versions

| | Tested |
|---|---|
| Python | >=3.10 |
| vLLM image | `vllm/vllm-openai:v0.17.0` (started by `chandra_vllm`) |
| transformers (`hf` method) | >=5.2.0 |
| Models | Hugging Face `datalab-to/chandra-ocr-2`, latest `main` (the package doesn't pin a revision) |

## Usage

### Installation

```bash
# Base install (for vLLM backend + interactive web viewer)
pip install chandra-ocr

# With HuggingFace backend (includes torch, transformers)
pip install "chandra-ocr[hf]"

# With all extras
pip install "chandra-ocr[all]"
```

If you're using the HuggingFace method, we also recommend installing [flash attention](https://github.com/Dao-AILab/flash-attention) for better performance.

From source:

```bash
git clone https://github.com/datalab-to/chandra.git
cd chandra
uv sync
source .venv/bin/activate
```

### CLI

```bash
# Start the vLLM server (Docker or Podman, NVIDIA GPU); --gpu picks settings for your GPU
chandra_vllm --gpu h100

# Single file, with the vLLM server
chandra input.pdf ./output --method vllm

# Process all files in a directory (recursively) with local model
chandra ./documents ./output --method hf --recursive

# Only some pages of a PDF
chandra input.pdf ./output --page-range "1-5,7,9-12"

# Install bundled AI agent skill for Claude Code, Cursor, Codex, or Antigravity
chandra --install-skill
```

Every option of `chandra`, `chandra_vllm` and `chandra_app`, their environment variables and the `local.env` settings: [docs/cli.md](docs/cli.md).

### From Python

```python
from chandra import InferenceManager, BatchInputItem, load_file

images = load_file("document.pdf", {"page_range": "1-3"})
manager = InferenceManager(method="vllm")  # or "hf"
results = manager.generate([
    BatchInputItem(image=img, prompt_type="ocr_layout")
    for img in images
])

for page_idx, res in enumerate(results, 1):
    print(f"--- Page {page_idx} ---")
    print(res.markdown)
```

### Output

For each input file, `chandra` writes a subdirectory with `<filename>.md` (Markdown), `<filename>.html` (HTML), `<filename>_metadata.json` (page info, token count, etc.) and `<filename>_chunks.json` (layout blocks with bounding boxes and labels). Extracted images are saved directly in the output directory. From Python, each result has `markdown`, `html`, `chunks`, `raw`, `images` and `token_count`. Details: [docs/cli.md](docs/cli.md#output).

When converting code blocks to Markdown, Chandra turns `<br>` inside `<pre>` into a newline and keeps any spaces already present before the break.

### Interactive web viewer

`chandra_app` starts a self-contained web viewer (zero extra dependencies) with bounding-box overlays, live backend switching (`vllm` / `hf`), and Markdown, HTML, layout block, raw token and JSON views. See [docs/cli.md](docs/cli.md#chandra_app).

## Serving the model yourself

To run the model on your own server without this package, see
[docs/self-hosting.md](docs/self-hosting.md): tested server commands, the exact prompts, sampling
settings and how to parse the output.

## Benchmarks

On [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench):

<img src="assets/benchmarks/bench.png" width="600px"/>

| Model | Overall |
|---|:---:|
| Datalab API | **86.7 ± 0.8** |
| Chandra 2 | 85.8 ± 0.8 |
| dots.ocr 1.5 | 83.9 |
| Chandra 1 | 83.1 ± 0.9 |
| olmOCR 2 | 82.4 |

Multilingual performance was a focus for us with Chandra 2. There isn't a good public multilingual OCR benchmark, so we made our own. It tests tables, math, ordering, layout, and text accuracy. Chandra 2 averages 77.8% across 43 languages (Chandra 1: 69.4%), and 72.7% across 90 languages.

<img src="assets/benchmarks/multilingual.png" width="600px"/>

Full results, per-category and per-language scores, OmniParseBench, throughput and how to reproduce them: [docs/benchmarks.md](docs/benchmarks.md). The 90-language results are in [FULL_BENCHMARKS.md](FULL_BENCHMARKS.md).

## Troubleshooting

- **`Error during VLLM generation: Connection error.`** The client can't reach the vLLM server. Start it with `chandra_vllm` and wait until the model has loaded, or point `--vllm-api-base` at your server. If it happens partway through a long run, the server likely ran out of memory or timed out under load: lower `--max-workers` or `--batch-size`, or pass your GPU type to `chandra_vllm --gpu`.
- **`Detected repeat token, retrying generation`.** The model started repeating itself, so the client retries at a higher temperature, up to 6 times. Occasional retries are normal; hard documents can still fail after the last one.
- **CUDA out of memory with `--method hf`.** The `hf` method runs one page at a time by default; keep `--batch-size` at 1. Chandra 2 fits on a 16 GB T4.
- **Slow on a Mac or CPU.** The `hf` method runs on Apple Silicon (`mps`) and CPU, but a page can take minutes. For speed, use a vLLM server on an NVIDIA GPU or the [Datalab API](https://www.datalab.to/?utm_source=gh-chandra&utm_medium=readme).
- **`chandra_app` can't start on port 8000.** `chandra_vllm` uses the same port. Run the viewer on another one: `chandra_app --port 8080`.

Something else? Ask in the [Slack community](https://www.datalab.to/community?utm_source=gh-chandra&utm_medium=readme) or open a [GitHub issue](https://github.com/datalab-to/chandra/issues).

## License

| Part | Where it comes from | License |
|---|---|---|
| Code (this repository, the `chandra-ocr` package) | GitHub, PyPI | [Apache 2.0](LICENSE) |
| Model weights | [Hugging Face](https://huggingface.co/datalab-to/chandra-ocr-2) | Modified OpenRAIL-M: [MODEL_LICENSE](MODEL_LICENSE) |

## Commercial usage

The code is Apache 2.0. The model weights use a modified OpenRAIL-M license: free for research,
personal use, and startups under $2M in funding or revenue, and not for use that competes with the
Datalab API. To remove the OpenRAIL license requirements, or for broader commercial licensing,
see our [pricing page](https://www.datalab.to/pricing?utm_source=gh-chandra&utm_medium=readme).

## Community

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=gh-chandra&utm_medium=readme) to ask questions, share what you're building and hear about new releases. Report bugs and request features in [GitHub issues](https://github.com/datalab-to/chandra/issues).

## Credits

Thank you to the following open source projects:

- [Huggingface Transformers](https://github.com/huggingface/transformers)
- [VLLM](https://github.com/vllm-project/vllm)
- [olmocr](https://github.com/allenai/olmocr)
- [Qwen 3.5](https://github.com/QwenLM/Qwen3)
