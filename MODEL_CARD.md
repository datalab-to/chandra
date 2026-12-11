---
license: other
license_name: datalab-openrail-m
license_link: LICENSE
library_name: transformers
pipeline_tag: image-text-to-text
language: [en, ar, bn, ca, cs, da, de, el, es, fa, fi, fr, gu, he, hi, hr, hu, id, it, ja, jv, kn, ko, la, ml, mr, nl, "no", pl, pt, ro, ru, sa, sr, sv, ta, te, th, tr, uk, ur, vi, zh]
tags: [ocr, pdf, markdown, layout, document-parsing, tables, handwriting, multilingual]
---

<!--
  The model card of https://huggingface.co/datalab-to/chandra-ocr-2. Its source is MODEL_CARD.md in
  https://github.com/datalab-to/chandra; edit it there. The "Model card" workflow uploads it as README.md.
-->

<p align="center">
  <img src="datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">Chandra OCR 2</h1>
<p align="center">
  <a href="https://github.com/datalab-to/chandra"><img src="https://img.shields.io/badge/GitHub-chandra-black?logo=github" alt="GitHub"></a>
  <a href="https://pypi.org/project/chandra-ocr/"><img src="https://img.shields.io/pypi/v/chandra-ocr" alt="PyPI"></a>
  <a href="https://www.datalab.to/pricing?utm_source=hf-chandra-ocr-2&utm_medium=model-card"><img src="https://img.shields.io/badge/Model%20License-OpenRAIL--M-blue.svg" alt="Model License"></a>
  <a href="https://www.datalab.to/community?utm_source=hf-chandra-ocr-2&utm_medium=model-card"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
</p>

Chandra OCR 2 is a vision-language OCR model from Datalab. One call reads a page image and returns
it as HTML layout blocks in reading order, each with its label and bounding box, which the
[`chandra-ocr`](https://github.com/datalab-to/chandra) package turns into Markdown, HTML and JSON.
It reads text in 90+ languages, handwriting, tables, math, forms with checkboxes, and images and
diagrams, which it captions and converts to structured data.

<img src="handwritten_form.png" width="600px"/>

## What's new in Chandra 2

- 85.8% olmocr bench score (sota), 77.8% multilingual bench score (12% improvement over Chandra 1)
- Significant improvements to math, tables, complex layouts
- Improved layout, especially on wider documents
- Significantly better image captioning
- 90+ language support with major accuracy gains

## Intended use

- **For:** scanned and digital documents, PDF pages and images: forms and checkboxes, handwriting,
  tables, math and complex or multi-column layouts, in 90+ languages.
- **Not for:** languages where it scores lowest in our multilingual benchmark, such as Urdu (43.2%)
  and Sanskrit (51.1%). For the hardest documents or large volumes, use the hosted
  [Datalab API](https://www.datalab.to/?utm_source=hf-chandra-ocr-2&utm_medium=model-card), which
  runs an improved Chandra, or try it in the
  [free playground](https://www.datalab.to/playground?utm_source=hf-chandra-ocr-2&utm_medium=model-card).

## Quickstart

The [`chandra-ocr`](https://github.com/datalab-to/chandra) package starts a vLLM server, sends the
pages and parses the output for you:

```shell
pip install chandra-ocr
chandra_vllm                     # starts vLLM in Docker or Podman (NVIDIA GPU)
chandra input.pdf ./output       # Markdown, HTML, layout chunks and images
```

```python
from chandra import InferenceManager, BatchInputItem, load_file

images = load_file("document.pdf", {"page_range": "1-3"})
manager = InferenceManager(method="vllm")  # or "hf" for transformers: pip install "chandra-ocr[hf]"
results = manager.generate([BatchInputItem(image=img, prompt_type="ocr_layout") for img in images])
print(results[0].markdown)
```

## Serving the model without the package

Any OpenAI-compatible server works. With vLLM:

```bash
docker run --runtime nvidia --gpus device=0 -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 127.0.0.1:8000:8000 --ipc=host vllm/vllm-openai:v0.17.0 \
  --model datalab-to/chandra-ocr-2 --served-model-name chandra --dtype bfloat16 \
  --no-enforce-eager --max-model-len 18000 --max-num-seqs 64 --max_num_batched_tokens 8192 \
  --gpu-memory-utilization .85 --enable-prefix-caching \
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}'
```

Send one user message with the page image (a base64 PNG) first, then the prompt, and sample
greedily (`temperature=0`, `top_p=0.1`). Resize the image to at most 3072 × 2048 pixels in area,
with sides in multiples of 28. Use these prompts exactly; the model was trained on them. They are
long, so import them from `chandra.prompts` or copy them from the guide below:

| Task | Prompt | Max tokens |
|---|---|---:|
| OCR with layout (the default) | `OCR_LAYOUT_PROMPT` in [`chandra/prompts.py`](https://github.com/datalab-to/chandra/blob/master/chandra/prompts.py) | 12,384 |
| OCR without layout | `OCR_PROMPT` in [`chandra/prompts.py`](https://github.com/datalab-to/chandra/blob/master/chandra/prompts.py) | 12,384 |

With the layout prompt, the output is one `<div data-bbox="x0 y0 x1 y1" data-label="...">` per
block, in reading order, with coordinates normalized to 0–1000. Math is LaTeX in `<math>` tags.
`chandra.output` has the parsers (`parse_markdown`, `parse_html`, `parse_chunks`); they don't need
torch.

The full guide, with the prompt text, image sizes, retries, transformers and parsing:
[Serving Chandra OCR 2 yourself](https://github.com/datalab-to/chandra/blob/master/docs/self-hosting.md).

## Tested versions

| Backend | Tested version |
|---|---|
| vLLM | `vllm/vllm-openai:v0.17.0` |
| transformers | `>=5.2.0` |

MTP speculative decoding is unstable with vLLM, so `chandra_vllm` leaves it off by default; don't
pass `--speculative-config`.

## Benchmarks

| | Headline | Text | Tables | Layout |
|---|---:|---:|---:|---:|
| **Chandra OCR 2** | **90.01** | **86.67** | **87.95** | **95.42** |

[OmniParseBench](https://huggingface.co/datasets/datalab-to/omni_parse_bench), scored with
omni-parse-bench 1.10.6 on dataset revision `510573f`; these are the OmniParseBench evaluation
results on this page. On [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench),
Chandra 2 scores 85.8 ± 0.8 (Chandra 1: 83.1 ± 0.9). On our multilingual benchmark it averages
77.8% across 43 languages (Chandra 1: 69.4%) and 72.7% across 90 languages. With vLLM on one H100
it reads 1.44 pages/s on the olmOCR-bench documents, which are slower than typical documents.

<img src="bench.png" width="600px"/>

<img src="multilingual.png" width="600px"/>

Full results, throughput and how to reproduce them:
[benchmarks](https://github.com/datalab-to/chandra/blob/master/docs/benchmarks.md).

## Model details

- **Architecture:** Qwen3.5 vision-language architecture (`Qwen3_5ForConditionalGeneration`),
  about 5.3B parameters in BF16.
- **Training:** to write a page image as HTML, either as layout blocks with labels and bounding
  boxes or as plain HTML, depending on the prompt.
- **Fine-tuning:** for help fine-tuning on your own data, or to use our managed training stack,
  email hi@datalab.to.

## License

The model weights use a modified OpenRAIL-M license ([LICENSE](LICENSE)): free for research,
personal use, and startups under $2M in funding or revenue, and not for use that competes with the
Datalab API. For broader commercial licensing, see our
[pricing page](https://www.datalab.to/pricing?utm_source=hf-chandra-ocr-2&utm_medium=model-card).
The `chandra-ocr` code is Apache 2.0.

## Community

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=hf-chandra-ocr-2&utm_medium=model-card)
for questions and release news. Report bugs in
[GitHub issues](https://github.com/datalab-to/chandra/issues). Changes to the Datalab platform are in
the [changelog](https://docs.datalab.to/platform/changelog).

## Credits

- [Huggingface Transformers](https://github.com/huggingface/transformers)
- [vLLM](https://github.com/vllm-project/vllm)
- [olmocr](https://github.com/allenai/olmocr)
- [Qwen 3.5](https://github.com/QwenLM/Qwen3)
