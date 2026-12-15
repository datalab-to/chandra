# Serving Chandra OCR 2 yourself

The `chandra-ocr` package starts a vLLM server and talks to it for you. This page is for running the
model without it: your own vLLM server, called from your own code. Everything here matches what
`chandra-ocr` sends; the source is `chandra/scripts/vllm.py` (the server), `chandra/model/vllm.py`
(the requests), `chandra/prompts.py` and `chandra/input.py` in this repo.

Weights: [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2)
(safetensors, BF16, for vLLM and transformers).

## Tested versions

| Backend | Tested version | Notes |
|---|---|---|
| vLLM | `vllm/vllm-openai:v0.17.0` | The image `chandra_vllm` runs. MTP speculative decoding is off by default; `chandra_vllm --mtp` turns it on, and the package marks it unstable with vLLM. |
| transformers | `>=5.2.0` | The bound in `pyproject.toml` (the `hf` extra). Runs in-process, without a server. |

## Start a server

### vLLM (NVIDIA GPU)

This is the command `chandra_vllm` runs with its defaults (`--gpu h100`, GPU 0, port 8000):

```bash
docker run --runtime nvidia --gpus device=0 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 127.0.0.1:8000:8000 \
  --ipc=host \
  vllm/vllm-openai:v0.17.0 \
  --model datalab-to/chandra-ocr-2 \
  --no-enforce-eager \
  --max-num-seqs 64 \
  --dtype bfloat16 \
  --max-model-len 18000 \
  --max_num_batched_tokens 8192 \
  --gpu-memory-utilization .85 \
  --enable-prefix-caching \
  --mm-processor-kwargs '{"min_pixels": 3136, "max_pixels": 6291456}' \
  --served-model-name chandra
```

- `--max-model-len 18000` holds the page image, the prompt and the output budget (12,384 tokens).
- `--mm-processor-kwargs` caps the image at 6,291,456 pixels (3072 × 2048), the same limit the
  package resizes to before sending.
- `--max-num-seqs` and `--max_num_batched_tokens` scale with GPU memory. `chandra_vllm --gpu <type>`
  starts from 64 and 8192 on an 80 GB H100 and scales both by the GPU's memory (for example 32 and
  4096 on a 40 GB A100). Run `chandra_vllm --help` for the GPU types.
- On a T4, `chandra_vllm --gpu t4` uses `--dtype float16`; every other GPU type uses `bfloat16`.
- `--served-model-name chandra` is the name the package asks for (`VLLM_MODEL_NAME`). If you serve
  under another name, use that name in requests.
- With Podman, replace `--runtime nvidia --gpus device=0` with `--device nvidia.com/gpu=0`
  (`chandra_vllm --runtime podman` does this).

### transformers (no server)

The `hf` backend loads the weights in-process with transformers:

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
from chandra.model.hf import generate_hf
from chandra.model.schema import BatchInputItem
from chandra.output import parse_markdown
from PIL import Image
import torch

model = AutoModelForImageTextToText.from_pretrained(
    "datalab-to/chandra-ocr-2",
    dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()
model.processor = AutoProcessor.from_pretrained("datalab-to/chandra-ocr-2")
model.processor.tokenizer.padding_side = "left"

batch = [BatchInputItem(image=Image.open("document.png"), prompt_type="ocr_layout")]
result = generate_hf(batch, model)[0]
print(parse_markdown(result.raw))
```

`generate_hf` stops on both `<|endoftext|>` and `<|im_end|>`: the model's generation config lists
only the first, but the model ends its turn with the second. Do the same if you call `generate`
yourself.

## Send a request

The server takes OpenAI-compatible chat requests: one user message with the page image first, as a
base64 PNG, then the prompt.

```python
import base64
from openai import OpenAI

from chandra.prompts import OCR_LAYOUT_PROMPT

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
image_b64 = base64.b64encode(open("page.png", "rb").read()).decode()

response = client.chat.completions.create(
    model="chandra",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            {"type": "text", "text": OCR_LAYOUT_PROMPT},
        ],
    }],
    max_tokens=12384,
    temperature=0.0,
    top_p=0.1,
)
raw = response.choices[0].message.content
```

Resize the page first, as described in [Images and sampling](#images-and-sampling).

### Prompts

Use these strings exactly, as the package sends them. The model was trained on them, and other
wording gives worse output. In Python, import them from `chandra.prompts` instead of copying them.

| Task | Prompt | Max tokens |
|---|---|---:|
| OCR with layout (the default) | `OCR_LAYOUT_PROMPT`, below | 12,384 |
| OCR without layout | `OCR_PROMPT`, below | 12,384 |

`OCR_LAYOUT_PROMPT` (`prompt_type="ocr_layout"`):

```text
OCR this image to HTML, arranged as layout blocks.  Each layout block should be a div with the data-bbox attribute representing the bounding box of the block in x0 y0 x1 y1 format.  Bboxes are normalized 0-1000. The data-label attribute is the label for the block.

Use the following labels:
- Caption
- Footnote
- Equation-Block
- List-Group
- Page-Header
- Page-Footer
- Image
- Section-Header
- Table
- Text
- Complex-Block
- Code-Block
- Form
- Table-Of-Contents
- Figure
- Chemical-Block
- Diagram
- Bibliography
- Blank-Page

Only use these tags ['math', 'br', 'i', 'b', 'u', 'del', 'sup', 'sub', 'table', 'tr', 'td', 'p', 'th', 'div', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'ul', 'ol', 'li', 'input', 'a', 'span', 'img', 'hr', 'tbody', 'small', 'caption', 'strong', 'thead', 'big', 'code', 'chem'], and these attributes ['class', 'colspan', 'rowspan', 'display', 'checked', 'type', 'border', 'value', 'style', 'href', 'alt', 'align', 'data-bbox', 'data-label'].

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural.
```

`OCR_PROMPT` (`prompt_type="ocr"`):

```text
OCR this image to HTML.

Only use these tags ['math', 'br', 'i', 'b', 'u', 'del', 'sup', 'sub', 'table', 'tr', 'td', 'p', 'th', 'div', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'ul', 'ol', 'li', 'input', 'a', 'span', 'img', 'hr', 'tbody', 'small', 'caption', 'strong', 'thead', 'big', 'code', 'chem'], and these attributes ['class', 'colspan', 'rowspan', 'display', 'checked', 'type', 'border', 'value', 'style', 'href', 'alt', 'align', 'data-bbox', 'data-label'].

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural.
```

Both prompts are multi-line, and some sentences are separated by two spaces. Keep the text as is.

### Images and sampling

- **Resolution:** PDF pages are rendered at 192 DPI, or higher if needed to make the shorter side
  of the page at least 1,024 pixels. Image files are upscaled so their shorter side is at least
  1,536 pixels. (`IMAGE_DPI`, `MIN_PDF_IMAGE_DIM` and `MIN_IMAGE_DIM` in `chandra/settings.py`.)
- **Size sent to the model:** every image is then resized to at most 3072 × 2048 pixels in area
  (6,291,456 pixels) and at least 1792 × 28, with both sides rounded to multiples of 28, keeping the
  aspect ratio (`chandra/model/util.py:scale_to_fit`). It's sent as a PNG.
- **Sampling:** greedy (`temperature=0`, `top_p=0.1`), with `max_tokens` 12,384
  (`MAX_OUTPUT_TOKENS`).
- **Retries:** when the output ends in a repeated sequence, or the request fails, the package
  retries up to 6 times (`MAX_VLLM_RETRIES`) with `top_p=0.95` and the temperature raised by 0.2
  each time, up to 0.8. It waits 2, 4, 6 ... seconds before retrying a failed request. The repeat
  check is `chandra/model/util.py:detect_repeat_token`.
- **Structured output:** none. The package doesn't constrain the output with a schema or grammar.

## Parse the output

With `OCR_LAYOUT_PROMPT`, the model returns HTML: one top-level `div` per layout block, in reading
order, with its label and bounding box:

```html
<div data-bbox="102 64 590 98" data-label="Section-Header">...</div>
<div data-bbox="102 110 898 402" data-label="Text">...</div>
```

`data-bbox` is `x0 y0 x1 y1`, normalized to 0–1000. Multiply by the image width or height and divide
by 1000 to get pixels. The labels are the ones listed in the prompt. Math is in `<math>` tags as
KaTeX-compatible LaTeX (`display="block"` for block math), and tables use `colspan` and `rowspan`.

`chandra-ocr` parses this for you, and needs only light dependencies (no torch) unless you install
the `hf` extra:

```python
from PIL import Image
from chandra.output import parse_markdown, parse_html, parse_chunks

image = Image.open("page.png")
markdown = parse_markdown(raw)       # Markdown
html = parse_html(raw)               # cleaned HTML, one div per block
chunks = parse_chunks(raw, image)    # [{"bbox": [x0, y0, x1, y1] in pixels, "label": ..., "content": ...}]
```

`parse_markdown` and `parse_html` leave out page headers and footers unless you pass
`include_headers_footers=True`, and keep images unless you pass `include_images=False`.
`parse_chunks` keeps every block.

Pass the image you sent to the model to `parse_chunks`, so the boxes are in its pixels. The parsers
sanitize the HTML first: they remove script, style and iframe tags, `on*=` handlers and
`javascript:` URLs. `Blank-Page` blocks are dropped.
