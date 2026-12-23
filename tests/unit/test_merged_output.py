import re
from unittest.mock import patch

import pytest
from PIL import Image

from chandra.model import BatchInputItem, GenerationResult, InferenceManager
from chandra.scripts.cli import save_merged_output


@pytest.mark.parametrize("paginate", [False, True])
def test_identical_page_layouts_keep_distinct_crops(tmp_path, paginate):
    raw = '<div data-label="Image" data-bbox="[0, 0, 1000, 1000]"><img/></div>'
    pages = [
        BatchInputItem(Image.new("RGB", (64, 48), color)) for color in ("red", "blue")
    ]
    with patch(
        "chandra.model.generate_vllm", return_value=[GenerationResult(raw, 20)] * 2
    ):
        results = InferenceManager().generate(pages)

    save_merged_output(tmp_path, "slides.pdf", results, paginate_output=paginate)

    output = tmp_path / "slides"
    markdown = (output / "slides.md").read_text(encoding="utf-8")
    html = (output / "slides.html").read_text(encoding="utf-8")
    names = re.findall(r'<img src="([^"]+)"', html)
    assert len(set(names)) == 2
    assert names[0] == next(iter(results[0].images))
    assert re.findall(r"!\[\]\(([^)]+)\)", markdown) == names
    for name, channel in zip(names, [0, 2]):
        with Image.open(output / name) as crop:
            assert crop.getpixel((10, 10))[channel] > 240
