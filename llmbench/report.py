"""Generate one portable HTML file from saved benchmark runs."""
from importlib.resources import files
import json
import re
from pathlib import Path

from .stability import RESAMPLES, comparisons
from .pairing import paired_comparisons
from .references import attach, load_run, run_identity, source_label


def generate(inputs, output):
    target = Path(output)
    sources = []
    for item in inputs:
        path = Path(item)
        sources.append((path / "run.json" if path.is_dir() else path).resolve())
    versions = {}
    for path in dict.fromkeys(sources):
        run = load_run(path)
        key = json.dumps(run_identity(run), sort_keys=True)
        if key not in versions or run.get("rescore"):
            versions[key] = (run, path)
    runs = [attach(run, source_label(path, target)) for run, path in versions.values()]
    data = json.dumps(runs, ensure_ascii=True).replace("<", "\\u003c")
    paired = json.dumps(paired_comparisons(runs), ensure_ascii=True).replace("<", "\\u003c")
    template = files("llmbench").joinpath("report_template.html").read_text(encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    analyses = json.dumps([comparisons(run) for run in runs], ensure_ascii=True).replace("<", "\\u003c")
    values = {"PAIR_DATA": paired, "BENCHMARK_DATA": data,
              "STABILITY_DATA": analyses, "RESAMPLES": str(RESAMPLES)}
    rendered = re.sub(r"/\*(PAIR_DATA|BENCHMARK_DATA|STABILITY_DATA|RESAMPLES)\*/", lambda marker: values[marker[1]], template)
    target.write_text(rendered, encoding="utf-8")
