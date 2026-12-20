import argparse
from contextlib import redirect_stdout, ExitStack
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from llmbench import matched, persian, planning, quality, retrieval
from llmbench.__main__ import bench, embed_batches
from llmbench.references import attach, records
from llmbench.runtime import WorkerError


class Fake:
    placement = {"placement": "cpu"}
    load_seconds = .05
    samples = []
    abort = False

    def __init__(self, _binary, model, settings, log, **kwargs):
        self.settings = settings
        self.model = model

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def check(self):
        pass

    def complete(self, prompt, **kwargs):
        if len(self.calls) == self.stop_at:
            raise KeyboardInterrupt
        self.calls.append(prompt)
        return {"output": "wrong", "stop_reason": "eos", "output_tokens": 1}

    def embed(self, texts, keep_vectors):
        return {"vectors": [[1., float(sum(map(ord, text)))] for text in texts]}


class P3(unittest.TestCase):
    def test_exact_paired_search_and_negative_margin(self):
        lookup = {}
        for i, pair in enumerate(retrieval.PAIRS):
            for inputs in pair:
                for j, text in enumerate(inputs):
                    lookup[text] = i, (0 if j <= 2 else j-2)
        def oracle(_, texts):
            out = []
            for t in texts:
                i, kind = lookup[t]
                v = [0.] * (len(retrieval.PAIRS)+1)
                v[i] = 1. if kind < 2 else -1.
                v[-1] = .25 if kind == 1 else 0
                out.append(retrieval.unit(v))
            return out
        result = retrieval.challenge(None, True, oracle)
        self.assertEqual(len(result["queries"]), 96)
        for group in result["directions"]:
            self.assertEqual((group["ndcg5"], group["both_hit"], group["recall5"]), (1,1,1))
        record = retrieval.rank([1.], [[.3],[.1],[.8]], [2,1,0])
        self.assertLess(record["margin"], 0)
        self.assertEqual(record["rank"], 2)
        self.assertLess(record["ndcg5"], 1)
        self.assertEqual(retrieval.rank([1.], [[1.],[1.],[0.]], [2,0,1])["rank"], 2)
        with self.assertRaises(WorkerError):
            retrieval.rank([1.], [[1.],[1.]], [2,0])
        for bad in ([0.,0.], [float("inf")], [float("nan")], []):
            with self.assertRaises(WorkerError):
                retrieval.unit(bad)

    def test_matched_counterparts(self):
        for i, (category, prompt, key) in enumerate(quality.fixtures(matched.VERSION), 4):
            self.assertEqual(persian.GENERATION_CASES[i-1][0], category)
            self.assertIn(prompt, quality.with_examples(category, prompt, key, quality.FEW, suite=matched.VERSION))
        self.assertEqual(i, 15)

    def test_persian_cutoff_ties(self):
        models = []
        for i, name in enumerate("abcde"):
            cases = [dict(id=j, profile=quality.ZERO, executed=True, passed=j<=min(i,3)) for j in range(1,17)]
            models.append(dict(metadata={"id": name}, status="completed",
                               persian_quality=dict(scope="quick", cases=cases)))
        ranks = quality.quality_shortlist(models, quality.ZERO, 3, True)["rankings"]
        self.assertEqual(ranks[3]["leaders"], ["c","d","e"])
        self.assertEqual(quality.quality_shortlist(models, quality.ZERO, 1, True)["rankings"][3]["leaders"], ["d","e"])

    def test_context_and_transient(self):
        worker = Fake(None, {}, {"context": 19, "tokens": 5}, None)
        worker.token_count = len
        self.assertEqual(planning.fit_long(worker,"1234\n1234\n1234\nend"), ("1234\n1234\nend",2))
        tries = []
        def request():
            tries.append(1)
            if len(tries) == 1:
                raise TimeoutError
            return 7
        self.assertEqual(planning.transient(worker, request), 7)
        self.assertEqual(worker.transport_retries, 1)

    def test_resume_preflight_and_duplicates(self):
        with TemporaryDirectory() as root, ExitStack() as stack:
            name = Path(root) / "one.gguf"
            name.write_bytes(b"fixture")
            models = [dict(id=i, paths=[str(name)], size_bytes=7, task="generation", chat_template=True)
                      for i in ("one", "alias")]
            args = argparse.Namespace(mode="cpu", context=1024, tokens=128, batch=512, threads=1,
                 consecutive=2, independent=2, reserve_gib=3, timeout=180, quality=True, speed=False,
                 code_tokens=256, quality_profile="paired", quality_scope="shortlist", gpu_layers="auto",
                 gpu_reserve_mib=512, cancel_file=None, events=False, runtime=None, directory=root, model=[],
                 model_id=[], out=str(Path(root)/"out"), persian=True, preflight_only=True)
            for key, value in (("scan",models),("hardware.find_runtime","test"),("compatibility.version","v1"),
                               ("hardware.inventory",{}),("hardware.memory",{"available": 10**10}),
                               ("hardware.admission",(1,None))):
                stack.enter_context(patch("llmbench.__main__."+key, return_value=value))
            stack.enter_context(patch("llmbench.__main__.Worker", Fake))
            Fake.calls, Fake.stop_at = [], 7
            buf = stack.enter_context(redirect_stdout(StringIO()))
            self.assertEqual(bench(args),0)
            self.assertEqual(json.loads(buf.getvalue())["eligible"],1)
            self.assertFalse(Fake.calls)
            args.preflight_only = False
            with self.assertRaises(KeyboardInterrupt):
                bench(args)
            file = Path(args.out)/"run.json"
            original = file.read_bytes()
            args.resume = True
            args.context *= 2
            with self.assertRaisesRegex(ValueError, "original settings"):
                bench(args)
            args.context //= 2
            name.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Model changed"):
                bench(args)
            self.assertEqual(file.read_bytes(),original)
            name.write_bytes(b"fixture")
            Fake.stop_at = 100
            with self.assertRaises(KeyboardInterrupt):
                bench(args)
            Fake.stop_at = None
            self.assertEqual(bench(args),0)
            data = json.loads(file.read_bytes())
            self.assertEqual(data["models"][1]["status"],"skipped")
            self.assertEqual(len(Fake.calls), 2*(48+82+12))
            self.assertEqual(len(set(Fake.calls)),len(Fake.calls))
            self.assertEqual(len({r["test_ref"]["id"] for r in records(attach(data,"test"))}),len(Fake.calls))
            self.assertEqual(bench(args),0)
            self.assertEqual(len(Fake.calls),284)
