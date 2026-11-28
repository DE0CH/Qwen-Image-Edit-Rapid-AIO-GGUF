"""CPU-only regression tests: no credentials, GPU or model download required."""
import ast
import os
import random
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

def load_function(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]

validate = load_function("modal_app.py", "_validated", {"random": random, "MAX_SEED": 2**31-1})
edit = load_function("common/inference.py", "run_edit", {"os": os, "MAX_IMAGES_IN": 3, "MAX_IMAGES_OUT": 4, "MAX_STEPS": 50})

class FakeImage:
    def convert(self, mode):
        assert mode == "RGB"
        return self

class FakeGenerator:
    def __init__(self, device):
        assert device == "cpu"
    def manual_seed(self, seed):
        self.seed = seed
        return self

class FakePipe:
    def __init__(self):
        self.calls = []
    def enable_lora(self):
        self.calls.append(True)
    def disable_lora(self):
        self.calls.append(False)
    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return types.SimpleNamespace(images=[FakeImage()] * kwargs["num_images_per_prompt"])

class RegressionTests(unittest.TestCase):
    def test_defaults(self):
        p = validate({"prompt": " add circle ", "images": ["abc"]})
        self.assertEqual(p["prompt"], "add circle")
        self.assertEqual(p["num_inference_steps"], 4)
        self.assertTrue(p["portrait_enhancement"])

    def test_explicit_false_and_seed_zero(self):
        p = validate({"prompt": "circle", "images": ["abc"], "portrait_enhancement": False, "seed": 0})
        self.assertFalse(p["portrait_enhancement"])
        self.assertEqual(p["seed"], 0)

    def test_reject_malformed_inputs(self):
        for payload in [None, {}, {"prompt": 1, "images": ["abc"]}, {"prompt": " ", "images": ["abc"]},
                        {"prompt": "x", "images": [None]}, {"prompt": "x", "images": ["a"] * 4},
                        {"prompt": "x", "images": ["a"], "portrait_enhancement": "false"}]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate(payload)

    def test_limits(self):
        p = validate({"prompt": "x", "images": ["abc"], "num_images": 999, "num_inference_steps": 999})
        self.assertEqual((p["num_images"], p["num_inference_steps"]), (4, 50))

    def test_adapter_switch_and_inference_arguments(self):
        pipe = FakePipe()
        modules = {"torch": types.SimpleNamespace(Generator=FakeGenerator),
                   "common.imgcodec": types.SimpleNamespace(limit_size=lambda image: image)}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"LORA_REPO": "test/adapter"}):
            for enabled in (True, False, True):
                outputs = edit(pipe, [FakeImage()] * 4, "circle", seed=7, portrait_enhancement=enabled)
                self.assertEqual(len(outputs), 1)
                self.assertEqual(len(pipe.kwargs["image"]), 3)
                self.assertEqual(pipe.kwargs["generator"].seed, 7)
                self.assertEqual(pipe.kwargs["num_inference_steps"], 4)
        self.assertEqual(pipe.calls, [True, False, True])

    def test_no_adapter(self):
        pipe = FakePipe()
        modules = {"torch": types.SimpleNamespace(Generator=FakeGenerator),
                   "common.imgcodec": types.SimpleNamespace(limit_size=lambda image: image)}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {"LORA_REPO": ""}):
            edit(pipe, [FakeImage()], "circle")
        self.assertEqual(pipe.calls, [])

if __name__ == "__main__":
    unittest.main()
