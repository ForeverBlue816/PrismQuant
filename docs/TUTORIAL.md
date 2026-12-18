# PrismQuant tutorial

Run a text completion with Qwen3-0.6B-Base, then try your own prompts or
measure how rotation changes INT4 error on a small tensor. The sample
outputs below come from CPU runs with the reference implementation.

| Goal | Where to start |
| --- | --- |
| Try PrismQuant without downloading weights | [Install and check the rotation](#1-install-and-check-the-rotation) |
| Run a released model | [First completion](#2-generate-text) · [Python](#3-reuse-the-model-in-python) · [Batch prompts](#4-return-only-the-new-tokens) |
| Use another checkpoint or work offline | [Model selection](#5-choose-a-checkpoint) · [Offline use](#6-run-offline) |
| Experiment with your own activations | [Compare INT4 errors](#7-compare-int4-errors) |
| Fix a failed run | [Troubleshooting](#troubleshooting) |

## 1. Install and check the rotation

Use Python 3.10 or newer. All examples can run on CPU. From a Bash shell,
create and activate a virtual environment.

```bash
git clone --depth 1 https://github.com/ForeverBlue816/PrismQuant.git
cd PrismQuant
python3 -m venv .venv
source .venv/bin/activate
```

For GPU inference, install a CUDA-compatible build of PyTorch 2.x (2.8 or
newer) in this environment first. Then install PrismQuant and list the
available models.

```bash
python -m pip install -e .
prismquant models
```

The first column lists the model keys accepted by `--model`. To check the
installation without any model downloads, run the [rotation example](../examples/rotation.py).

```bash
python examples/rotation.py
```

```text
Relative round-trip error: 1.2010181649202423e-07
Quantized shape: torch.Size([16, 256]) Metadata: torch.float16 torch.float16
```

The first line measures how closely the inverse rotation recovers the input
**before quantization**. Expect a value near zero. [Step 7](#7-compare-int4-errors)
measures the error after quantization.

## 2. Generate text

Start with the smallest release. The first run needs an internet connection
and about **3 GB of disk space** for the model files. The loader fetches
the selected PrismQuant weights and rotation factors (about 1.77 GB), then
the matching Qwen base model and tokenizer (about 1.20 GB).

```bash
prismquant generate --model qwen3_0.6b_base --device cpu \
  --prompt "The capital of France is" --max-new-tokens 8
```

```text
The capital of France is Paris. The capital of Germany is Berlin
```

The output includes the original prompt. `--max-new-tokens` limits only the
continuation. These are **base models**, so start a sentence you want the
model to finish. Try replacing the prompt with `"A neural network is"`.
For an NVIDIA GPU with a working CUDA installation, change `--device cpu`
to `--device cuda`.

## 3. Reuse the model in Python

Load the model once and try several prompts. The first line of output
identifies the checkpoint, which is useful when comparing runs.

```python
import torch
from prismquant import load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
loaded = load_model("qwen3_0.6b_base", device=device)
try:
    print(loaded.metadata["checkpoint"])
    for prompt in ["The capital of France is", "The capital of Japan is"]:
        print(loaded.generate(prompt, max_new_tokens=8))
finally:
    loaded.close()
```

```text
gptq_nar_kmax_seed0_g128_asym
The capital of France is Paris. The capital of Germany is Berlin
The capital of Japan is Tokyo. The capital of China is Beijing
```

`loaded.generate()` uses greedy decoding and a KV cache by default. Exact
wording can vary across devices and library versions. Call `loaded.close()`
after the last prompt to remove the runtime hooks. Load a fresh instance
before generating again.

## 4. Return only the new tokens

After step 2, run this example from the same environment. It processes two
prompts in one batch using the cached files.

```python
import torch
from prismquant import load_model

prompts = ["The capital of France is", "Japan's capital is"]
device = "cuda" if torch.cuda.is_available() else "cpu"
loaded = load_model("qwen3_0.6b_base", device=device, local_files_only=True)
try:
    inputs = loaded.tokenizer(prompts, padding=True, return_tensors="pt")
    inputs = inputs.to(loaded.model.get_input_embeddings().weight.device)
    width = inputs["input_ids"].shape[1]
    outputs = loaded.model.generate(
        **inputs, max_new_tokens=8, do_sample=False, use_cache=True,
        pad_token_id=loaded.tokenizer.pad_token_id,
    )
    answers = loaded.tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True)
    for prompt, answer in zip(prompts, answers):
        print(prompt, "→", answer.strip())
finally:
    loaded.close()
```

```text
The capital of France is → Paris. The capital of Germany is Berlin
Japan's capital is → Tokyo. The capital of Japan is Tokyo
```

The tokenizer pads shorter prompts on the left. Both continuations begin
at the **padded input width**, so `outputs[:, width:]` removes the entire
prompt from every row before decoding.

## 5. Choose a checkpoint

A **model key** identifies the base model. A **checkpoint** selects a
quantization and rotation variant for that model. To see all variants,
run `prismquant models --json`. To inspect one entry without downloading
weights, use Python.

```python
from prismquant import list_models

spec = list_models()["qwen3_0.6b_base"]
print(spec["base_model"])
print(spec["default_checkpoint"])
print(*spec["checkpoints"], sep="\n")
```

For this model, `gptq_nar_kmax_seed0_g128_asym` is the default. To pin it
explicitly, use the exact name from the catalog.

```bash
prismquant download --model qwen3_0.6b_base \
  --checkpoint gptq_nar_kmax_seed0_g128_asym
```

This prints the snapshot directory. For a different variant, pass the same
`--checkpoint` to `generate` or use `checkpoint=...` in `load_model()`.
Downloading a variant leaves the default selection unchanged.

To switch models, replace `qwen3_0.6b_base` in step 2 with another key from
`prismquant models`. Check the [memory guidance](models.md#what-is-stored-and-computed)
first. The W4A4KV4 reference runtime keeps weights and the KV cache in
floating-point tensors, so allow space for the full compute precision.

## 6. Run offline

**Run step 2 online once for each model and variant you plan to use.**
`prismquant download` alone fetches the PrismQuant files. The first
`generate` call also caches the base weights, configuration and tokenizer.
Repeat the command with local files only to check that the cache is complete.

```bash
prismquant generate --model qwen3_0.6b_base --device cpu \
  --prompt "The capital of France is" --max-new-tokens 8 \
  --local-files-only
```

To choose a cache location, add `--cache-dir "$HOME/prismquant-cache"` to
both the online and offline commands. In Python, use the same path with
`cache_dir` and set `local_files_only=True` for the offline run. If you have
separate model directories, see [loading from local paths](models.md#download-and-generate).

## 7. Compare INT4 errors

This CPU example makes one channel much larger than the others to show
how rotation affects quantization. It fits the rotation on 512 rows and
tests both methods on the same 32 unseen rows. You can run it without
model weights.

```python
import torch
from prismquant import dynamic_asym_int4, fit_rotation

torch.manual_seed(0)
samples = torch.randn(544, 256)
samples[:, 0] *= 20
calibration, x = samples[:512], samples[512:]

rotation = fit_rotation(calibration, rank=2, group_size=128)
signs = torch.ones(x.shape[-1], device=x.device)
plain, _, _, _ = dynamic_asym_int4(x, 128)
rotated = rotation.apply(x, signs)
qdq, scale, offset, codes = dynamic_asym_int4(rotated, 128)
restored = rotation.transpose(qdq, signs)

print(f"Direct INT4 MSE:  {(plain - x).square().mean().item():.5f}")
print(f"Rotated INT4 MSE: {(restored - x).square().mean().item():.5f}")
```

```text
Direct INT4 MSE:  0.06128
Rotated INT4 MSE: 0.00947
```

Both errors compare reconstructed values with the original input. On this
synthetic sample, rotation reduced mean squared error. The effect depends
on the activation distribution.

To try your own data, replace `calibration` and `x` with two float32 tensors
of shape `[rows, channels]` from the same layer on the same device. With
groups of 128, the channel count must be divisible by 128 and `rank` must
be between 1 and `channels // 128`. For wide layers, allow extra memory
for the `channels × channels` float64 matrix used by the [rotation fitter](method.md).

## Troubleshooting

| Symptom | What to try |
| --- | --- |
| `prismquant: command not found` | Activate the environment from step 1 and run `python -m prismquant models`. |
| `CUDA is unavailable` | Pass `--device cpu` or `device="cpu"` with the 0.6B model. |
| Missing files offline | Run generation online with the same model, checkpoint and cache directory, then retry with `--local-files-only`. |
| Transformers cannot load the PrismQuant repository | Use `prismquant.load_model()`. It combines the PrismQuant files with the matching base model. |
| Out of memory | Start with 0.6B and a single short prompt. For multiple GPUs, see [device placement](models.md#what-is-stored-and-computed). |

[Back to the README](../README.md) · [Model guide](models.md) · [Technical guide](method.md) · [Reproduction](reproduction.md)
