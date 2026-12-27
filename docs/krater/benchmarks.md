# Benchmarks

## Setup

| | |
| --- | --- |
| GPU | Radeon RX 7900 XTX 24 GB, stock settings, Adrenalin 26.12.1 |
| CPU and RAM | Ryzen 7 9800X3D, 64 GB DDR5-6400 |
| System | Windows 11 Pro |
| Date | December 2026 |
| Method | One request at a time, 128K context, timed at the client over the streamed reply |

| Model | Krater | llama.cpp |
| --- | --- | --- |
| Qwen4-35B-A3B | NVFP4, DFlash 2 | UD-IQ4_XS, MTP |
| Mistral 5 Nano 95B-A7B | MXFP4, MTP/EAGLE-3 | MXFP4, no drafter (slower with one) |
| Muse Glimmer 1.5 30B Heretic | NVFP4, DFlash 2 | Q4_K_M, DFlash 2 |

For Qwen4 and Muse Glimmer the quantization formats differ, which may account for part of the difference.

## Generation

| Model | llama.cpp (tok/s) | Krater (tok/s) | Speedup |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 145 | 370 | 2.5x |
| Mistral 5 Nano 95B-A7B | 34 | 160 | 4.7x |
| Muse Glimmer 1.5 30B | 73 | 108 | 1.5x |

Qwen4 and Mistral are averages over the six tasks in `krater\bench.py`, 400 tokens each. Muse Glimmer is an average over a separate set of 14 tasks; the six tasks of `bench.py` give about 125 tok/s.

With speculative decoding, speed depends on how predictable the output is. Qwen4 by task:

| Task | llama.cpp (tok/s) | Caldera (tok/s) | Krater (tok/s) |
| --- | ---: | ---: | ---: |
| Editing a file | 219 | 440 | 756 |
| New code | 181 | 300 | 462 |
| JSON | 169 | 330 | 421 |
| Reasoning | 124 | 196 | 299 |
| Prose | 109 | 178 | 273 |

The Caldera figures are from commit `b1a4e80`, the version Krater is based on.

## Prompt processing

Prompt of about 25K tokens:

| Model | llama.cpp (tok/s) | Krater (tok/s) | Speedup | TTFT llama.cpp | TTFT Krater |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 3,077 | 7,250 | 2.4x | 8.7 s | 3.7 s |
| Mistral 5 Nano 95B-A7B | 800 | 4,610 | 5.8x | 31.8 s | 5.3 s |
| Muse Glimmer 1.5 30B | 1,012 | 1,539 | 1.5x | 24.9 s | 16.4 s |

Caldera `b1a4e80` processes the Qwen4 prompt at 7,196 tok/s.

## Quality

- **Qwen4:** the optimized kernels change the loss by +0.0007 ± 0.0009 nats per token over 40K tokens, which is within measurement error. The reference is an earlier build of the same engine; there is no comparison with llama.cpp.
- **Mistral 5 Nano:** KL divergence from llama.cpp is about 0.02.

## Demo

In the [demo video](demo.mp4), both engines run Qwen4 with the same prompt in real time. Krater generates 9,513 tokens in 21.9 s and llama.cpp 9,288 tokens in 53.7 s.

## Reproducing

```powershell
.venv\Scripts\python.exe krater\bench.py qwen4-128k
```

The script works with any OpenAI-compatible server through `--url`. Close other programs that use the GPU before the model loads. When not all Qwen4 experts fit in VRAM, the server prints a note and generation drops to about 300 tok/s.
