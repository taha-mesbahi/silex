# Project and third-party materials

Silex is an independent implementation. The model weights are downloaded separately from their respective publishers. The presets and pinned revisions are listed in the [preset manifest](src/presets.json).

- [HuggingFaceTB / SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [MLX Community / Qwen2.5-0.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit)
- [MLX Community / Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)
- [MLX Community / Qwen3 8B](https://huggingface.co/mlx-community/Qwen3-8B-4bit)
- [MLX Community / Qwen3 14B](https://huggingface.co/mlx-community/Qwen3-14B-4bit)
- [MLX Community / Qwen3 32B](https://huggingface.co/mlx-community/Qwen3-32B-4bit)
- [MLX Community / Qwen3 30B A3B Instruct 2507](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit)

The mixed precision policy was inspired by the idea of keeping selected layers at higher precision. It implements a separate weight-error heuristic. [Unsloth](https://github.com/unslothai/unsloth), [oMLX](https://github.com/jundot/omlx) and [Herbert](https://github.com/xigh/herbert-rs) are independent projects. [MLX-LM](https://github.com/ml-explore/mlx-lm) is used only by the optional comparison script.

The web client bundles the Latin subset of [Space Grotesk](https://github.com/floriankarsten/space-grotesk) via Fontsource Variable 5.3.1. See [the SIL Open Font License](web/OFL.txt).

Rust dependencies are pinned in `Cargo.lock`. The packaging script collects package metadata and available license files into `THIRD_PARTY.txt` inside the binary archive.
