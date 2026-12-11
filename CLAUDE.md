# CLAUDE.md

Guidance for Claude Code when working in this repository. The README is the full reference
for what the app does (the nine post-YOLO methods, the settings, the saved output). This file
covers what you need to set up, check and change the code safely.

## What this is

CNN + VLM Based Descriptor is a Python desktop app (Tkinter) that compares VLM-based decision
making with conventional AI. A YOLO26 detector (Ultralytics) finds objects in a camera frame,
image or video. One of four descriptor types then turns the detections into "Take Action" or
"No Action" with an explanation: a local vision VLM (`lfm3-vl:2b-q4_K_M` through Ollama), six
search algorithms, inference by enumeration, or twelve rule-based robot action plans.

## Commands

Run everything from the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt   # exact tested versions
./Run_CNN_VLM_Based_Descriptor.sh     # graphical launcher: checks the setup, opens the app
python3 setup_descriptor.py           # downloads and verifies the default Ollama model
```

- `requirements-lock.txt` was made with `pip freeze` on Linux x86_64 with Python 3.14 and
  PyTorch 2.12.0 built for CUDA 13.0. On another system, install a `torch` and `torchvision`
  build that fits the computer first, then `requirements.txt`.
- The launcher needs Python 3.10 or later with Tk. `launcher.py` has its own environment
  check (PyTorch, OpenCV, Ultralytics 8.4.56 or newer). It uses `.venv` unless it has built
  another environment in `.environments/`, and it starts `main.py` with that Python.
- There is no test folder. The checks are written inside `.github/workflows/checks.yml`,
  which runs on every push and pull request with Python 3.12: a syntax check, then one long
  script under `xvfb-run` that checks the window layouts, the grounding rules, the six
  searches, the probability arithmetic, the twelve robot plans and the saved output.
- The README gives the syntax check to run locally:
  `python3 -m compileall -q cnn_vlm_based_descriptor main.py launcher.py setup_descriptor.py`
  and `bash -n Run_CNN_VLM_Based_Descriptor.sh`.

## Where things are

- `Run_CNN_VLM_Based_Descriptor.sh`, `launcher.py`: the launcher (setup, repair, device).
  `main.py` is the entry point of the app.
- `cnn_vlm_based_descriptor/`: the GUI (`app.py`), the YOLO engine (`engine.py`), settings
  (`config.py`), cameras, recording and the same-frame comparison.
- `cnn_vlm_based_descriptor/algorithms/`: the post-YOLO methods in `vlm/`, `search/`,
  `probability/` and `robot_plans/`, with common code in `shared/`. `factory.py` selects a
  client, and every client has `describe(frame, records)`. The README's "Code organization"
  section describes each file in one line.
- `Reports/Post_YOLO_Evaluation/`: the evaluation report (PDF), its data files, and the
  script that draws its visual pages.

## Things to know before changing code

- **Model weights are not committed.** `.gitignore` ignores everything in `Models/` except
  `.gitkeep`, and all `*.pt`, `*.onnx` and `*.gguf` files. YOLO checkpoints download into
  `Models/` on first use. The Ollama model (about 1.5 GB) goes into `Models/ollama/`.
- **The VLM is local only.** VLM mode needs Ollama installed. The app starts its own Ollama
  service on loopback port 11435. `transport.py` in `algorithms/vlm/` accepts loopback
  servers only and `config.py` rejects cloud models. No API key is used. Do not add a cloud
  endpoint.
- **The VLM client has two code paths.** `client.py` in `algorithms/vlm/` treats `qwen3-vl:`
  tags separately (thinking prefill, raw generation for the explanation, 4,096-token context).
  Every other model, including the default, uses the chat endpoint with a 2,048-token context.
  The workflow checks both paths.
- **CI runs without PyTorch.** The workflow installs only Pillow, NumPy and
  `opencv-python-headless`, then imports the launcher, the app and every module under
  `algorithms/`. Keep `torch` and `ultralytics` imported inside functions, as in `engine.py`.
- **The workflow asserts exact names and numbers**, such as the 80 labels in
  `scene_model.json` (in `algorithms/shared/`), the 12 robot-plan rules, the method names in
  `methods.py` and the saved field names. If you change one on purpose, change its check too.
- **The evaluation report is a record.** The files in `Reports/Post_YOLO_Evaluation/` hold
  measurements of commit `61c9a7f`, whose VLM was `qwen3-vl:2b`. Do not edit the numbers by
  hand. The script that redraws pages 7 to 12 needs `reportlab` and `pypdf`, which are not in
  the requirements files.
- **Local files stay out of git:** `settings.json`, `launcher_settings.json`, `outputs/`,
  `.environments/`, `.runtime/`, `.ultralytics/`, logs and recordings.
- **Defaults assume a GPU and a webcam.** `RunConfig` in `config.py` defaults to device
  `cuda:0` and webcam source `0`. The launcher writes the chosen device to `settings.json`.
- **License.** The repository has no license file. The README notes that Ultralytics code
  and models have their own AGPL-3.0 or enterprise terms.

## Writing style

Every Python file starts with a docstring that says what the file is for. The README states
limits, defaults and what was measured; when behavior changes, update the matching section.
Commit subjects are in the imperative and sentence case with no prefix, for example
"Normalize evaluation CSV line endings".
