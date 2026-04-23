# Same-Person Multi-Scene Generator

Production-style pipeline to generate multiple photorealistic images of the same person from a single selfie using:

- SDXL base model
- InstantID for identity preservation
- InsightFace for face embedding extraction
- OpenPose ControlNet for body pose control

## Project structure

```text
project/
├── main.py
├── pipeline/
│   ├── identity.py
│   ├── generator.py
│   ├── pose.py
│   ├── prompts.py
│   └── utils.py
├── models/                  # auto-downloaded by HuggingFace cache
├── inputs/
│   └── selfie.jpg
├── outputs/
│   └── generated_images/
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip uninstall -y torch torchvision torchaudio
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
pip install -r requirements.txt
```

## GPU preflight check

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Expected: CUDA availability should be `True`.

## Run

```bash
python main.py --input inputs/selfie.jpg --output outputs/generated_images --seed 1234
```

## Run with selfie + scene (recommended for exact scene control)

```bash
python main.py \
  --input inputs/selfie.jpg \
  --scene inputs/scene.jpg \
  --scene-output outputs/generated_images/scene_result.png \
  --seed 1234
```

## Output files

The script creates:

- `outputs/generated_images/airport.png`
- `outputs/generated_images/railway_station.png`
- `outputs/generated_images/bus_stand.png`
- `outputs/generated_images/cafeteria.png`
- `outputs/generated_images/office.png`
- `outputs/generated_images/street.png`
- `outputs/generated_images/shopping_mall.png`
- `outputs/generated_images/park.png`
- `outputs/generated_images/gym.png`
- `outputs/generated_images/restaurant.png`

All outputs are exported as 4K vertical images (`2160x3840`) with full-body framing intent.

## Notes

- GPU with CUDA is required for practical runtime and quality.
- InstantID artifacts are auto-downloaded from Hugging Face.
- OpenPose SDXL checkpoint is used by default with fallback to SD1.5 OpenPose if needed.
- If you get a CUDA driver mismatch error, reinstall torch with the `cu128` command shown above.
