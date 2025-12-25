# SL1 — Installation

Install system dependencies (ffmpeg binary must be available). On Debian/Ubuntu:

```bash
sudo apt update
sudo apt install ffmpeg libsndfile1
```

Install Python deps (optional — may require additional system tooling):

```bash
python -m pip install -r requirements_pip.txt
```

Run the utility:

```bash
python utils/pipeline_utils.py /path/to/your/video.mp4
```