# Parkline — Smart Parking Monitor

Parkline reads a local lot photo or video and shows which stalls are open, occupied, or unknown. The dashboard runs on this computer at http://127.0.0.1:8765.

## What it does

1. Choose a lot photo or video.
2. Tell Parkline where the stalls are. Draw each painted row, or let auto-detect or AI detect propose the boxes.
3. Parkline scores every stall from the amount of edge detail inside it.
4. The dashboard draws those stalls on the frame and lists the counts.

A still image is scored once. A video is scored while it plays. `--replay` loops the video and labels that run as replay. Without `--replay`, the video plays through once and keeps the last result.

The server still starts when no file is selected. A camera path is refused, so a missing webcam does not stop the dashboard.

## Layout

```
app.py                      # start the dashboard
parkline/config.py          # paths, saved settings, and .env loading
parkline/inputs.py          # local image and video selection
parkline/spaces.py          # stall rows, boxes, and saved maps
parkline/detector.py        # painted-line finding and occupancy
parkline/vision.py          # Groq stall detection
parkline/vision_straight.py # overhead rectangular stalls
parkline/vision_angled.py   # side-view parallelogram stalls
parkline/server.py          # local HTTP server
parkline/files.py           # JSON and JPEG writes through a temporary file
parkline/publish.py         # latest-status writer
web/                        # dashboard
data/                       # your images and videos
runtime/                    # saved spaces, settings, frames, and status
tests/                      # workflow tests
```

## Setup

Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put lot files in `data/`.

| Kind | Extensions |
| --- | --- |
| Image | `.jpg` `.jpeg` `.png` `.bmp` `.webp` |
| Video | `.mp4` `.avi` `.mov` `.mkv` `.webm` `.m4v` |

## Run

```bash
python app.py
```

Open http://127.0.0.1:8765 and choose a file, or pass one on the command line:

```bash
python app.py --input data/parking_video.mp4
python app.py --input data/parking_video.mp4 --replay
python app.py --input path/to/lot.png
python app.py --host 127.0.0.1 --port 8765
```

`python -m parkline` starts the same server. The default bind address is `127.0.0.1`, and changes to the lot are accepted only from this computer.

## Dashboard

### Lot file

- Pick a file from `data/`, or paste a path. If `samples/parking-space-counter/example_image.png` is present, it is listed too.
- Turn on **Loop the video** to replay a clip.
- Choose the lot layout before detecting stalls.
  - **Straight** is an overhead camera. Stalls are rectangles.
  - **Angled** is a side camera. Stalls are parallelograms that follow the paint.
- Open **Detection settings** for the knobs below.

| Setting | Default | Effect |
| --- | --- | --- |
| Edge threshold | `0.08` | Raise it when an empty stall is marked occupied. Each stall can override this later. |
| Stable frames | `5` | On a video, a stall keeps its current status until the same new status repeats this many times. |
| Groq API key | empty | Used only by **AI detect**. Stored in `runtime/settings.json` on this computer. |

### Marking stalls

Click the four painted corners of one row, then enter how many stalls are in that row. Parkline splits the row into that many stalls, including rows that are skewed by the camera.

- **Generate spaces** saves the stall map and starts scoring.
- **Auto-detect** reloads stalls already saved for this image or video. If none are saved, it searches the frame for painted lines and keeps a result of at least six stalls. Straight and angled lots use different paint rules. Drawing a row or clicking **Monitor** saves that file's stalls for the next visit.
- **AI detect** sends the frame to Groq once and turns the result into stall boxes. On an angled lot, mark two neighboring stalls first so Groq can copy that shape.
- **Undo row** removes the last row you drew.
- On the edit step you can duplicate a stall, delete it, or set that stall's own edge threshold.

If auto-detect or AI detect cannot find stalls, draw the rows yourself.

### Live view

The board shows available, occupied, and unknown counts, and it can filter to one of those. From the live view you can stop a video, change the input, edit the map, run auto-detect or AI detect again, or reset.

**Change input** loads another image or video. A different file clears the active stall map, the latest status, and the live frame, then returns to setup. Stalls you drew or monitored for a file stay on disk. Choosing that file again and clicking **Auto-detect** reloads them. Choosing the same file without leaving it keeps the current stalls.

**Reset** stops processing and clears the active stall map, the latest status, and the live frame. The stall file for this image or video stays on disk. It is only rewritten when you generate or monitor stalls again, and auto-detect still reloads it. Settings such as the threshold and the Groq key stay put.

Stall colors:

| Color | Status |
| --- | --- |
| Green | Available |
| Red | Occupied |
| Gray | Unknown |
| Suggested | A proposal that is not saved yet |

## How occupancy is decided

Each stall is warped to a small crop. Parkline blurs the crop, runs a Canny edge detector, and divides the number of edge pixels by the crop area. That ratio is the edge score.

- Above the stall's threshold, the stall is occupied.
- At or below the threshold, the stall is available.
- If the crop is missing, or the stall falls outside the frame, the status is unknown.

Video results are written about every 10 frames, then once more when the video stops or finishes. A brief disk error is retried. A newer result replaces one that is still waiting to be written.

## Saved files

All of these live under `runtime/` and are gitignored.

| File | Contents |
| --- | --- |
| `video_spaces.json` | Active stall boxes, per-stall thresholds, and the reference frame size |
| `stall_memory/` | One saved stall map per image or video, reloaded by auto-detect |
| `settings.json` | Last input, replay, edge threshold, stable frames, lot layout, and the Groq key when you save one |
| `status.json` | Latest counts and the status of each stall |
| `lot_frame.jpg` | Frame used to draw and detect stalls |
| `lot_live.jpg` | Latest frame shown on the dashboard |

JSON and JPEG files are written to a temporary file and then renamed, so a crash does not leave a half-written status or frame.

## AI detect

AI detect proposes stall boxes. The edge check above decides occupancy.

1. Create an API key at [console.groq.com](https://console.groq.com).
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY`, or paste the key under Detection settings.
3. Restart `python app.py` after editing `.env`. Keys already exported in the shell win over `.env`.
4. Choose a lot file and a layout, then click **AI detect**.

`.env` is gitignored. The default model is `qwen/qwen3.8-27b`. Set `GROQ_MODEL` when Groq asks for a different vision model.

The straight prompt asks for axis-aligned rows about one car tall. The angled prompt asks for parallelograms that follow the painted lines. On a straight lot, the returned rows are snapped toward painted lines in the photo before they are split into stalls.

On an angled lot, AI detect waits until two neighboring stalls are marked. Parkline draws those outlines on the photo and sends the corner coordinates with it. Groq is asked to copy that parallelogram across the other painted stalls, including empty ones. Occupancy still uses the local edge check.

## Local API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/state` | Current input, counts, layout, and processing state |
| GET | `/api/inputs` | Image and video files Parkline can open |
| GET | `/api/spaces` | Saved stall map |
| POST | `/api/input` | Select a file, replay, threshold, stable frames, and layout |
| POST | `/api/preview` | Split drawn rows into stalls without saving them |
| POST | `/api/spaces` | Save a stall map and start scoring |
| POST | `/api/autodetect` | Find stalls with OpenCV |
| POST | `/api/ai-detect` | Find stalls with Groq |
| POST | `/api/stop` | Stop the video worker |
| POST | `/api/reset` | Stop monitoring and clear the active map. The per-file stall file is kept |
| GET | `/status.json` | Latest observation |
| GET | `/lot_frame.jpg` | Reference frame |
| GET | `/lot_live.jpg` | Latest frame |

POST requests from another machine are rejected.

## Tests

```bash
python -m unittest tests.test_workflow
```
