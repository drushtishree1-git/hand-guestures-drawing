# Hand Gesture Draw (Webcam + Python)

Draw on a virtual canvas using hand gestures.

## Setup

1. Open PowerShell inside this folder.
2. Install dependencies:
   - `pip install -r requirements.txt`

## Run

- `python app.py`
- If your camera index is not `0`, try:
  - `python app.py --camera 1`

## Controls (simple)

- `Index only` (1 finger): draw
- `Index + Middle` (2 fingers): erase (draw black)
- Hold a closed hand (~1 second): clear canvas (short accidental fist poses won’t wipe your drawing)
- `Touch the top color palette` with your index finger: change color
- Press `Q` (or `Esc`) to quit

## Notes

- For best results, keep your hand fully visible and steady.
- Gestures are heuristic based on fingertip vs PIP landmark positions.

