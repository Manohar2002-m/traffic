
# Traffic Flow Analysis

End-to-end Python solution to **detect, track, and count vehicles per lane** in a traffic video.
- Model: Ultralytics YOLOv8 (pretrained COCO)
- Tracker: Lightweight greedy IoU tracker (ID persistence + max_age)
- Lanes: 3 lanes (auto equal-thirds by default) or custom polygons
- Outputs:
  - MP4 video with overlays (`*_overlay.mp4`)
  - CSV of events (`*_events.csv`) with **vehicle_id, lane, frame, timestamp_sec**
  - On-video summary totals at the end

## ✅ Quick Start

> Tested with Python 3.9+

1. Create & activate a virtual environment (optional but recommended).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run with the YouTube URL from your task:
   ```bash
   python traffic_analysis.py --url "https://www.youtube.com/watch?v=MNn9qKG2UFI" --output_prefix output/traffic
   ```

**OR** run on a local MP4:
```bash
python traffic_analysis.py --video path/to/traffic.mp4 --output_prefix output/traffic
```

The script will write:
- `output/traffic_overlay.mp4`
- `output/traffic_events.csv`

## 🎯 Lane Configuration

- Default: `auto_equal_thirds` (splits the frame into 3 vertical lanes).
- To customize, edit `lanes.json` and set `"mode": "custom_polygons"` with **3 polygons** (each a list of `[x,y]` points).

Example:
```json
{
  "mode": "custom_polygons",
  "polygons": [
    [[50,720],[420,720],[380,0],[50,0]],
    [[420,720],[860,720],[820,0],[420,0]],
    [[860,720],[1280,720],[1280,0],[820,0]]
  ]
}
```

## 🔧 Useful Flags

- `--conf 0.35` : detection confidence (raise to reduce false positives)
- `--nms_iou 0.5` : YOLO non-max suppression IoU
- `--iou 0.3` : tracker match IoU (raise to reduce ID switches, but may drop matches)
- `--max_age 15` : frames to keep unmatched tracks
- `--model yolov8n.pt` : change to `yolov8s.pt` or better for accuracy (needs more compute)

## 📈 Tips to Reduce Common Problems

- If duplicate counts happen due to ID switches, increase `--iou` and lower `--conf` slightly.
- If far vehicles are missed, try a larger model: `--model yolov8s.pt` and keep `--conf` around `0.25`–`0.35`.
- For skewed camera perspective, switch to `"custom_polygons"` that hug the actual drivable lanes.

## 🧪 Deliverables Checklist

- [x] **Python Script** (`traffic_analysis.py`)
- [x] **README** (this file)
- [x] **CSV Output** (auto-generated when you run)
- [x] **Visual Output** (overlay MP4 auto-generated)
- [ ] **Demo Video**: after generating `*_overlay.mp4`, screen-record 1–2 min and upload to Drive.
- [ ] **GitHub Repo**: push these files and your outputs.

## 📜 License & Attribution

This repository uses pretrained models from **Ultralytics YOLOv8** (COCO). See the Ultralytics license for details.
