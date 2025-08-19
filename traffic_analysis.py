
import argparse
import os
import sys
import time
import csv
import json
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np

# Optional downloaders
def download_video(url: str, out_path: str) -> str:
    """
    Try pytube first; if it fails, fall back to yt_dlp.
    Returns the path to the downloaded mp4 file.
    """
    # 1) Try pytube
    try:
        from pytube import YouTube
        yt = YouTube(url)
        stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
        if stream is None:
            raise RuntimeError("No progressive mp4 stream found via pytube.")
        stream.download(filename=out_path)
        return out_path
    except Exception as e:
        print(f"[download_video] pytube failed: {e}. Trying yt_dlp...", flush=True)

    # 2) Try yt_dlp
    try:
        import subprocess, shlex, tempfile, os
        tmp_path = out_path if out_path.endswith(".mp4") else out_path + ".mp4"
        cmd = f'yt-dlp -f "mp4" -o "{tmp_path}" "{url}"'
        subprocess.check_call(shlex.split(cmd))
        return tmp_path
    except Exception as e:
        raise RuntimeError(f"Failed to download video with both pytube and yt_dlp: {e}")

# Minimal greedy IoU tracker (lightweight alternative to SORT)
class Track:
    def __init__(self, track_id: int, bbox: np.ndarray):
        self.id = track_id
        self.bbox = bbox.astype(float)  # [x1,y1,x2,y2]
        self.hits = 1
        self.no_hits = 0
        self.counted_lane = None  # lane number when first counted

def iou(a: np.ndarray, b: np.ndarray) -> float:
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    union = areaA + areaB - inter + 1e-6
    return inter / union

class GreedyIOUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 20):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks: List[Track] = []

    def update(self, detections: List[np.ndarray]) -> List[Track]:
        """
        detections: list of [x1,y1,x2,y2]
        """
        assigned_det = set()
        # First try to match existing tracks
        for tr in self.tracks:
            best_iou = 0.0
            best_j = -1
            for j, det in enumerate(detections):
                if j in assigned_det:
                    continue
                i = iou(tr.bbox, det)
                if i > best_iou:
                    best_iou = i
                    best_j = j
            if best_iou >= self.iou_threshold and best_j >= 0:
                tr.bbox = detections[best_j].astype(float)
                tr.hits += 1
                tr.no_hits = 0
                assigned_det.add(best_j)
            else:
                tr.no_hits += 1

        # Create new tracks for unassigned detections
        for j, det in enumerate(detections):
            if j not in assigned_det:
                new_tr = Track(self.next_id, det)
                self.next_id += 1
                self.tracks.append(new_tr)

        # Remove stale tracks
        self.tracks = [t for t in self.tracks if t.no_hits <= self.max_age]
        return self.tracks

def load_lanes(config_path: str, frame_w: int, frame_h: int):
    """
    Supports two modes:
      - auto_equal_thirds: vertical slices splitting the frame into 3 equal lanes
      - custom_polygons: provide 3 polygons in the JSON file
    Returns: dict with keys: mode, polygons (list of np.ndarray)
    """
    with open(config_path, "r") as f:
        cfg = json.load(f)
    mode = cfg.get("mode", "auto_equal_thirds")
    polys = []
    if mode == "auto_equal_thirds":
        w3 = frame_w // 3
        polys = [
            np.array([[0, frame_h], [w3, frame_h], [w3, 0], [0, 0]], dtype=np.int32),
            np.array([[w3, frame_h], [2*w3, frame_h], [2*w3, 0], [w3, 0]], dtype=np.int32),
            np.array([[2*w3, frame_h], [frame_w, frame_h], [frame_w, 0], [2*w3, 0]], dtype=np.int32),
        ]
    else:
        raw_polys = cfg.get("polygons", [])
        if len(raw_polys) != 3:
            raise ValueError("For custom_polygons mode, provide exactly 3 polygons in lanes.json.")
        for p in raw_polys:
            polys.append(np.array(p, dtype=np.int32))
    return {"mode": mode, "polygons": polys}

def point_in_polygon(point, polygon: np.ndarray) -> bool:
    # Use OpenCV pointPolygonTest (>0 means inside)
    return cv2.pointPolygonTest(polygon, point, False) >= 0

def determine_lane(cx: float, cy: float, lane_polys: List[np.ndarray]) -> int:
    for idx, poly in enumerate(lane_polys, start=1):
        if point_in_polygon((cx, cy), poly):
            return idx
    return 0  # 0 = none

def run(args):
    # Prepare video
    video_path = args.video
    if args.url and not video_path:
        print(f"[Info] Downloading from URL: {args.url}")
        video_path = download_video(args.url, args.output_prefix + "_download.mp4")

    if not video_path or not os.path.exists(video_path):
        print("ERROR: Provide --video path or --url to download the source video.", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video {video_path}", file=sys.stderr)
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Load lanes
    lanes = load_lanes(args.lanes, frame_w, frame_h)
    lane_polys = lanes["polygons"]

    # Load YOLO
    from ultralytics import YOLO
    model = YOLO(args.model)  # e.g., "yolov8n.pt"

    # Vehicle class IDs in COCO (YOLOv8): car=2, motorbike=3, bus=5, truck=7 (keep person=0 & bicycle=1 out)
    vehicle_ids = set([2, 3, 5, 7])

    # Tracker & counting
    tracker = GreedyIOUTracker(iou_threshold=args.iou, max_age=args.max_age)
    counted = set()  # vehicle IDs that have been counted (per lane in track.counted_lane)
    lane_counts = {1: 0, 2: 0, 3: 0}

    # CSV output
    csv_path = args.output_prefix + "_events.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["vehicle_id", "lane", "frame", "timestamp_sec"])

    # Video writer
    out_path = args.output_prefix + "_overlay.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (frame_w, frame_h))

    frame_idx = 0
    t0 = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # Inference
            results = model.predict(source=frame, conf=args.conf, iou=args.nms_iou, verbose=False)
            dets = []
            for r in results:
                if r.boxes is None:
                    continue
                boxes = r.boxes.xyxy.cpu().numpy()  # (N,4)
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)
                for b, c, k in zip(boxes, confs, clss):
                    if k in vehicle_ids and c >= args.conf:
                        dets.append(b)

            # Update tracker
            tracks = tracker.update(dets)

            # Draw lanes
            overlay = frame.copy()
            for idx, poly in enumerate(lane_polys, start=1):
                cv2.polylines(overlay, [poly], isClosed=True, color=(255, 255, 255), thickness=2)
                # Fill with transparency
                mask = frame.copy()
                cv2.fillPoly(mask, [poly], color=(50, 50, 50))
                overlay = cv2.addWeighted(mask, 0.15, overlay, 0.85, 0)

            # Process tracks
            for tr in tracks:
                x1, y1, x2, y2 = tr.bbox.astype(int)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                lane_num = determine_lane(cx, cy, lane_polys)

                # Draw bbox and id
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(overlay, (cx, cy), 4, (0, 0, 255), -1)
                cv2.putText(overlay, f"ID {tr.id} L{lane_num}", (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Counting logic: count the first time a track is assigned a lane (1..3)
                if lane_num in (1, 2, 3):
                    if tr.counted_lane is None:
                        tr.counted_lane = lane_num
                        lane_counts[lane_num] += 1
                        timestamp = frame_idx / fps
                        csv_writer.writerow([tr.id, lane_num, frame_idx, round(timestamp, 3)])

            # HUD with counts
            hud = f"Lane1: {lane_counts[1]}  Lane2: {lane_counts[2]}  Lane3: {lane_counts[3]}"
            cv2.putText(overlay, hud, (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2)
            cv2.putText(overlay, f"Frame {frame_idx}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

            writer.write(overlay)

        # Summary frame (optional): show totals
        summary = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
        txt = f"SUMMARY  L1:{lane_counts[1]}  L2:{lane_counts[2]}  L3:{lane_counts[3]}"
        cv2.putText(summary, txt, (50, frame_h // 2), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3)
        for _ in range(int(fps * 2)):  # 2 seconds
            writer.write(summary)

    finally:
        cap.release()
        writer.release()
        csv_file.close()

    dt = time.time() - t0
    print(f"[Done] Wrote overlay video to: {out_path}")
    print(f"[Done] Events CSV to: {csv_path}")
    print(f"[Perf] Processed {frame_idx} frames in {dt:.2f}s ({frame_idx/max(dt,1e-6):.2f} FPS)")


def parse_args():
    ap = argparse.ArgumentParser(description="Traffic Flow Analysis: detect, track, and count vehicles per lane")
    ap.add_argument("--video", type=str, default="", help="Path to input video (.mp4).")
    ap.add_argument("--url", type=str, default="", help="YouTube URL to download if --video not supplied.")
    ap.add_argument("--lanes", type=str, default="lanes.json", help="Lane config JSON file.")
    ap.add_argument("--model", type=str, default="yolov8n.pt", help="Ultralytics YOLO model path/name.")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold.")
    ap.add_argument("--nms_iou", type=float, default=0.5, help="YOLO NMS IoU threshold.")
    ap.add_argument("--iou", type=float, default=0.3, help="Tracker IoU match threshold.")
    ap.add_argument("--max_age", type=int, default=15, help="Frames to keep unmatched tracks alive.")
    ap.add_argument("--output_prefix", type=str, default="output/traffic", help="Prefix for output files.")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    # Ensure output directory exists
    out_dir = os.path.dirname(args.output_prefix) or "."
    os.makedirs(out_dir, exist_ok=True)
    # If lanes path is relative, assume current working dir; else allow absolute
    if not os.path.exists(args.lanes):
        # try to resolve relative to script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        fallback = os.path.join(script_dir, os.path.basename(args.lanes))
        if os.path.exists(fallback):
            args.lanes = fallback
    run(args)
