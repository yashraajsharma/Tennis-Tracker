from ultralytics import YOLO
import cv2
import math


video_path = "tennis_video_assignment.mp4"      
output_path = "output_video.mp4"    
conf_thresh = 0.25                  
frame_skip = 10                    
max_trail_length = 20               


# Load YOLOv8n (fast) or YOLOv8s (more accurate)
model = YOLO("yolov8n.pt")  # change to yolov8s.pt for more accuracy

# Open video
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"[ERROR] Could not open {video_path}")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# Player movement tracks
tracks = {0: [], 1: []}
frame_index = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Skip frames for speed
    if frame_index % frame_skip != 0:
        frame_index += 1
        continue

    # Detect players
    results = model.predict(frame, conf=conf_thresh, verbose=False)

    # Keep only top 2 largest persons
    boxes = []
    for r in results:
        for box in r.boxes:
            if int(box.cls) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                area = w * h
                boxes.append((area, (x1, y1, w, h)))

    boxes = sorted(boxes, key=lambda x: x[0], reverse=True)[:2]

    # Assign IDs (top player = 0, bottom player = 1)
    for _, (x, y, w, h) in boxes:
        cx, cy = x + w // 2, y + h // 2
        if cy < height // 2:
            player_id = 0
            color = (0, 255, 0)  # Green
            label = "Player 0"
        else:
            player_id = 1
            color = (0, 0, 255)  # Red
            label = "Player 1"

        # Add current position to track (keep only last N points)
        tracks[player_id].append((cx, cy))
        if len(tracks[player_id]) > max_trail_length:
            tracks[player_id] = tracks[player_id][-max_trail_length:]

        # Draw bounding box and label
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.circle(frame, (cx, cy), 4, color, -1)

    # Draw short, fading trails
    for pid, pts in tracks.items():
        for i in range(1, len(pts)):
            fade = int(255 * (i / max_trail_length))
            trail_color = (255, 255 - fade, 0)  # fades from blue to yellow
            cv2.line(frame, pts[i - 1], pts[i], trail_color, 2)

    out.write(frame)

    if frame_index % 50 == 0:
        print(f"Processed {frame_index} frames...")

    frame_index += 1

cap.release()
out.release()

# Calculate and print distances
distances = {}
for pid, pts in tracks.items():
    dist = 0
    for i in range(1, len(pts)):
        dist += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    distances[pid] = dist

print("Final distances (pixels):", distances)
print(f"Saved output video as {output_path}")
