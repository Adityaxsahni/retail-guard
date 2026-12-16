# Computer vision (Steps 3-5)

- classical/  Step 3: background subtraction, edges, HOG people detector (baseline)
- deep/       Step 4: YOLOv8 person + product (+ bag), ByteTrack temporary IDs (no faces stored),
              pick / conceal events and a temporary cart per person
- compare.py  Step 9 helper: classical vs deep table from the metrics.json files
- action/     Step 5: MediaPipe body keypoints per tracked person -> LSTM (and a random forest):
              normal / pick / conceal per customer, live or per clip
