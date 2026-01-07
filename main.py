import os

import cv2
from emotiefflib.facial_analysis import EmotiEffLibRecognizer, get_model_list
from ultralytics import YOLO


FER_MODEL_NAME = get_model_list()[-1]


class FaceRecognizer:
    def __init__(self, yolo_model_path: str, threshold: float = 0.5):
        self.yolo = YOLO(yolo_model_path)
        self.fer = EmotiEffLibRecognizer()
        self.threshold = threshold

    def process_frame(self, frame):
        results = self.yolo(frame, verbose=False)[0]

        boxes = results.boxes.xyxy.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()

        frame_output = frame.copy()

        filtered_boxes = []
        filtered_confs = []

        for (x1, y1, x2, y2), conf in zip(boxes, confs):
            if conf < self.threshold:
                continue

            filtered_face = frame[y1:y2, x1:x2]
            emotions, scores = self.fer.predict_emotions(filtered_face, logits=False)
            probs = {self.fer.idx_to_emotion_class[i]: s for i, s in enumerate(scores[0])}
            print(emotions, probs)

            filtered_boxes.append([x1, y1, x2, y2])
            filtered_confs.append(conf)

            cv2.rectangle(
                frame_output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )
            cv2.putText(
                frame_output,
                emotions[0],
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return frame_output, filtered_boxes, filtered_confs


def main():
    movie_path = "./data/sample.mp4"
    recognizer = FaceRecognizer("./models/yolov12n-face.pt", threshold=0.75)

    cap = cv2.VideoCapture(movie_path)

    os.makedirs("out", exist_ok=True)

    frame_idx = 0
    print("📁 Saving detected frames to ./out ...")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("📭 End of video")
            break

        output_frame, boxes, confs = recognizer.process_frame(frame)
        out_path = f"out/frame_{frame_idx:05d}.jpg"
        cv2.imwrite(out_path, output_frame)

        print(f"[{frame_idx:05d}] faces kept: {len(boxes)}, confs: {confs}")

        frame_idx += 1

    cap.release()
    print("✨ Done! Check ./out folder")


if __name__ == "__main__":
    main()
