# Face ID - Real-Time Face Recognition System

A real-time face recognition system built with OpenCV: a Haar cascade detects faces in the webcam stream, and an LBPH (Local Binary Patterns Histograms) recognizer identifies who is in front of the camera.

Built as a smart-home access module: the recognition loop runs continuously and only reports a known person after the identity holds up over several consecutive frames.

## How it works

| Stage | File | What it does |
| --- | --- | --- |
| 1. Collect | `1_collect_faces.py` | Asks for a name, then captures up to 500 face crops from the webcam into `persons/<name>/`, grayscale, resized to 150x150 |
| 2. Train | `2_train_model.py` | Loads every person folder, splits the images 80/20 train/test with a fixed seed, trains the LBPH recognizer, evaluates, and saves `trainer.yml` + `names.pkl` |
| 3. Recognize | `3_recognize_face.py` | Live webcam loop: detects faces, predicts label and confidence, and overlays the result |

## Design decisions

- **Haar cascade for detection, LBPH for recognition.** Both are classical OpenCV methods that run on CPU in real time, with no GPU and no deep model to ship. For a fixed set of enrolled people at a door, that is enough.
- **Confidence threshold of 70.** LBPH returns a distance, not a probability: lower means a closer match. Predictions above 70 are treated as unknown rather than forced onto the nearest enrolled person.
- **Five consecutive frames to confirm.** A single frame can be a bad angle, motion blur, or a partial face. The loop requires five consecutive confident frames of the same identity before it announces a known person, and five consecutive unknown frames before it reports an unknown face. One contradictory frame resets the counter.

## Evaluation

`2_train_model.py` prints accuracy, the confidence RMSE, a confusion matrix and a classification report, and saves a plot of the confusion matrix next to the confidence distribution.

![Confusion matrix and confidence distribution](assets/metrics.png)

The reported accuracy was measured on a **single enrolled subject**, so it demonstrates that the pipeline works end to end; it is not a measure of how well the system separates different people. With more than one enrolled person the interesting numbers are the off-diagonal confusion matrix cells and where the confidence distributions of different identities overlap.

## Setup

```bash
pip install -r requirements.txt
```

`opencv-contrib-python` is required, not plain `opencv-python`: the LBPH recognizer lives in the contrib package (`cv2.face`).

Run the three stages in order:

```bash
python 1_collect_faces.py     # enter a name, look at the camera
python 2_train_model.py       # trains on persons/ and writes trainer.yml
python 3_recognize_face.py    # live recognition
```

Press `Esc` to close any of the camera windows.

## Notes and limits

- Enrollment is per person folder under `persons/`; adding someone means re-running collection and retraining.
- LBPH is sensitive to lighting changes between enrollment and recognition. Collecting frames under the lighting the camera actually sees matters more than the number of frames.
- `persons/`, `trainer.yml` and `names.pkl` are generated artifacts and are not tracked in this repository.
