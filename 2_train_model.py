import cv2
import os
import numpy as np
import pickle
import random
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

data_path = "persons/"
labels = []
faces = []
label_id = 0
name_map = {}
IMG_SIZE = (150, 150)

for person_name in os.listdir(data_path):
    person_path = os.path.join(data_path, person_name)
    if os.path.isdir(person_path):
        for image_name in os.listdir(person_path):
            img_path = os.path.join(person_path, image_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(cv2.resize(img, IMG_SIZE))
            labels.append(label_id)
        name_map[label_id] = person_name
        label_id += 1

faces = np.array(faces)
labels = np.array(labels)

indices = list(range(len(faces)))
random.seed(42)
random.shuffle(indices)

split_point = int(0.8 * len(faces))
train_indices = indices[:split_point]
test_indices = indices[split_point:]

X_train = faces[train_indices]
y_train = labels[train_indices]
X_test = faces[test_indices]
y_test = labels[test_indices]

recognizer.train(X_train, y_train)

y_pred = [recognizer.predict(img)[0] for img in X_test]
confidences = [recognizer.predict(img)[1] for img in X_test]

accuracy = (np.array(y_pred) == y_test).mean() * 100
rmse = np.sqrt(np.mean(np.array(confidences) ** 2))
cm = confusion_matrix(y_test, y_pred)
class_names = [name_map[i] for i in sorted(name_map.keys())]

print(f"\nAccuracy: {accuracy:.2f}%")
print(f"RMSE: {rmse:.2f}")
print(f"\nConfusion Matrix:\n{cm}")
print(f"\n{classification_report(y_test, y_pred, target_names=class_names, zero_division=0)}")

# Visualizations
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes[0])
axes[0].set_title('Confusion Matrix')
axes[1].hist(confidences, bins=20, edgecolor='black')
axes[1].set_title('Confidence Distribution')
axes[1].set_xlabel('Confidence')
plt.tight_layout()
plt.savefig('metrics.png', dpi=150)
print("\nVisualization saved: metrics.png")
recognizer.save("trainer.yml")
with open("names.pkl", "wb") as f:
    pickle.dump(name_map, f)

print("Model trained and saved.")
