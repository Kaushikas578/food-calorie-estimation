# Task 05: Recognise food and estimate calories
# Data: a small Food-101 subset (pizza, steak, sushi). Download and unzip
# data/pizza_steak_sushi_20_percent.zip from
# https://github.com/mrdbourke/pytorch-deep-learning next to this script.
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# Approximate typical values in kcal per 100 g. Food-101 has no calorie data.
KCAL_PER_100G = {"pizza": 265, "steak": 270, "sushi": 145}


def features(path):
    img = Image.open(path).convert("RGB").resize((128, 128))
    shape = hog(np.array(img.convert("L")), orientations=9,
                pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    hsv = np.array(img.convert("HSV")).reshape(-1, 3)
    colour, _ = np.histogramdd(hsv, bins=(8, 4, 4), range=[(0, 256)] * 3)
    return np.concatenate([shape, np.sqrt(colour.ravel() / len(hsv))])


def load(split):
    paths = sorted(Path(split).rglob("*.jpg"))
    return paths, np.array([features(p) for p in paths]), np.array([p.parent.name for p in paths])


_, X_train, y_train = load("train")
test_paths, X_test, y_test = load("test")

model = make_pipeline(StandardScaler(), SVC(C=10)).fit(X_train, y_train)
pred = model.predict(X_test)

print("Training images:", len(y_train), " Test images:", len(y_test))
print(f"Accuracy: {accuracy_score(y_test, pred):.1%}")
print(classification_report(y_test, pred))

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()


def estimate_calories(food, grams=100):
    return KCAL_PER_100G[food] * grams / 100


chosen = np.random.default_rng(42).choice(len(pred), 8, replace=False)
fig, axes = plt.subplots(2, 4, figsize=(13, 7))
for ax, i in zip(axes.flat, chosen):
    ax.imshow(Image.open(test_paths[i]))
    ax.set_title(f"{pred[i]} (actual: {y_test[i]})\nabout {estimate_calories(pred[i]):.0f} kcal per 100 g")
    ax.axis("off")
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=100)
plt.show()
