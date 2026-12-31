# Food Recognition and Calorie Estimation (Task 05)

Recognizes food from images using HOG and colour features with an SVM,
then gives an approximate calorie value.

Dataset: a small Food-101 subset (pizza, steak, sushi) from
github.com/mrdbourke/pytorch-deep-learning

450 training images, 150 test images. Test accuracy: 62.0%

Calories are approximate typical values per 100 g (pizza 265,
steak 270, sushi 145). They are not from the dataset, and portion
size is not estimated from the image.

Limitations: covers only 3 of the 101 food classes.

![Confusion matrix](confusion_matrix.png)

![Sample predictions](sample_predictions.png)

Tools: Python, scikit-learn, scikit-image, Pillow, matplotlib
