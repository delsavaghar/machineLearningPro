#Confusion matrixes can be created 
#by predictions made from a logistic regression.

'''True Negative (Top-Left Quadrant)
False Positive (Top-Right Quadrant)
False Negative (Bottom-Left Quadrant)
True Positive (Bottom-Right Quadrant

Accuracy measures how often the model is correct.
(True Positive + True Negative) / Total Predictions.

Precision
Of the positives predicted, what percentage is truly positive?
True Positive / (True Positive + False Positive)

Sensitivity (Recall)
True Positive / (True Positive + False Negative)
Sensitivity is good at understanding how well the model predicts 
something is positive.

Specificity is similar to sensitivity, but looks at it from the perspective of negative results.
True Negative / (True Negative + False Positive)

F-score
F-score is the "harmonic mean" of precision and sensitivity.
It considers both false positive and false negative cases and is good 
for imbalanced datasets.
2 * ((Precision * Sensitivity) / (Precision + Sensitivity))'''


import matplotlib.pyplot as plt
import numpy
from sklearn import metrics

actual = numpy.random.binomial(1,.9,size = 1000)
predicted = numpy.random.binomial(1,.9,size = 1000)

confusion_matrix = metrics.confusion_matrix(actual, predicted)

cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = confusion_matrix, display_labels = [0, 1])

Accuracy = metrics.accuracy_score(actual, predicted)
print(Accuracy)

Precision = metrics.precision_score(actual, predicted)
print(Precision)

Sensitivity_recall = metrics.recall_score(actual, predicted)
print(Sensitivity_recall)

Specificity = metrics.recall_score(actual, predicted, pos_label=0)
print(Specificity)

F1_score = metrics.f1_score(actual, predicted)
print(F1_score)

cm_display.plot()
plt.show()