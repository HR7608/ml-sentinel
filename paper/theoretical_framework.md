# Theoretical Framework

## What is Drift?

Drift occurs when the data a model encounters in real-world use starts to differ from the data it was originally trained on. For example, a camera app trained mostly on daytime images may not perform as well when used to capture photos at night. However, not every change in data necessarily affects the model's performance.

## KS Test

The Kolmogorov-Smirnov (KS) test is used to compare two sets of data for a particular feature. It looks at their cumulative distributions and measures the maximum difference between them. This helps identify whether the distribution of a feature has changed over time.

## PSI

The Population Stability Index (PSI) is another method used to detect changes in data distribution. It divides the data into different groups or bins and compares the percentage of observations in each group between the original and new datasets. A higher PSI value indicates a greater change in the data distribution.

## ATC

Average Thresholded Confidence (ATC) is a technique used to estimate a model's accuracy on new, unlabelled data. It first uses labelled data to choose a confidence threshold, so that the share of predictions above the threshold matches the model's accuracy on that data. Then it checks what share of predictions on the new data have confidence scores above the same threshold. This share is the estimated accuracy, without needing labels for the new data.