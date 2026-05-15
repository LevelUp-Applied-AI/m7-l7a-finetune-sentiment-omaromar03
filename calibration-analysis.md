# Module 7 Week A — Stretch Calibration Analysis

## Reliability diagram interpretation

The reliability diagram shows that the model is not perfectly calibrated. A perfectly calibrated model would have bucket accuracy close to the bucket confidence. In this run, the model is generally over-confident in most confidence ranges because the empirical accuracy is lower than the predicted confidence.

For example, the `0.55` confidence bucket had accuracy of only `0.4898` with `245` examples, and the `0.65` confidence bucket had accuracy of `0.5115` with `262` examples. This means that when the model was around 55–65% confident, it was correct less often than its confidence suggested.

The same pattern appears in higher-confidence buckets. The `0.75` confidence bucket had accuracy of `0.5750` with `280` examples, showing clear over-confidence. Even in the `0.95` confidence bucket, the model reached `0.8696` accuracy with `299` examples, which is strong performance but still below the confidence level.

## Expected Calibration Error

The Expected Calibration Error is `0.1155`.

This means that, on average, the model's confidence is about 11.55 percentage points away from its actual accuracy across the confidence buckets. A perfectly calibrated model would have ECE close to `0.0000`, so this result shows that the model's probability scores should not be treated as fully reliable confidence estimates in production.

The model can still be useful for sentiment classification, but its confidence values need caution. For example, a prediction with 80% confidence does not always mean the model is correct 80% of the time.

## A specific calibration pattern

A clear pattern is over-confidence in the middle and high confidence buckets. The model often assigns moderate or high confidence, but the actual accuracy is lower than the confidence level.

This pattern likely comes from the fine-tuning setup and the difficulty of the neutral class. In the Lab 7A results, the neutral class had the weakest F1 score compared with negative and positive. Neutral app reviews are harder because they often contain weaker sentiment signals or mixed wording. As a result, the model may become confident based on certain positive or negative words even when the overall review is neutral or ambiguous.

## A proposed engineering action

In production, I would use threshold-based abstention. For example, if the model's maximum predicted probability is below a selected threshold, the system should not make an automatic final decision. Instead, it could mark the review as uncertain or send it to human review.

I would also consider temperature scaling to improve calibration. Temperature scaling can adjust the model's probability distribution after training without changing the predicted class. This would make the confidence scores more trustworthy before using them in a real product.

Another useful action would be collecting more training examples for neutral and mixed-sentiment reviews, because the calibration issue seems connected to class-boundary confusion.