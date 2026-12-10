# S1: Hidden Test Accuracy

I evaluated my model_checkpoint against hidden_test.csv by tweaking code I already had in stage1 to make it work for stage2 without retraining the model. The model classified 534/600 reviews correctly and classified 66 reviews incorrectly. Giving it an accuracy of 89.00% which is lower than part 1's accuracy which was 92.25%

# S2: Hidden Test Confusion Matrix

Confusion Matrix:

| Actual Label | Predicted Negative | Predicted Positive |
| --- | --- | ---| 
| Actual Negative | 256 | 44 |
| Actual Positive | 22 | 278 |

My model was correctly able to classify 256/300 negative reviews, giving it an accuracy of 85.33% for the negative reviews. The model also correctly classified 278/300 positive reviews, giving it an accuracy of 92.67%. It mostly had mistakes of predicting negative reviews as positive which happened 44 times total compared to the 22 for positive predicted as negative.

# S3: Comparison with Public Test Results

My BERT models accuracy dropped from a 92.25% in stage1 when evaluated against public_test.csv to a 89.00% in stage2 when evaluated against hidden_test.csv. Which means it dropped by 3.25 percentages. The accuracy for positive reviews stayed close with a difference of 0.33 percentages lower in stage2. But the accuracy for negative reviews fell alot in stage2 going from a 91.5% to a 85.33% which is why the overall accuracy fell by a lot. This might be because of how unbalanced the training set was having 3x more positive than negative reviews so it makes mistakes in those.

Table to visualize performance:

| How good it did | Stage1 | Stage2 |
| --- | --- | --- |
| Total Accuracy: | 92.25% | 89.00% |
| Negative correctly classified | 91.50% | 85.33% |
| Positive correctly classified | 93.00% | 92.67% |


My Interpretation of this drop in performance: 
- Since the drop mainly comes from negative reviews being classified as positive. I think there are a few factors that might've contributed to that drop. The first factor would be that the training set we have had three times more positive  reviews than negative. And even though I adjusted weights to address this imbalance, it still had less negative examples to train from, which might have contributed to this drop in performance. Another factor would be mixed opinions, which the classifier has a harder time classifying especially since we only had a small training set to train our models. For example one of the mistakes that I made the notebook print for me really praised the imagery of the movie but did not like the story, and another review praised another movie while critizing this one. A few other factors I could think of could be sarcasm or mising context from the middle of long reviews. Or maybe the hidden dataset just had harder examples to classify.

# S4: Reflection and Next Steps

- If I had more time I would read wrongly classified predictions to find patterns that the model is missing, like I mentioned before like mixed opinions or other things may have confused the classifier. And according to the results the negative reviews are harder for the model I trained so I would try to focus on those and why that may be. And for a future model (or continuing developing this model as a project), I would add a function that splits really long reviews into chunks and classify those and combine them either as a majority voting system or something similar, so that it would be able to read the middle of long reviews and classify based off of that. I know that comes with a lot more computing power but it might raise accuracy for the model. I would also like to fine-tune the model with more training data because 240 reviews is a small dataset. I would want to collect more negativee reviews to address the imbalanced training and give the model more examples on how people review negatively.


# S5: Use of AI

- For Stage2 of this assignment I did not use AI.