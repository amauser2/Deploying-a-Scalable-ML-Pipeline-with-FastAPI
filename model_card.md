# Model Card

## Model Details
This is a scikit-learn random forest classifier with 50 trees. It predicts
whether income is above $50K from census features. Categorical features are
one-hot encoded and the model and encoder are saved as pickle files.

## Intended Use
The model is an educational demonstration of training and serving an ML model.
It is not intended to make decisions about individuals.

## Training Data
The model was trained on 80% of the provided census.csv data. The split was
stratified by salary with random_state=42. The encoder was fitted on the
training portion only.

## Evaluation Data
The remaining 20% of the census data was held out for evaluation. It contains
6,513 rows and was processed using the training encoder.

## Metrics
For the >50K class, test precision was 0.7283, recall was 0.6276, and F1
was 0.6742. On the female slice, precision was 0.7541, recall was 0.5633,
and F1 was 0.6449. On the male slice, precision was 0.7243, recall was
0.6395, and F1 was 0.6792. Other slice results are in slice_output.txt.

## Ethical Considerations
The data includes sex and race, and patterns in income may reflect historical
inequities. Different slice results show that errors may vary between groups.
Predictions should not be used for decisions about people.

## Caveats and Recommendations
These results are from one split of the provided data, not a guarantee of
performance on new populations. The data may not represent current conditions.
Further evaluation and fairness analysis would be needed before any real use.
