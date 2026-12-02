# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model was created by Andrew Olafson as part of the "Deploying a Scalable ML Pipeline with FastAPI" project. It is a scikit-learn `RandomForestClassifier` with 100 trees, `random_state=42`, and otherwise default hyperparameters. The model is a binary classifier that predicts whether a person's annual income is above or below $50,000 based on demographic and employment attributes from census data. Categorical features are one-hot encoded with a `OneHotEncoder`, and the label is converted to 0/1 with a `LabelBinarizer`. The trained model, encoder, and label binarizer are saved as pickle files in the `model/` directory and are served through a FastAPI application.

## Intended Use

The model is intended for educational purposes, to demonstrate how to build, test, document, and deploy a machine learning pipeline with continuous integration and a REST API. Its intended users are students and reviewers of this project. It is not intended for real-world decisions about individuals, such as hiring, lending, insurance, housing, or eligibility for public services, and it should not be used for those purposes.

## Training Data

The model was trained on the Census Income dataset (also known as the "Adult" dataset) from the UCI Machine Learning Repository, which was extracted from the 1994 U.S. Census database. The full dataset contains 32,561 rows and 15 columns: 14 features and the `salary` label. The features include six continuous variables (age, fnlgt, education-num, capital-gain, capital-loss, hours-per-week) and eight categorical variables (workclass, education, marital-status, occupation, relationship, race, sex, native-country). The data was split into training and test sets with an 80/20 split, stratified on the label, using `random_state=42`. That leaves 26,048 rows for training. The classes are imbalanced: about 76% of people earn <=50K and about 24% earn >50K.

## Evaluation Data

The evaluation data is the 20% held-out test split of the same census dataset, which contains 6,513 rows. It was processed with the encoder and label binarizer fitted on the training data, so no information from the test set was used during training. Because the split was stratified, the test set has the same class balance as the training set.

## Metrics

The model was evaluated using precision, recall, and F1 score for the positive class (>50K). Precision measures how many of the people predicted to earn >50K actually do, recall measures how many of the people who earn >50K the model correctly identifies, and F1 is the harmonic mean of the two.

On the overall test set, the model achieved the following performance:

| Metric    | Value  |
|-----------|--------|
| Precision | 0.7353 |
| Recall    | 0.6378 |
| F1        | 0.6831 |

Performance was also computed on slices of the test data for every value of every categorical feature, and the full results are in `slice_output.txt`. A few representative slices are shown below.

| Slice                   | Count | Precision | Recall | F1     |
|-------------------------|-------|-----------|--------|--------|
| sex: Male               | 4,355 | 0.7298    | 0.6432 | 0.6838 |
| sex: Female             | 2,158 | 0.7680    | 0.6082 | 0.6788 |
| race: White             | 5,533 | 0.7340    | 0.6440 | 0.6861 |
| race: Black             | 662   | 0.8060    | 0.5806 | 0.6750 |
| race: Asian-Pac-Islander | 200  | 0.6596    | 0.5962 | 0.6263 |
| race: Amer-Indian-Eskimo | 73   | 0.6667    | 0.4444 | 0.5333 |
| education: HS-grad      | 2,120 | 0.5907    | 0.4130 | 0.4861 |
| education: Bachelors    | 1,096 | 0.7483    | 0.7757 | 0.7618 |
| education: Masters      | 318   | 0.8389    | 0.8297 | 0.8343 |
| education: Doctorate    | 84    | 0.8769    | 0.9048 | 0.8906 |

The model performs similarly for men and women by F1, although recall is lower for women. Performance is noticeably weaker for some smaller racial groups and for people with a high-school education. Exact numbers may vary slightly between environments because of differences in library versions.

## Ethical Considerations

The dataset includes sensitive attributes such as race, sex, marital status, and native country, and the model uses all of them as input features. As a result, the model can learn and reproduce historical patterns of income inequality, and its predictions may be biased against groups that were disadvantaged in 1994. The slice metrics show that recall is lower for women than for men and is considerably lower for some racial groups, which means that people in those groups who earn more than $50K are more likely to be misclassified. Several groups, such as some racial categories and many native countries, have very few examples in the test set, so their metrics are unreliable and may hide larger disparities. For these reasons, the model should not be used to make or support decisions that affect real people.

## Caveats and Recommendations

The data is from 1994, so the income threshold, the job categories, and the relationships between the features and income are outdated and do not reflect today's population or economy. The model was trained with default hyperparameters and a single train/test split, so its performance could likely be improved with hyperparameter tuning, cross-validation, and methods for handling class imbalance. Future work should evaluate fairness metrics more formally, consider removing or limiting the use of sensitive attributes, and collect more data for underrepresented groups. Slice metrics based on small counts should be interpreted with caution. Anyone reusing this model should retrain and re-evaluate it on current, representative data before drawing any conclusions from its predictions.