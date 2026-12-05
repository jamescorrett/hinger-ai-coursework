# Group A09
# Responsible student ID: 100534304
# Partner student IDs: 100539397, 100523557, 100538247
# Task 7: k nearest neighbours implemented from scratch without an ML library
class KNN:
    # k is the number of neighbours that get a vote; metric controls how distance is calculated
    def __init__(self, k=3, metric="euclidean"):
        if type(k) is not int or k < 1:
            raise ValueError("k must be a whole number greater than 0")
        self.k = k
        self.metric = metric
        self.X_train = None
        self.y_train = None

    # Unlike a decision tree, kNN does not build a model during fit
    # It stores the labelled training examples for use when predicting new samples
    def fit(self, X_train, y_train):
        # There must be enough samples to find k neighbours and one label for each sample
        if self.k > len(X_train):
            raise ValueError("k is bigger than the training set")

        if len(X_train) != len(y_train):
            raise ValueError("Number of samples and labels must match")

        self.X_train = X_train
        self.y_train = y_train

    # Calculate the distance between two feature vectors to measure how similar the hands are
    def _distance(self, a, b):
        if len(a) != len(b):
            raise ValueError("Both feature vectors need to be the same length")

        total = 0

        # Euclidean distance - square the difference in each feature sum them and take the square root
        if self.metric == "euclidean":
            for x, y in zip(a, b):
                total += (x - y) ** 2

            return total ** 0.5

        # Manhattan distance - add the absolute differences instead
        elif self.metric == "manhattan":
            for x, y in zip(a, b):
                total += abs(x - y)

            return total

        else:
            raise ValueError("Distance metric must be euclidean or manhattan")


    # Find the k closest training samples to one new hand feature vector
    def _get_neighbours(self, sample):
        distances = []

        # Compare the sample to every training example and keep both its distance and label.
        for features, label in zip(self.X_train, self.y_train):
            distance = self._distance(features, sample)
            distances.append((distance, label))

        # Sort by distance only then take the first k entries (the nearest neighbours)
        distances.sort(key=lambda item: item[0])

        return distances[:self.k]

    # Predict one ASL letter using a majority vote among the neighbours
    def _predict_one(self, sample):
        neighbours = self._get_neighbours(sample)
        votes = {}

        # The dictionary counts how many times each label appears in the k closest samples.
        for distance, label in neighbours:
            votes[label] = votes.get(label, 0) + 1

        # Return the most common label. If votes tie, max keeps the first label encountered
        # with that vote count (normally the closest of the tied labels)
        return max(votes, key=votes.get)

    # Predict all supplied feature vectors and return one letter per sample, in the same order
    def predict(self, X_test):
        if self.X_train is None:
            raise ValueError("Run fit() before predict()")
        predictions = []

        for sample in X_test:
            prediction = self._predict_one(sample)
            predictions.append(prediction)

        return predictions
