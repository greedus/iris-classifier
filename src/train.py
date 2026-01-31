from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import joblib


def train_model(test_size:float, random_state:int):
    ## load dataset
    iris = load_iris()
    X = iris.data
    y = iris.target

    ## split dataset into training set and test set
    ## test_size: proportion of dataset to include in the test split
    ## random_state: controls the shuffling applied to the data before applying the split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = test_size, random_state = random_state)

    ## Define model and train it
    ## random_state: controls the randomness of the estimator
    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X_train, y_train)

    ## Predict the response for test dataset
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)
    save_confusion_matrix(cm)
    save_model(model)
    save_accuracy(accuracy)
    return accuracy

def save_model(model, filename="outputs/iris_decision_tree_model.joblib"):
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, filename)

def save_accuracy(accuracy, filename="outputs/accuracy.txt"):
    os.makedirs("outputs", exist_ok=True)
    with open(filename, "w") as f:
        f.write(f"Accuracy: {accuracy:.3f}\n")

def save_confusion_matrix(cm, filename="outputs/confusion_matrix.png"):
    sns.heatmap(cm, annot=True, fmt='d')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(filename)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of dataset to include in the test split")
    parser.add_argument("--random_state", type=int, default=42, help="Controls the randomness of the estimator and data splitting")
    args = parser.parse_args()
    accuracy = train_model(args.test_size, args.random_state)
    print(f"Model accuracy: {accuracy:.3f}")

    