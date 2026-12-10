"""problem_01.py - local explainability for tabular data (20/40 points)

Write the lines of code to fill in the blanks and make the unit tests pass.
Pay close attention to the instructions in the function docstring. Partial
credit will be awarded for non-passing unit tests.

Problems and parts of problems do not depend on each other. Be sure to move on
to the next problem if you get stuck on one problem.

**TIP**: To uncomment multiple lines in VS Code, highlight them and use
`Ctrl` + `/`.

Functions:
    problem_01: Returns the one-based number of the least important feature.
"""

import lime
import lime.lime_tabular
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from assignment.example_data.data_generation import generate_challenge_dataset


def problem_01() -> int:
    """Problem 01 (20 points).

    This problem involves using LIME to explain a classifier's decisions.
    Inside the blank space, write the code to pass the instance of the LIME
    explainer (created for you outside the blank space) a valid classifier to
    be used to generate the explanation and a sample to explain. Be sure that
    the classifier function passed to the explainer conforms to the signature
    that LIME expects.

    Pass the explainer the sample at index `explain_index`, the reference to
    the classifier function, and the number of features. Store the explanation
    in a variable called `explanation`. The code below the marked area uses
    the explanation for class 1 to find the feature with the smallest
    absolute weight.

    Only edit the code **inside** the marked area. Partial credit will be
    awarded for code that does not pass the unit test.

    Returns:
        The one-based feature number, as shown in `feature_names`.
    """
    x, y = generate_challenge_dataset(n_useless_features=1)

    x_train, x_test, y_train, _ = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=100, max_depth=15, random_state=42
    )

    clf.fit(x_train, y_train)

    explain_index = 200  # noqa: F841 - used in the student answer
    num_features = x.shape[1]
    feature_names = [str(idx) for idx in range(1, num_features + 1)]

    explainer = lime.lime_tabular.LimeTabularExplainer(  # noqa: F841
        x,
        mode="classification",
        feature_names=feature_names,
        class_names=["y=0", "y=1"],
        verbose=False,
        discretize_continuous=False,
    )

    # **** Start of your code *************************************************
    explanation = explainer.explain_instance(
        x_test[explain_index],
        clf.predict_proba,
        num_features=num_features,
    )
    # **** End of your code ***************************************************

    feature_index, _ = min(
        explanation.local_exp[1],  # type: ignore[name-defined]  # noqa: F821
        key=lambda feature: abs(feature[1]),
    )

    return int(feature_names[feature_index])


if __name__ == "__main__":
    # Run from the repository root to print the least important feature key.
    least_important_feature = problem_01()
    print(f"Least important feature is {least_important_feature}")
