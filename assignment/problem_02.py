"""problem_02.py - adversarial attack (20/40 points)

Write the lines of code to fill in the blanks and make the unit tests pass.
Pay close attention to the instructions in the function docstring. Partial
credit will be awarded for non-passing unit tests.

Problems and parts of problems do not depend on each other. Be sure to move on
to the next problem if you get stuck on one problem.

**TIP**: To uncomment multiple lines in VS Code, highlight them and use
`Ctrl` + `/`.

Functions:
    problem_02: Returns the accuracy of a basic ML problem after an attack
        has been applied.
"""

import numpy as np
from art.attacks.evasion import HopSkipJump  # noqa: F401
from art.estimators.classification import SklearnClassifier
from art.utils import load_mnist
from sklearn.ensemble import RandomForestClassifier


def problem_02() -> float:
    """Problem 02 (20 points).

    In this problem, you must use the Adversarial Robustness Toolbox (ART) to
    execute a HopSkipJump (HSJ) attack on a set of test samples.

    Use ART to instantiate the HSJ attack on the given classifier and then use
    the attack you instantiate to attack the samples in `samples_to_attack`.

    Save the adversarial samples in the variable `x_test_adversarial`
    so that the following line

    ```
    predictions = classifier.predict(x_test_adversarial)
    ```

    works without errors.

    Functions:
        problem_02: Returns the accuracy of inference on a set of samples
            after an attack is applied.
    """
    (x_train, y_train), (x_test, y_test), min_pixel_value, max_pixel_value = (
        load_mnist()
    )

    nb_samples_train = x_train.shape[0]
    nb_samples_test = x_test.shape[0]
    x_train = x_train.reshape((nb_samples_train, 28 * 28))
    x_test = x_test.reshape((nb_samples_test, 28 * 28))

    model = RandomForestClassifier(
        n_estimators=10, max_depth=3, random_state=42
    )

    classifier = SklearnClassifier(
        model=model, clip_values=(min_pixel_value, max_pixel_value)
    )

    classifier.fit(x_train, y_train)

    predictions = classifier.predict(x_test)
    benign_accuracy = np.sum(
        np.argmax(predictions, axis=1) == np.argmax(y_test, axis=1)
    ) / len(y_test)
    print(f"Accuracy on benign test examples: {benign_accuracy * 100}%")

    n_test_samples = 20
    samples_to_attack = x_test[0:n_test_samples]  # noqa: F841

    # **** Start of your code *************************************************
    # Create a HopSkipJump attack and use it to attack the samples_to_attack
    # Return a variable x_test_adversarial with the attacked samples

    # **** End of your code ***************************************************

    predictions = classifier.predict(x_test_adversarial)  # type: ignore[name-defined]  # noqa: F821
    accuracy = (
        np.sum(
            np.argmax(predictions, axis=1)
            == np.argmax(y_test[0:n_test_samples], axis=1)
        )
        / n_test_samples
    )
    print(f"Accuracy on adversarial test examples: {accuracy * 100}%")
    return float(accuracy)


if __name__ == "__main__":
    # Run from the repository root to print benign and adversarial accuracy.
    _ = problem_02()
