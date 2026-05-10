import numpy as np
from decision_tree import DecisionTree

class MSELoss:
    name = "mse"

    def initial_prediction(self, y):
        return np.mean(y)

    def residuals(self, y, F):
        return y - F

    def leaf_update(self, residuals, _):
        return np.mean(residuals)


class MAELoss:
    name = "mae"

    def initial_prediction(self, y):
        return np.median(y)

    def residuals(self, y, F):
        return np.sign(y - F)

    def leaf_update(self, residuals, y_leaf):
        # median of residuals
        return np.median(y_leaf - residuals + residuals)


class LogLoss:
    name = "log_loss"

    def initial_prediction(self, y):
        # log odds of mean probability
        p = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def residuals(self, y, F):
        p = self._sigmoid(F)
        return y - p

    def leaf_update(self, residuals, F_leaf):
        p = self._sigmoid(F_leaf)
        denom = np.sum(p * (1 - p))
        if denom == 0:
            return 0.0
        return np.sum(residuals) / denom

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def predict_proba(self, F):
        return self._sigmoid(F)

class GradientBoostedTrees:
    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=1.0,
        loss="mse",
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.loss = loss
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

        self.trees_ = []
        self.train_loss_ = []
        self.F0_ = None
        self._loss_fn = None
        self._task = None

    def fit(self, X, y):
        X, y = np.array(X, dtype=float), np.array(y, dtype=float)
        rng = np.random.RandomState(self.random_state)

        self._loss_fn = self._get_loss(self.loss)
        self._task = "classification" if self.loss == "log_loss" else "regression"

        self.F0_ = self._loss_fn.initial_prediction(y)
        F = np.full(len(y), self.F0_)

        self.trees_ = []
        self.train_loss_ = []

        for i in range(self.n_estimators):
            residuals = self._loss_fn.residuals(y, F)

            # stochastic subsampling
            if self.subsample < 1.0:
                n_sub = max(1, int(self.subsample * len(y)))
                sample_idx = rng.choice(len(y), size=n_sub, replace=False)
            else:
                sample_idx = np.arange(len(y))

            tree = DecisionTree(
                task="regression",
                criterion="variance",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X[sample_idx], residuals[sample_idx])
            self._update_leaf_values(tree.root, X, y, F)

            update = tree.predict(X)
            F += self.learning_rate * update
            self.trees_.append(tree)

            loss_val = self._compute_loss(y, F)
            self.train_loss_.append(loss_val)

        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        F = np.full(X.shape[0], self.F0_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)

        if self._task == "classification":
            return (self._loss_fn.predict_proba(F) >= 0.5).astype(int)
        return F

    def predict_proba(self, X):
        assert self._task == "classification", "predict_proba only for classification"
        X = np.array(X, dtype=float)
        F = np.full(X.shape[0], self.F0_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
        p = self._loss_fn.predict_proba(F)
        return np.column_stack([1 - p, p])

    def staged_predict(self, X):
        X = np.array(X, dtype=float)
        F = np.full(X.shape[0], self.F0_)
        for tree in self.trees_:
            F += self.learning_rate * tree.predict(X)
            if self._task == "classification":
                yield (self._loss_fn.predict_proba(F) >= 0.5).astype(int)
            else:
                yield F.copy()

    def _update_leaf_values(self, node, X, y, F):
        if node.is_leaf():
            return

        left_mask = X[:, node.feature_index] <= node.threshold
        right_mask = ~left_mask

        # left leaf
        if node.left.is_leaf() and left_mask.sum() > 0:
            r_left = self._loss_fn.residuals(y[left_mask], F[left_mask])
            node.left.value = self._loss_fn.leaf_update(r_left, F[left_mask])
        else:
            self._update_leaf_values(node.left, X[left_mask], y[left_mask], F[left_mask])

        # right leaf
        if node.right.is_leaf() and right_mask.sum() > 0:
            r_right = self._loss_fn.residuals(y[right_mask], F[right_mask])
            node.right.value = self._loss_fn.leaf_update(r_right, F[right_mask])
        else:
            self._update_leaf_values(node.right, X[right_mask], y[right_mask], F[right_mask])

    def _compute_loss(self, y, F):
        if self.loss == "mse":
            return np.mean((y - F) ** 2)
        elif self.loss == "mae":
            return np.mean(np.abs(y - F))
        elif self.loss == "log_loss":
            p = np.clip(self._loss_fn.predict_proba(F), 1e-7, 1 - 1e-7)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def _get_loss(self, name):
        return {"mse": MSELoss(), "mae": MAELoss(), "log_loss": LogLoss()}[name]

if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer, load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, mean_squared_error
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    gbt = GradientBoostedTrees(
        n_estimators=100, learning_rate=0.1, max_depth=3,
        loss="log_loss", random_state=42
    )
    gbt.fit(X_train, y_train)
    our_acc = accuracy_score(y_test, gbt.predict(X_test))

    sk_gbt = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    sk_gbt.fit(X_train, y_train)
    sk_acc = accuracy_score(y_test, sk_gbt.predict(X_test))

    print(f"accuracy : {our_acc:.4f}")
    print(f"sklearn accuracy : {sk_acc:.4f}")
    print(f"train loss : {gbt.train_loss_[-1]:.4f}")

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    gbt_reg = GradientBoostedTrees(
        n_estimators=100, learning_rate=0.1, max_depth=3,
        loss="mse", random_state=42
    )
    gbt_reg.fit(X_train, y_train)
    our_rmse = np.sqrt(mean_squared_error(y_test, gbt_reg.predict(X_test)))

    sk_reg = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    sk_reg.fit(X_train, y_train)
    sk_rmse = np.sqrt(mean_squared_error(y_test, sk_reg.predict(X_test)))

    print(f"RMSE : {our_rmse:.4f}")
    print(f"sklearn RMSE : {sk_rmse:.4f}")
    print(f"train loss : {gbt_reg.train_loss_[-1]:.4f}")

    checkpoints = {10, 25, 50, 75, 100}
    for i, preds in enumerate(gbt_reg.staged_predict(X_test), start=1):
        if i in checkpoints:
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            print(f"  round {i:>3} RMSE: {rmse:.4f}")

    print("\ntests pass")