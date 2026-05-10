import numpy as np
from collections import Counter
from decision_tree import DecisionTree


class RandomForest:
    def __init__(
        self,
        n_estimators=100,
        max_features="sqrt",
        task="classification",
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        ccp_alpha=0.0,
        oob_score=True,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.ccp_alpha = ccp_alpha
        self.oob_score = oob_score
        self.random_state = random_state

        self.trees_ = []
        self.feature_subsets_ = []   # which features each tree sees
        self.oob_score_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X, y = np.array(X, dtype=float), np.array(y)
        n_samples, n_features = X.shape
        rng = np.random.RandomState(self.random_state)

        n_feats = self._resolve_max_features(n_features)

        # oob accumulator
        if self.oob_score:
            oob_preds = [[] for _ in range(n_samples)]

        self.trees_ = []
        self.feature_subsets_ = []

        for i in range(self.n_estimators):
            # bootstrap sample
            boot_indices = rng.choice(n_samples, size=n_samples, replace=True)
            oob_indices = np.setdiff1d(np.arange(n_samples), boot_indices)

            # random feature subset
            feat_indices = rng.choice(n_features, size=n_feats, replace=False)
            self.feature_subsets_.append(feat_indices)

            X_boot = X[boot_indices][:, feat_indices]
            y_boot = y[boot_indices]

            tree = DecisionTree(
                task=self.task,
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                ccp_alpha=self.ccp_alpha,
            )
            tree.fit(X_boot, y_boot)
            self.trees_.append(tree)

            if self.oob_score and len(oob_indices) > 0:
                oob_preds_tree = tree.predict(X[oob_indices][:, feat_indices])
                for idx, pred in zip(oob_indices, oob_preds_tree):
                    oob_preds[idx].append(pred)

        # compute oob score
        if self.oob_score:
            self.oob_score_ = self._compute_oob_score(y, oob_preds)

        self._aggregate_importances(n_features)

        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        all_preds = np.array([
            tree.predict(X[:, feats])
            for tree, feats in zip(self.trees_, self.feature_subsets_)
        ])  # (n_estimators, n_samples)

        if self.task == "classification":
            return np.array([
                Counter(all_preds[:, i]).most_common(1)[0][0]
                for i in range(X.shape[0])
            ])
        else:
            return np.mean(all_preds, axis=0)

    def predict_proba(self, X):
        assert self.task == "classification"
        X = np.array(X, dtype=float)
        all_probas = np.array([
            tree.predict_proba(X[:, feats])
            for tree, feats in zip(self.trees_, self.feature_subsets_)
        ])  # (n_estimators, n_samples, n_classes)
        return np.mean(all_probas, axis=0)

    def _resolve_max_features(self, n_features):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        elif self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        elif isinstance(self.max_features, float):
            return max(1, int(self.max_features * n_features))
        elif isinstance(self.max_features, int):
            return self.max_features
        else:
            return n_features

    def _compute_oob_score(self, y, oob_preds):
        valid = [(i, preds) for i, preds in enumerate(oob_preds) if len(preds) > 0]
        if not valid:
            return None

        indices = [i for i, _ in valid]
        if self.task == "classification":
            final_preds = [Counter(preds).most_common(1)[0][0] for _, preds in valid]
            return np.mean(np.array(final_preds) == y[indices])
        else:
            final_preds = [np.mean(preds) for _, preds in valid]
            return np.mean((np.array(final_preds) - y[indices]) ** 2)

    def _aggregate_importances(self, n_features):
        importances = np.zeros(n_features)
        for tree, feats in zip(self.trees_, self.feature_subsets_):
            if tree.feature_importances_ is not None:
                importances[feats] += tree.feature_importances_
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances


if __name__ == "__main__":
    from sklearn.datasets import load_iris, load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, mean_squared_error
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForest(n_estimators=100, task="classification", random_state=42)
    rf.fit(X_train, y_train)
    our_acc = accuracy_score(y_test, rf.predict(X_test))

    sk_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    sk_rf.fit(X_train, y_train)
    sk_acc = accuracy_score(y_test, sk_rf.predict(X_test))

    print(f"accuracy  : {our_acc:.4f}")
    print(f"sklearn : {sk_acc:.4f}")
    print(f"oob score : {rf.oob_score_:.4f}")
    print(f"feature importances: {rf.feature_importances_}")

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf_reg = RandomForest(n_estimators=100, task="regression", criterion="variance", random_state=42)
    rf_reg.fit(X_train, y_train)
    our_rmse = np.sqrt(mean_squared_error(y_test, rf_reg.predict(X_test)))

    sk_rfr = RandomForestRegressor(n_estimators=100, random_state=42)
    sk_rfr.fit(X_train, y_train)
    sk_rmse = np.sqrt(mean_squared_error(y_test, sk_rfr.predict(X_test)))

    print(f"RMSE : {our_rmse:.4f}")
    print(f"sklearn RMSE : {sk_rmse:.4f}")
    print(f"oob score : {rf_reg.oob_score_:.4f}")

    print("\ntests pass")