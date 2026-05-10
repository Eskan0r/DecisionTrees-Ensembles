import numpy as np
from collections import Counter

class Node:
    def __init__(
        self,
        feature_index=None,
        threshold=None,
        left=None,
        right=None,
        value=None,
        impurity=None,
        n_samples=None,
    ):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.impurity = impurity
        self.n_samples = n_samples

    def is_leaf(self):
        return self.value is not None

class DecisionTree:
    def __init__(
        self,
        task="classification",
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        ccp_alpha=0.0,
    ):
        # validate inputs
        assert task in ("classification", "regression"), \
            "task must be 'classification' or 'regression'"
        assert criterion in ("gini", "entropy", "variance"), \
            "criterion must be 'gini', 'entropy', or 'variance'"

        self.task = task
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.ccp_alpha = ccp_alpha

        self.root = None
        self.n_features_ = None
        self.classes_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)

        self.n_features_ = X.shape[1]

        if self.task == "classification":
            self.classes_ = np.unique(y)

        self._importance_accumulator = np.zeros(self.n_features_)

        self.root = self._grow(X, y, depth=0)

        if self.ccp_alpha > 0.0:
            self.root = self._prune(self.root, X, y)

        # normalize
        total = self._importance_accumulator.sum()
        if total > 0:
            self.feature_importances_ = self._importance_accumulator / total
        else:
            self.feature_importances_ = self._importance_accumulator

        return self

    def predict(self, X):
        X = np.array(X, dtype=float)
        return np.array([self._traverse(x, self.root) for x in X])

    def predict_proba(self, X):
        assert self.task == "classification", \
            "predict_proba is only available for classification"
        X = np.array(X, dtype=float)
        return np.array([self._traverse_proba(x, self.root) for x in X])

    def _grow(self, X, y, depth):
        n_samples, n_features = X.shape

        # stop?

        # too few samples to split further
        if n_samples < self.min_samples_split:
            return self._make_leaf(y, n_samples)

        # max depth
        if self.max_depth is not None and depth >= self.max_depth:
            return self._make_leaf(y, n_samples)

        # pure node
        if len(np.unique(y)) == 1:
            return self._make_leaf(y, n_samples)

        best = self._best_split(X, y)

        # make a leaf
        if best is None:
            return self._make_leaf(y, n_samples)

        feat_idx, threshold, left_mask, right_mask, impurity_reduction = best

        self._importance_accumulator[feat_idx] += impurity_reduction

        left_child = self._grow(X[left_mask], y[left_mask], depth + 1)
        right_child = self._grow(X[right_mask], y[right_mask], depth + 1)

        return Node(
            feature_index=feat_idx,
            threshold=threshold,
            left=left_child,
            right=right_child,
            impurity=self._node_impurity(y),
            n_samples=n_samples,
        )

    def _make_leaf(self, y, n_samples):
        if self.task == "classification":
            value = Counter(y).most_common(1)[0][0]
            proba = np.zeros(len(self.classes_))
            for i, c in enumerate(self.classes_):
                proba[i] = np.sum(y == c) / len(y)
        else:
            value = np.mean(y)
            proba = None

        leaf = Node(value=value, n_samples=n_samples, impurity=self._node_impurity(y))
        leaf._proba = proba
        return leaf

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        parent_impurity = self._node_impurity(y)

        best_gain = -np.inf
        best_split = None

        for feat_idx in range(n_features):
            col = X[:, feat_idx]

            unique_vals = np.unique(col)
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

            for threshold in thresholds:
                left_mask = col <= threshold
                right_mask = ~left_mask

                if left_mask.sum() < self.min_samples_leaf or \
                   right_mask.sum() < self.min_samples_leaf:
                    continue

                n_left = left_mask.sum()
                n_right = right_mask.sum()

                child_impurity = (
                    (n_left / n_samples) * self._node_impurity(y[left_mask]) +
                    (n_right / n_samples) * self._node_impurity(y[right_mask])
                )

                # info gain
                gain = parent_impurity - child_impurity

                if gain > best_gain:
                    best_gain = gain
                    best_split = (feat_idx, threshold, left_mask, right_mask,
                                  gain * n_samples)  # weight by samples for importance

        return best_split
    
    def _node_impurity(self, y):
        if len(y) == 0:
            return 0.0

        if self.criterion == "gini":
            return self._gini(y)
        elif self.criterion == "entropy":
            return self._entropy(y)
        elif self.criterion == "variance":
            return self._variance(y)

    def _gini(self, y):
        n = len(y)
        counts = np.bincount(y.astype(int)) if self.task == "classification" else None

        if self.task == "classification":
            probs = counts / n
            return 1.0 - np.sum(probs ** 2)
        else:
            return self._variance(y)

    def _entropy(self, y):
        n = len(y)
        counts = np.bincount(y.astype(int))
        probs = counts[counts > 0] / n        # Ignore zero counts (log(0) undefined)
        return -np.sum(probs * np.log2(probs))

    def _variance(self, y):
        if len(y) == 0:
            return 0.0
        return np.var(y)

    def _traverse(self, x, node):
        if node.is_leaf():
            return node.value

        if x[node.feature_index] <= node.threshold:
            return self._traverse(x, node.left)
        else:
            return self._traverse(x, node.right)

    def _traverse_proba(self, x, node):
        if node.is_leaf():
            return node._proba

        if x[node.feature_index] <= node.threshold:
            return self._traverse_proba(x, node.left)
        else:
            return self._traverse_proba(x, node.right)

    def _prune(self, node, X, y):
        if node.is_leaf():
            return node

        if not node.left.is_leaf():
            node.left = self._prune(node.left, X[X[:, node.feature_index] <= node.threshold],
                                    y[X[:, node.feature_index] <= node.threshold])
        if not node.right.is_leaf():
            node.right = self._prune(node.right, X[X[:, node.feature_index] > node.threshold],
                                     y[X[:, node.feature_index] > node.threshold])

        n_leaves = self._count_leaves(node)
        error_tree = self._subtree_error(node, X, y)
        error_leaf = self._leaf_error(y)

        if error_leaf <= error_tree + self.ccp_alpha * (n_leaves - 1):
            return self._make_leaf(y, len(y))

        return node

    def _count_leaves(self, node):
        if node.is_leaf():
            return 1
        return self._count_leaves(node.left) + self._count_leaves(node.right)

    def _subtree_error(self, node, X, y):
        if len(y) == 0:
            return 0.0
        preds = np.array([self._traverse(x, node) for x in X])
        if self.task == "classification":
            return np.mean(preds != y)
        else:
            return np.mean((preds - y) ** 2)

    def _leaf_error(self, y):
        if len(y) == 0:
            return 0.0
        if self.task == "classification":
            majority_count = Counter(y).most_common(1)[0][1]
            return 1.0 - (majority_count / len(y))
        else:
            return np.var(y)
        
    def print_tree(self, feature_names=None, class_names=None):
        self._print_node(self.root, feature_names, class_names, indent="")

    def _print_node(self, node, feature_names, class_names, indent):
        if node.is_leaf():
            if self.task == "classification" and class_names is not None:
                label = class_names[int(node.value)]
            else:
                label = f"{node.value:.4f}" if isinstance(node.value, float) else node.value
            print(f"{indent}leaf -> predict: {label}  (n={node.n_samples})")
        else:
            fname = feature_names[node.feature_index] if feature_names else \
                    f"feature[{node.feature_index}]"
            print(f"{indent}[{fname} <= {node.threshold:.4f}]  "
                  f"impurity={node.impurity:.4f}  n={node.n_samples}")
            print(f"{indent}|-- TRUE:")
            self._print_node(node.left, feature_names, class_names, indent + "|   ")
            print(f"{indent}|__ FALSE:")
            self._print_node(node.right, feature_names, class_names, indent + "    ")

    def get_depth(self):
        return self._depth(self.root)

    def _depth(self, node):
        if node is None or node.is_leaf():
            return 0
        return 1 + max(self._depth(node.left), self._depth(node.right))

    def get_n_leaves(self):
        return self._count_leaves(self.root)

if __name__ == "__main__":
    from sklearn.datasets import load_iris, load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, mean_squared_error
    from sklearn.tree import DecisionTreeClassifier as SklearnDTC

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    # mine
    our_tree = DecisionTree(task="classification", criterion="gini", max_depth=5)
    our_tree.fit(X_train, y_train)
    our_preds = our_tree.predict(X_test)
    our_acc = accuracy_score(y_test, our_preds)

    # sklearn
    sk_tree = SklearnDTC(criterion="gini", max_depth=5, random_state=42)
    sk_tree.fit(X_train, y_train)
    sk_acc = accuracy_score(y_test, sk_tree.predict(X_test))

    print(f"mine : {our_acc:.4f}")
    print(f"sklearn : {sk_acc:.4f}")
    print(f"depth : {our_tree.get_depth()}")
    print(f"# leaves : {our_tree.get_n_leaves()}")
    print(f"\nfeature importances: {our_tree.feature_importances_}")
    print("\ntree structure:")
    our_tree.print_tree(
        feature_names=iris.feature_names,
        class_names=list(iris.target_names)
    )

    diabetes = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        diabetes.data, diabetes.target, test_size=0.2, random_state=42
    )

    reg_tree = DecisionTree(task="regression", criterion="variance", max_depth=5)
    reg_tree.fit(X_train, y_train)
    reg_preds = reg_tree.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, reg_preds))

    print(f"RMSE : {rmse:.4f}")
    print(f"depth : {reg_tree.get_depth()}")
    print(f"# leaves : {reg_tree.get_n_leaves()}")

    print("\ntests pass")