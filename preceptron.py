class Perceptron:
    def __init__(self, learning_rate=0.1, epochs=100):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0

    def step(self, z):
        return 1 if z > 0 else 0

    def fit(self, X, y):
        n_features = len(X[0])
        self.weights = [0.0] * n_features

        for epoch in range(self.epochs):
            errors = 0
            for xi, yi in zip(X, y):
                z = sum(w * x for w, x in zip(self.weights, xi)) + self.bias
                pred = self.step(z)
                error = yi - pred
                if error != 0:
                    self.weights = [w + self.lr * error * x
                                    for w, x in zip(self.weights, xi)]
                    self.bias += self.lr * error
                    errors += 1
            print(f"Епоха {epoch+1}: помилок = {errors}")
            if errors == 0:
                print("Навчання завершено!")
                break

    def predict(self, X):
        results = []
        for xi in X:
            z = sum(w * x for w, x in zip(self.weights, xi)) + self.bias
            results.append(self.step(z))
        return results


# --- Навчання на функції AND ---
X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 0, 0, 1]

p = Perceptron(learning_rate=0.1, epochs=100)
p.fit(X, y)

print("\nРезультати:")
for xi, yi in zip(X, p.predict(X)):
    print(f"  {xi} → {yi}")
