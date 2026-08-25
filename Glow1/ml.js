// Client-side Machine Learning Library for Student Performance Prediction System
// Pure JS implementation of: Train/Test Split, MinMaxScaler, Logistic Regression, Decision Tree, Naive Bayes, SVM, and Metrics.

// ----------------------------------------------------
// 1. Data Processing Utilities
// ----------------------------------------------------

/**
 * Shuffles and splits a dataset into training and testing sets.
 * @param {Array} data - Array of student records
 * @param {number} trainRatio - Ratio of training data (e.g., 0.8)
 * @returns {Object} Object containing train and test datasets
 */
function trainTestSplit(data, trainRatio = 0.8) {
    // Clone array to avoid side effects
    const shuffled = [...data];
    // Fisher-Yates Shuffle
    for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const splitIndex = Math.floor(shuffled.length * trainRatio);
    return {
        train: shuffled.slice(0, splitIndex),
        test: shuffled.slice(splitIndex)
    };
}

/**
 * Normalizes features to range [0, 1] using training set statistics.
 */
class MinMaxScaler {
    constructor() {
        this.mins = [];
        this.maxs = [];
        this.featureCount = 0;
    }

    /**
     * Finds the min and max for each feature column.
     * @param {Array<Array<number>>} X - Matrix of shape (N, D)
     */
    fit(X) {
        if (X.length === 0) return;
        this.featureCount = X[0].length;
        this.mins = new Array(this.featureCount).fill(Infinity);
        this.maxs = new Array(this.featureCount).fill(-Infinity);

        for (let i = 0; i < X.length; i++) {
            for (let j = 0; j < this.featureCount; j++) {
                if (X[i][j] < this.mins[j]) this.mins[j] = X[i][j];
                if (X[i][j] > this.maxs[j]) this.maxs[j] = X[i][j];
            }
        }
    }

    /**
     * Transforms data based on fitted mins and maxs.
     * @param {Array<Array<number>>} X - Matrix of shape (N, D)
     * @returns {Array<Array<number>>} Normalized matrix
     */
    transform(X) {
        return X.map(row => {
            return row.map((val, j) => {
                const range = this.maxs[j] - this.mins[j];
                if (range === 0) return 0;
                return (val - this.mins[j]) / range;
            });
        });
    }

    /**
     * Fits and transforms the data in one step.
     */
    fitTransform(X) {
        this.fit(X);
        return this.transform(X);
    }
}


// ----------------------------------------------------
// 2. Logistic Regression (Binary and One-vs-Rest Multi-Class)
// ----------------------------------------------------

class LogisticRegressionBinary {
    constructor(learningRate = 0.1, epochs = 200) {
        this.lr = learningRate;
        this.epochs = epochs;
        this.weights = [];
        this.bias = 0;
    }

    sigmoid(z) {
        return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z)))); // clamp z to avoid overflow
    }

    /**
     * Trains a binary logistic regression model.
     * Labels must be 0 or 1.
     */
    fit(X, y, callback = null) {
        const numSamples = X.length;
        const numFeatures = X[0].length;
        this.weights = new Array(numFeatures).fill(0).map(() => (Math.random() - 0.5) * 0.1);
        this.bias = 0;

        for (let epoch = 0; epoch < this.epochs; epoch++) {
            let loss = 0;
            const dw = new Array(numFeatures).fill(0);
            let db = 0;

            for (let i = 0; i < numSamples; i++) {
                const xi = X[i];
                const yi = y[i];
                
                // Dot product
                let z = this.bias;
                for (let j = 0; j < numFeatures; j++) {
                    z += xi[j] * this.weights[j];
                }
                
                const yPred = this.sigmoid(z);
                
                // Cross-entropy loss (accumulating for log)
                loss += - (yi * Math.log(yPred + 1e-15) + (1 - yi) * Math.log(1 - yPred + 1e-15));
                
                // Error gradient
                const error = yPred - yi;
                
                for (let j = 0; j < numFeatures; j++) {
                    dw[j] += error * xi[j];
                }
                db += error;
            }

            // Update weights & bias
            for (let j = 0; j < numFeatures; j++) {
                this.weights[j] -= (this.lr / numSamples) * dw[j];
            }
            this.bias -= (this.lr / numSamples) * db;
            
            loss /= numSamples;

            if (callback && epoch % 20 === 0) {
                callback(epoch, loss);
            }
        }
    }

    predictProb(xi) {
        let z = this.bias;
        for (let j = 0; j < xi.length; j++) {
            z += xi[j] * this.weights[j];
        }
        return this.sigmoid(z);
    }
}

/**
 * General Logistic Regression class supporting binary and multi-class via One-Vs-Rest
 */
class LogisticRegression {
    constructor(learningRate = 0.5, epochs = 300) {
        this.lr = learningRate;
        this.epochs = epochs;
        this.classifiers = {};
        this.classes = [];
        this.isMultiClass = false;
        this.featureWeights = []; // for plotting feature importance
    }

    fit(X, y, callback = null) {
        // Unique classes
        this.classes = [...new Set(y)];
        
        if (this.classes.length <= 2) {
            // Binary classification
            this.isMultiClass = false;
            // Map labels to 0 and 1. We assume the alphabet/lexicon or the order.
            // Let's explicitly define standard: positive label is classes[0]
            const posClass = this.classes.includes("Pass") ? "Pass" : this.classes[0];
            const binaryY = y.map(val => (val === posClass ? 1 : 0));
            
            const lrBin = new LogisticRegressionBinary(this.lr, this.epochs);
            lrBin.fit(X, binaryY, callback);
            this.classifiers[posClass] = lrBin;
            
            // Map feature weights
            this.featureWeights = lrBin.weights;
        } else {
            // Multi-class classification (One-vs-Rest)
            this.isMultiClass = true;
            const numFeatures = X[0].length;
            this.featureWeights = new Array(numFeatures).fill(0);

            let totalClasses = this.classes.length;
            this.classes.forEach((c, idx) => {
                // Train a binary classifier for this class vs others
                const binaryY = y.map(val => (val === c ? 1 : 0));
                const lrBin = new LogisticRegressionBinary(this.lr, this.epochs);
                
                lrBin.fit(X, binaryY, (epoch, loss) => {
                    if (callback && idx === 0) { // report logs from the first classifier as sample
                        callback(epoch, loss);
                    }
                });
                
                this.classifiers[c] = lrBin;

                // Accumulate absolute weight values for global importance indicators
                for (let j = 0; j < numFeatures; j++) {
                    this.featureWeights[j] += Math.abs(lrBin.weights[j]) / totalClasses;
                }
            });
        }
    }

    predict(X) {
        return X.map(xi => {
            if (!this.isMultiClass) {
                // Binary predict
                const posClass = Object.keys(this.classifiers)[0];
                const prob = this.classifiers[posClass].predictProb(xi);
                // Find negative class label
                const negClass = this.classes.find(c => c !== posClass) || "Fail";
                return prob >= 0.5 ? posClass : negClass;
            } else {
                // Multi-class select highest probability
                let bestClass = null;
                let maxProb = -1;
                for (let c of this.classes) {
                    const prob = this.classifiers[c].predictProb(xi);
                    if (prob > maxProb) {
                        maxProb = prob;
                        bestClass = c;
                    }
                }
                return bestClass;
            }
        });
    }

    // Returns probability breakdown for single prediction
    predictDetails(xi) {
        const details = {};
        if (!this.isMultiClass) {
            const posClass = Object.keys(this.classifiers)[0];
            const prob = this.classifiers[posClass].predictProb(xi);
            const negClass = this.classes.find(c => c !== posClass) || "Fail";
            details[posClass] = prob;
            details[negClass] = 1 - prob;
        } else {
            let total = 0;
            for (let c of this.classes) {
                const prob = this.classifiers[c].predictProb(xi);
                details[c] = prob;
                total += prob;
            }
            // Normalize probabilities to sum up to 1 (Softmax approximation)
            if (total > 0) {
                for (let c in details) {
                    details[c] = details[c] / total;
                }
            }
        }
        return details;
    }
}


// ----------------------------------------------------
// 3. Decision Tree Classifier
// ----------------------------------------------------

class DecisionTreeNode {
    constructor(feature = null, threshold = null, left = null, right = null, value = null) {
        this.feature = feature;      // Index of feature to split on
        this.threshold = threshold;  // Numerical threshold value for split
        this.left = left;            // Left sub-tree (features <= threshold)
        this.right = right;          // Right sub-tree (features > threshold)
        this.value = value;          // Prediction value (if leaf node)
    }

    isLeaf() {
        return this.value !== null;
    }
}

class DecisionTree {
    constructor(maxDepth = 5, minSamplesSplit = 2) {
        this.maxDepth = maxDepth;
        this.minSamplesSplit = minSamplesSplit;
        this.root = null;
        this.featureWeights = [];
    }

    // Helper: calculate Gini Impurity
    calculateGini(labels) {
        if (labels.length === 0) return 0;
        const counts = {};
        labels.forEach(l => counts[l] = (counts[l] || 0) + 1);
        
        let sumSquaredProb = 0;
        for (let l in counts) {
            const prob = counts[l] / labels.length;
            sumSquaredProb += prob * prob;
        }
        return 1 - sumSquaredProb;
    }

    // Helper: split X and y based on a feature index and threshold
    splitData(X, y, featureIndex, threshold) {
        const leftX = [], leftY = [];
        const rightX = [], rightY = [];

        for (let i = 0; i < X.length; i++) {
            if (X[i][featureIndex] <= threshold) {
                leftX.push(X[i]);
                leftY.push(y[i]);
            } else {
                rightX.push(X[i]);
                rightY.push(y[i]);
            }
        }
        return { leftX, leftY, rightX, rightY };
    }

    // Recursive tree building function
    buildTree(X, y, depth = 0) {
        const numSamples = X.length;
        const numFeatures = numSamples > 0 ? X[0].length : 0;
        
        // Find class distributions
        const labelCounts = {};
        y.forEach(l => labelCounts[l] = (labelCounts[l] || 0) + 1);
        const uniqueLabels = Object.keys(labelCounts);

        // Base cases: single label, depth exceeded, or too few samples
        if (uniqueLabels.length === 1) {
            return new DecisionTreeNode(null, null, null, null, uniqueLabels[0]);
        }
        if (depth >= this.maxDepth || numSamples < this.minSamplesSplit) {
            // Return majority vote label
            let majorityLabel = null;
            let maxCount = -1;
            for (let l in labelCounts) {
                if (labelCounts[l] > maxCount) {
                    maxCount = labelCounts[l];
                    majorityLabel = l;
                }
            }
            return new DecisionTreeNode(null, null, null, null, majorityLabel);
        }

        // Find best split
        let bestGiniGain = -1;
        let bestFeature = null;
        let bestThreshold = null;
        let bestSplits = null;

        const currentGini = this.calculateGini(y);

        for (let f = 0; f < numFeatures; f++) {
            // Get all unique values in feature column f
            const values = X.map(row => row[f]);
            const uniqueValues = [...new Set(values)].sort((a, b) => a - b);

            // Check splits between consecutive unique values
            for (let idx = 0; idx < uniqueValues.length - 1; idx++) {
                const threshold = (uniqueValues[idx] + uniqueValues[idx + 1]) / 2;
                const { leftX, leftY, rightX, rightY } = this.splitData(X, y, f, threshold);

                if (leftY.length === 0 || rightY.length === 0) continue;

                // Weighted Gini impurity of split
                const wGini = (leftY.length / numSamples) * this.calculateGini(leftY) +
                              (rightY.length / numSamples) * this.calculateGini(rightY);
                const giniGain = currentGini - wGini;

                if (giniGain > bestGiniGain) {
                    bestGiniGain = giniGain;
                    bestFeature = f;
                    bestThreshold = threshold;
                    bestSplits = { leftX, leftY, rightX, rightY };
                }
            }
        }

        // If no split improves Gini impurity, return leaf
        if (bestGiniGain <= 0 || !bestSplits) {
            let majorityLabel = null;
            let maxCount = -1;
            for (let l in labelCounts) {
                if (labelCounts[l] > maxCount) {
                    maxCount = labelCounts[l];
                    majorityLabel = l;
                }
            }
            return new DecisionTreeNode(null, null, null, null, majorityLabel);
        }

        // Feature importance accumulator (accumulate gini gains)
        this.accumulateImportance[bestFeature] += bestGiniGain * numSamples;

        // Build left and right children recursively
        const leftSubtree = this.buildTree(bestSplits.leftX, bestSplits.leftY, depth + 1);
        const rightSubtree = this.buildTree(bestSplits.rightX, bestSplits.rightY, depth + 1);

        return new DecisionTreeNode(bestFeature, bestThreshold, leftSubtree, rightSubtree, null);
    }

    fit(X, y) {
        if (X.length === 0) return;
        
        // Initialize feature importances
        const numFeatures = X[0].length;
        this.accumulateImportance = new Array(numFeatures).fill(0);

        this.root = this.buildTree(X, y);

        // Normalize importances
        const sumImportance = this.accumulateImportance.reduce((a, b) => a + b, 0);
        if (sumImportance > 0) {
            this.featureWeights = this.accumulateImportance.map(val => val / sumImportance);
        } else {
            this.featureWeights = new Array(numFeatures).fill(1 / numFeatures);
        }
    }

    predictRow(node, xi) {
        if (node.isLeaf()) {
            return node.value;
        }
        if (xi[node.feature] <= node.threshold) {
            return this.predictRow(node.left, xi);
        } else {
            return this.predictRow(node.right, xi);
        }
    }

    predict(X) {
        return X.map(xi => this.predictRow(this.root, xi));
    }

    // Detailed explanation of decision traversal path
    explainRow(node, xi, featureNames, explanation = []) {
        if (node.isLeaf()) {
            explanation.push(`Predicted Class: **${node.value}** (Leaf Node reached)`);
            return { prediction: node.value, path: explanation };
        }
        
        const featureName = featureNames[node.feature] || `Feature ${node.feature}`;
        const val = xi[node.feature];
        
        if (val <= node.threshold) {
            explanation.push(`* ${featureName} (${val.toFixed(1)}) <= threshold (${node.threshold.toFixed(2)}) &rarr; go Left`);
            return this.explainRow(node.left, xi, featureNames, explanation);
        } else {
            explanation.push(`* ${featureName} (${val.toFixed(1)}) > threshold (${node.threshold.toFixed(2)}) &rarr; go Right`);
            return this.explainRow(node.right, xi, featureNames, explanation);
        }
    }

    predictDetails(xi) {
        // Return simulated voting probabilities based on class distributions at leaf (simplified to binary probability)
        // For decision tree, we can output 100% confidence for simplicity, or relative node support
        // We will output a binary state for representation
        const label = this.predict([xi])[0];
        const details = {};
        details[label] = 1.0;
        return details;
    }
}


// ----------------------------------------------------
// 4. Gaussian Naive Bayes Classifier
// ----------------------------------------------------

class NaiveBayes {
    constructor() {
        this.classes = [];
        this.priors = {};
        this.means = {};     // { classLabel: [mean_feat0, mean_feat1, ...] }
        this.variances = {}; // { classLabel: [var_feat0, var_feat1, ...] }
        this.featureWeights = []; // Approximate importance based on feature variance separation
    }

    fit(X, y) {
        const numSamples = X.length;
        const numFeatures = X[0].length;
        
        // Find unique classes
        this.classes = [...new Set(y)];
        
        this.classes.forEach(c => {
            // Filter samples for class c
            const Xc = X.filter((_, idx) => y[idx] === c);
            const count = Xc.length;
            
            // Prior probability
            this.priors[c] = count / numSamples;
            
            // Calculate means for each feature
            this.means[c] = new Array(numFeatures).fill(0);
            for (let f = 0; f < numFeatures; f++) {
                const sum = Xc.reduce((acc, row) => acc + row[f], 0);
                this.means[c][f] = sum / count;
            }
            
            // Calculate variances for each feature (with small constant epsilon to prevent divide by zero)
            const epsilon = 1e-4;
            this.variances[c] = new Array(numFeatures).fill(0);
            for (let f = 0; f < numFeatures; f++) {
                const sumSquares = Xc.reduce((acc, row) => acc + Math.pow(row[f] - this.means[c][f], 2), 0);
                this.variances[c][f] = (sumSquares / count) + epsilon;
            }
        });

        // Compute approximate feature weights based on class separation:
        // features where means are very different between classes have higher importance.
        this.featureWeights = new Array(numFeatures).fill(0);
        if (this.classes.length >= 2) {
            for (let f = 0; f < numFeatures; f++) {
                let meanDiff = 0;
                let comparisons = 0;
                for (let i = 0; i < this.classes.length; i++) {
                    for (let j = i + 1; j < this.classes.length; j++) {
                        meanDiff += Math.abs(this.means[this.classes[i]][f] - this.means[this.classes[j]][f]);
                        comparisons++;
                    }
                }
                this.featureWeights[f] = comparisons > 0 ? meanDiff / comparisons : 0;
            }
            // Normalize weights
            const sumWeights = this.featureWeights.reduce((a, b) => a + b, 0);
            if (sumWeights > 0) {
                this.featureWeights = this.featureWeights.map(w => w / sumWeights);
            } else {
                this.featureWeights = new Array(numFeatures).fill(1 / numFeatures);
            }
        } else {
            this.featureWeights = new Array(numFeatures).fill(1 / numFeatures);
        }
    }

    calculateProbabilityDensity(xVal, mean, variance) {
        const exponent = Math.exp(-Math.pow(xVal - mean, 2) / (2 * variance));
        return (1 / Math.sqrt(2 * Math.PI * variance)) * exponent;
    }

    predictProb(xi) {
        const likelihoods = {};
        let total = 0;

        this.classes.forEach(c => {
            // P(c)
            let logPost = Math.log(this.priors[c]);
            
            // + sum(log(P(x_j | c)))
            for (let f = 0; f < xi.length; f++) {
                const pdf = this.calculateProbabilityDensity(xi[f], this.means[c][f], this.variances[c][f]);
                logPost += Math.log(pdf + 1e-15); // prevent log(0)
            }
            
            // Store exponent of log probability to approximate likelihood
            const score = Math.exp(Math.max(-100, logPost)); // bound log exponents to prevent subflow
            likelihoods[c] = score;
            total += score;
        });

        // Normalize to sum up to 1
        if (total > 0) {
            for (let c in likelihoods) {
                likelihoods[c] = likelihoods[c] / total;
            }
        } else {
            // Fallback to uniform priors if numerical underflow occurred
            this.classes.forEach(c => likelihoods[c] = this.priors[c]);
        }
        
        return likelihoods;
    }

    predict(X) {
        return X.map(xi => {
            const probs = this.predictProb(xi);
            let bestClass = null;
            let maxProb = -1;
            for (let c in probs) {
                if (probs[c] > maxProb) {
                    maxProb = probs[c];
                    bestClass = c;
                }
            }
            return bestClass;
        });
    }

    predictDetails(xi) {
        return this.predictProb(xi);
    }
}


// ----------------------------------------------------
// 5. Support Vector Machine (Linear SVM via SGD)
// ----------------------------------------------------

class SVMBinary {
    constructor(learningRate = 0.01, lambda = 0.01, epochs = 200) {
        this.lr = learningRate;
        this.lambda = lambda; // Regularization parameter
        this.epochs = epochs;
        this.weights = [];
        this.bias = 0;
    }

    fit(X, y) {
        const numSamples = X.length;
        const numFeatures = X[0].length;
        this.weights = new Array(numFeatures).fill(0).map(() => (Math.random() - 0.5) * 0.1);
        this.bias = 0;

        for (let epoch = 0; epoch < this.epochs; epoch++) {
            // Dynamic learning rate decay
            const eta = this.lr / (1 + epoch * 0.005);
            
            for (let i = 0; i < numSamples; i++) {
                const xi = X[i];
                const yi = y[i]; // must be +1 or -1
                
                // Decision function: w . x + b
                let score = this.bias;
                for (let j = 0; j < numFeatures; j++) {
                    score += xi[j] * this.weights[j];
                }
                
                // Hinge loss condition: y_i * (w . x_i + b) < 1
                if (yi * score < 1) {
                    // Update weights with misclassification gradient
                    for (let j = 0; j < numFeatures; j++) {
                        this.weights[j] -= eta * (this.lambda * this.weights[j] - yi * xi[j]);
                    }
                    this.bias += eta * yi;
                } else {
                    // Update weights with only regularization gradient
                    for (let j = 0; j < numFeatures; j++) {
                        this.weights[j] -= eta * this.lambda * this.weights[j];
                    }
                }
            }
        }
    }

    // Outputs decision score value (distance from margin hyperplane)
    getDecisionValue(xi) {
        let score = this.bias;
        for (let j = 0; j < xi.length; j++) {
            score += xi[j] * this.weights[j];
        }
        return score;
    }
}

/**
 * Multi-class SVM implementing One-vs-Rest linear classifiers
 */
class SVM {
    constructor(learningRate = 0.01, lambda = 0.01, epochs = 200) {
        this.lr = learningRate;
        this.lambda = lambda;
        this.epochs = epochs;
        this.classifiers = {};
        this.classes = [];
        this.isMultiClass = false;
        this.featureWeights = [];
    }

    fit(X, y) {
        this.classes = [...new Set(y)];

        if (this.classes.length <= 2) {
            this.isMultiClass = false;
            const posClass = this.classes.includes("Pass") ? "Pass" : this.classes[0];
            
            // Map labels to +1 (target class) and -1 (other)
            const binaryY = y.map(val => (val === posClass ? 1 : -1));
            
            const svmBin = new SVMBinary(this.lr, this.lambda, this.epochs);
            svmBin.fit(X, binaryY);
            
            this.classifiers[posClass] = svmBin;
            this.featureWeights = svmBin.weights;
        } else {
            this.isMultiClass = true;
            const numFeatures = X[0].length;
            this.featureWeights = new Array(numFeatures).fill(0);

            let totalClasses = this.classes.length;
            this.classes.forEach(c => {
                const binaryY = y.map(val => (val === c ? 1 : -1));
                const svmBin = new SVMBinary(this.lr, this.lambda, this.epochs);
                svmBin.fit(X, binaryY);
                this.classifiers[c] = svmBin;

                // Accumulate weights
                for (let j = 0; j < numFeatures; j++) {
                    this.featureWeights[j] += Math.abs(svmBin.weights[j]) / totalClasses;
                }
            });
        }
    }

    predict(X) {
        return X.map(xi => {
            if (!this.isMultiClass) {
                const posClass = Object.keys(this.classifiers)[0];
                const score = this.classifiers[posClass].getDecisionValue(xi);
                const negClass = this.classes.find(c => c !== posClass) || "Fail";
                return score >= 0 ? posClass : negClass;
            } else {
                // Return class with highest decision value (Argmax of hyperplanes)
                let bestClass = null;
                let maxScore = -Infinity;
                for (let c of this.classes) {
                    const score = this.classifiers[c].getDecisionValue(xi);
                    if (score > maxScore) {
                        maxScore = score;
                        bestClass = c;
                    }
                }
                return bestClass;
            }
        });
    }

    predictDetails(xi) {
        const details = {};
        if (!this.isMultiClass) {
            const posClass = Object.keys(this.classifiers)[0];
            const score = this.classifiers[posClass].getDecisionValue(xi);
            const negClass = this.classes.find(c => c !== posClass) || "Fail";
            
            // Map distance score to pseudo-probability via platt scaling approximation
            const prob = 1 / (1 + Math.exp(-score));
            details[posClass] = prob;
            details[negClass] = 1 - prob;
        } else {
            let scores = {};
            let minScore = Infinity;
            let sumExp = 0;
            
            for (let c of this.classes) {
                const score = this.classifiers[c].getDecisionValue(xi);
                scores[c] = score;
                if (score < minScore) minScore = score;
            }

            // Softmax over decision boundary scores to approximate probability
            for (let c of this.classes) {
                scores[c] = Math.exp(scores[c]);
                sumExp += scores[c];
            }

            if (sumExp > 0) {
                for (let c of this.classes) {
                    details[c] = scores[c] / sumExp;
                }
            } else {
                this.classes.forEach(c => details[c] = 1 / this.classes.length);
            }
        }
        return details;
    }
}


// ----------------------------------------------------
// 6. Evaluation Metrics Engine
// ----------------------------------------------------

/**
 * Calculates classification metrics.
 * @param {Array} yTrue - Ground truth class labels
 * @param {Array} yPred - Predicted class labels
 * @returns {Object} Accuracy, Precision, Recall, F1, and Confusion Matrix
 */
function evaluateModelMetrics(yTrue, yPred) {
    const totalSamples = yTrue.length;
    if (totalSamples === 0) return null;

    // 1. Calculate overall accuracy
    let correctCount = 0;
    for (let i = 0; i < totalSamples; i++) {
        if (yTrue[i] === yPred[i]) correctCount++;
    }
    const accuracy = correctCount / totalSamples;

    // Check if it's binary ("Pass", "Fail")
    const uniqueLabels = [...new Set(yTrue)];
    
    if (uniqueLabels.length <= 2 && uniqueLabels.includes("Pass")) {
        // Binary specific: TP, FP, FN, TN (Pass is positive, Fail is negative)
        let tp = 0, fp = 0, fn = 0, tn = 0;
        
        for (let i = 0; i < totalSamples; i++) {
            const actual = yTrue[i];
            const predicted = yPred[i];
            
            if (actual === "Pass") {
                if (predicted === "Pass") tp++;
                else fn++;
            } else {
                if (predicted === "Pass") fp++;
                else tn++;
            }
        }

        const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
        const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
        const f1Score = precision + recall > 0 ? 2 * (precision * recall) / (precision + recall) : 0;

        return {
            isBinary: true,
            accuracy,
            precision,
            recall,
            f1Score,
            confusionMatrix: { tp, fp, fn, tn }
        };
    } else {
        // Multi-class macro-averaged precision, recall, and F1
        let sumPrecision = 0;
        let sumRecall = 0;
        let sumF1 = 0;
        
        const classMetrics = {};
        
        uniqueLabels.forEach(c => {
            let tp = 0, fp = 0, fn = 0, tn = 0;
            
            for (let i = 0; i < totalSamples; i++) {
                const actual = yTrue[i];
                const predicted = yPred[i];
                
                if (actual === c) {
                    if (predicted === c) tp++;
                    else fn++;
                } else {
                    if (predicted === c) fp++;
                    else tn++;
                }
            }

            const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
            const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
            const f1Score = precision + recall > 0 ? 2 * (precision * recall) / (precision + recall) : 0;
            
            classMetrics[c] = { precision, recall, f1Score, tp, fp, fn, tn };
            
            sumPrecision += precision;
            sumRecall += recall;
            sumF1 += f1Score;
        });

        const numClasses = uniqueLabels.length;

        return {
            isBinary: false,
            accuracy,
            precision: sumPrecision / numClasses,
            recall: sumRecall / numClasses,
            f1Score: sumF1 / numClasses,
            classMetrics
        };
    }
}
