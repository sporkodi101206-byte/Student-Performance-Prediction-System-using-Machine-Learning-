// Node.js Programmatic Verification Script for ML Core
// Concatenates dataset.js, ml.js and executes the test suite in a single evaluation context.

const fs = require('fs');
const path = require('path');
const vm = require('vm');

const datasetCode = fs.readFileSync(path.join(__dirname, 'dataset.js'), 'utf-8');
const mlCode = fs.readFileSync(path.join(__dirname, 'ml.js'), 'utf-8');

const testCode = `
console.log("====================================================");
console.log("      STUDENT PREDICTION ML ENGINE TEST SUITE       ");
console.log("====================================================\\n");

console.log("✓ Loaded source files in lexical VM context.\\n");

console.log("----------------------------------------------------");
console.log("Executing Core Verification Checks...");
console.log("----------------------------------------------------\\n");

// Generate 150 student records to ensure solid statistical testing
const dataset = generateDataset(150);
console.log("• Generated test database: " + dataset.length + " student records.");

// Split dataset (80/20)
const split = trainTestSplit(dataset, 0.8);
console.log("• Data Split: " + split.train.length + " training records, " + split.test.length + " testing records.");

const features = ["Study_Hours", "Attendance", "Previous_Marks", "Assignments", "Internal_Marks"];

// Matrices setup
const getXY = (subset, targetCol) => {
    const X = subset.map(s => features.map(f => s[f]));
    const y = subset.map(s => s[targetCol]);
    return { X, y };
};

// Test configurations
const tests = [
    { name: "Logistic Regression (Binary)", target: "Final_Result", algo: () => new LogisticRegression() },
    { name: "Decision Tree (Binary)", target: "Final_Result", algo: () => new DecisionTree(5, 2) },
    { name: "Naive Bayes (Binary)", target: "Final_Result", algo: () => new NaiveBayes() },
    { name: "Support Vector Machine (Binary)", target: "Final_Result", algo: () => new SVM() },
    { name: "Logistic Regression (Multi-class Grades)", target: "Grade", algo: () => new LogisticRegression() },
    { name: "Decision Tree (Multi-class Grades)", target: "Grade", algo: () => new DecisionTree(6, 2) },
    { name: "Naive Bayes (Multi-class Grades)", target: "Grade", algo: () => new NaiveBayes() },
    { name: "Support Vector Machine (Multi-class Grades)", target: "Grade", algo: () => new SVM() }
];

const resultsTable = [];

tests.forEach(test => {
    const { X: xTrain, y: yTrain } = getXY(split.train, test.target);
    const { X: xTest, y: yTest } = getXY(split.test, test.target);

    // Apply MinMaxScaler
    const scaler = new MinMaxScaler();
    const scaledXTrain = scaler.fitTransform(xTrain);
    const scaledXTest = scaler.transform(xTest);

    // Fit model
    const model = test.algo();
    model.fit(scaledXTrain, yTrain);

    // Predict
    const preds = model.predict(scaledXTest);

    // Evaluate
    const metrics = evaluateModelMetrics(yTest, preds);

    resultsTable.push({
        "Model Name": test.name,
        "Target": test.target === "Final_Result" ? "Pass/Fail" : "Grades (A-F)",
        "Accuracy (%)": (metrics.accuracy * 100).toFixed(1) + "%",
        "Precision (%)": (metrics.precision * 100).toFixed(1) + "%",
        "Recall (%)": (metrics.recall * 100).toFixed(1) + "%",
        "F1-Score (%)": (metrics.f1Score * 100).toFixed(1) + "%"
    });
});

console.table(resultsTable);

console.log("\\n----------------------------------------------------");
console.log("Checking Predictor Inference Integrity...");
console.log("----------------------------------------------------\\n");

const highFeatures = [9.0, 98, 95, 96, 48];
const lowFeatures = [1.0, 30, 25, 20, 8];

const { X: xTr, y: yTr } = getXY(dataset, "Final_Result");
const scl = new MinMaxScaler();
const scaledXTr = scl.fitTransform(xTr);

const lrModel = new LogisticRegression();
lrModel.fit(scaledXTr, yTr);

const scHigh = scl.transform([highFeatures])[0];
const scLow = scl.transform([lowFeatures])[0];

const predHigh = lrModel.predict([scHigh])[0];
const predLow = lrModel.predict([scLow])[0];

const detailsHigh = lrModel.predictDetails(scHigh);
const detailsLow = lrModel.predictDetails(scLow);

console.log("High Performer Profile: Study=9h, Attendance=98%, PrevExam=95%");
console.log("-> Model Prediction: " + predHigh + " (Confidence: " + Math.round(detailsHigh[predHigh] * 100) + "%)");
if (predHigh !== "Pass") {
    throw new Error("High performer profile was incorrectly predicted: " + predHigh);
}
console.log("✓ Success: High-performing profile correctly classified as PASS.\\n");

console.log("Low Performer Profile: Study=1h, Attendance=30%, PrevExam=25%");
console.log("-> Model Prediction: " + predLow + " (Confidence: " + Math.round(detailsLow[predLow] * 100) + "%)");
if (predLow !== "Fail") {
    throw new Error("Low performer profile was incorrectly predicted: " + predLow);
}
console.log("✓ Success: Low-performing profile correctly classified as FAIL.\\n");

console.log("====================================================");
console.log("    ✓ ALL ML CORE VERIFICATION CHECKS PASSED        ");
console.log("====================================================");
`;

// Create sandboxed VM context with standard visual channels
const context = {
    console: console,
    Math: Math,
    Array: Array,
    Object: Object,
    Set: Set,
    JSON: JSON,
    Date: Date,
    Error: Error
};
vm.createContext(context);

try {
    vm.runInContext(datasetCode + '\n' + mlCode + '\n' + testCode, context);
} catch (err) {
    console.error("\n❌ Verification Failed with Error:\n", err);
    process.exit(1);
}
