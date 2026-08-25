// Application Controller for Student Performance Prediction System

// ----------------------------------------------------
// 1. Global Application State
// ----------------------------------------------------
let appState = {
    students: [...DEFAULT_STUDENTS],
    trainedModel: null,
    scaler: null,
    isTrained: false,
    activeAlgorithm: "LogisticRegression",
    activeTarget: "Final_Result",
    trainTestSplitRatio: 0.8,
    currentPage: 1,
    pageSize: 10,
    searchQuery: "",
    theme: "dark",
    featureNames: ["Study Hours", "Attendance", "Previous Marks", "Assignments", "Internal Marks"]
};

// Global chart references
let charts = {
    studyVsMarks: null,
    attendanceVsOutcome: null,
    gradeDistribution: null,
    featureImportance: null
};

// ----------------------------------------------------
// 2. Initialization and Event Listeners
// ----------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
    initApp();
});

function initApp() {
    // Setup Navigation Tabs
    const navButtons = document.querySelectorAll(".sidebar-nav .nav-item");
    navButtons.forEach(button => {
        button.addEventListener("click", () => {
            const target = button.getAttribute("data-target");
            switchTab(target);
        });
    });

    // Theme Toggle Handler
    const themeBtn = document.getElementById("theme-toggle");
    themeBtn.addEventListener("click", toggleTheme);

    // Dataset Manager Search
    const searchInput = document.getElementById("dataset-search");
    searchInput.addEventListener("input", (e) => {
        appState.searchQuery = e.target.value;
        appState.currentPage = 1;
        renderStudentTable();
    });

    // Add Student Button & Modal
    const addStuBtn = document.getElementById("btn-add-student");
    const modal = document.getElementById("modal-add-student");
    const modalClose = document.getElementById("modal-close");
    const modalCancel = document.getElementById("modal-cancel");
    const recordForm = document.getElementById("form-student-record");

    addStuBtn.addEventListener("click", () => {
        document.getElementById("modal-title").innerText = "Add Student Record";
        document.getElementById("student-index").value = "";
        recordForm.reset();
        modal.classList.add("active");
    });

    const closeModal = () => modal.classList.remove("active");
    modalClose.addEventListener("click", closeModal);
    modalCancel.addEventListener("click", closeModal);

    recordForm.addEventListener("submit", handleStudentSubmit);

    // Generate Synthetic Data button
    document.getElementById("btn-generate-synthetic").addEventListener("click", () => {
        const currentCount = appState.students.length;
        const newRecords = generateDataset(50);
        
        // Update IDs based on current count
        newRecords.forEach((record, index) => {
            const newIdNum = currentCount + index + 1;
            record.Student_ID = `STU${String(newIdNum).padStart(3, '0')}`;
        });

        appState.students = [...appState.students, ...newRecords];
        logConsole("info", `Generated 50 new synthetic student records. Total dataset size: ${appState.students.length}`);
        refreshDataViews();
    });

    // Clear Dataset
    document.getElementById("btn-clear-dataset").addEventListener("click", () => {
        if (confirm("Are you sure you want to clear the entire student dataset? Models cannot be trained without data.")) {
            appState.students = [];
            appState.isTrained = false;
            appState.trainedModel = null;
            appState.scaler = null;
            updateSystemStateUI();
            logConsole("warn", "Student dataset has been cleared.");
            refreshDataViews();
        }
    });

    // CSV/Excel Upload (SheetJS)
    const fileInput = document.getElementById("input-csv-upload");
    fileInput.addEventListener("change", handleFileImport);

    // CSV Download
    document.getElementById("btn-csv-download").addEventListener("click", exportToCSV);

    // Model Trainer Controls
    const algoSelect = document.getElementById("trainer-algorithm");
    const targetSelect = document.getElementById("trainer-target");
    const splitSlider = document.getElementById("input-split-ratio");
    const splitValueText = document.getElementById("val-split-ratio");
    const runTrainingBtn = document.getElementById("btn-run-training");

    algoSelect.addEventListener("change", (e) => {
        appState.activeAlgorithm = e.target.value;
        toggleHyperparametersPanel();
    });

    targetSelect.addEventListener("change", (e) => {
        appState.activeTarget = e.target.value;
        // Naive Bayes or SVM could require specific mappings, but we handle it dynamically
    });

    splitSlider.addEventListener("input", (e) => {
        const val = e.target.value;
        appState.trainTestSplitRatio = val / 100;
        splitValueText.innerText = `${val} / ${100 - val}`;
    });

    runTrainingBtn.addEventListener("click", executeModelTraining);

    // Single Predictor Sliders Live Update
    setupPredictorSliders();

    // Run Predictive Inference Button
    document.getElementById("btn-predict-single").addEventListener("click", executeSinglePrediction);

    // Pagination Click Events
    document.getElementById("btn-prev-page").addEventListener("click", () => {
        if (appState.currentPage > 1) {
            appState.currentPage--;
            renderStudentTable();
        }
    });

    document.getElementById("btn-next-page").addEventListener("click", () => {
        const totalFiltered = getFilteredStudents().length;
        const maxPage = Math.ceil(totalFiltered / appState.pageSize);
        if (appState.currentPage < maxPage) {
            appState.currentPage++;
            renderStudentTable();
        }
    });

    // Initialize Default Views
    refreshDataViews();
    toggleHyperparametersPanel();
    logConsole("info", "Application loaded successfully with 40 default student records.");
}

// ----------------------------------------------------
// 3. Tab Routing / Navigation
// ----------------------------------------------------
function switchTab(viewId) {
    appState.activeTab = viewId;
    
    // Toggle active link class in sidebar
    const navItems = document.querySelectorAll(".sidebar-nav .nav-item");
    navItems.forEach(item => {
        if (item.getAttribute("data-target") === viewId) {
            item.classList.add("active");
        } else {
            item.classList.remove("active");
        }
    });

    // Toggle active view panel
    const panels = document.querySelectorAll(".view-panel");
    panels.forEach(panel => {
        if (panel.getAttribute("id") === viewId) {
            panel.classList.add("active");
        } else {
            panel.classList.remove("active");
        }
    });

    // Update Header Text
    const headerTitle = document.getElementById("header-title-text");
    switch (viewId) {
        case "dashboard-view":
            headerTitle.innerText = "Dashboard Overview";
            // Redraw charts to fit container sizing upon tab swap
            setTimeout(() => {
                if (charts.studyVsMarks) charts.studyVsMarks.resize();
                if (charts.attendanceVsOutcome) charts.attendanceVsOutcome.resize();
                if (charts.gradeDistribution) charts.gradeDistribution.resize();
            }, 100);
            break;
        case "dataset-view":
            headerTitle.innerText = "Dataset Manager";
            renderStudentTable();
            break;
        case "trainer-view":
            headerTitle.innerText = "Model Configuration & Training";
            break;
        case "predictor-view":
            headerTitle.innerText = "Performance Predictor Inference";
            break;
        case "synopsis-view":
            headerTitle.innerText = "Project Synopsis Proposal";
            break;
    }
}

// ----------------------------------------------------
// 4. Data Manager Table, Modal & CRUD Operations
// ----------------------------------------------------
function getFilteredStudents() {
    const query = appState.searchQuery.toLowerCase().trim();
    if (!query) return appState.students;
    
    return appState.students.filter(s => 
        s.Student_ID.toLowerCase().includes(query) || 
        s.Student_Name.toLowerCase().includes(query) ||
        s.Final_Result.toLowerCase().includes(query) ||
        s.Grade.toLowerCase().includes(query)
    );
}

function renderStudentTable() {
    const tbody = document.getElementById("student-table-body");
    tbody.innerHTML = "";

    const filtered = getFilteredStudents();
    const totalRecords = filtered.length;
    
    // Pagination math
    const maxPage = Math.ceil(totalRecords / appState.pageSize) || 1;
    if (appState.currentPage > maxPage) appState.currentPage = maxPage;
    
    const startIndex = (appState.currentPage - 1) * appState.pageSize;
    const endIndex = Math.min(startIndex + appState.pageSize, totalRecords);
    
    const paginated = filtered.slice(startIndex, endIndex);

    if (paginated.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="10" class="empty-state">
                    <i class="fas fa-folder-open"></i>
                    <h4>No student records found</h4>
                    <p>Try searching for a different name, adding a student, or generating synthetic data.</p>
                </td>
            </tr>
        `;
        document.getElementById("pagination-info").innerText = "Showing 0 to 0 of 0 entries";
        document.getElementById("btn-prev-page").disabled = true;
        document.getElementById("btn-next-page").disabled = true;
        return;
    }

    paginated.forEach((s) => {
        const studentIndex = appState.students.indexOf(s);
        const row = document.createElement("tr");

        const resultClass = s.Final_Result.toLowerCase() === "pass" ? "pill-pass" : "pill-fail";
        const gradeClass = `grade-${s.Grade.toLowerCase()}`;

        row.innerHTML = `
            <td style="font-weight: 600;">${s.Student_ID}</td>
            <td style="font-weight: 500;">${s.Student_Name}</td>
            <td>${s.Study_Hours}</td>
            <td>${s.Attendance}%</td>
            <td>${s.Previous_Marks}%</td>
            <td>${s.Assignments}%</td>
            <td>${s.Internal_Marks}/50</td>
            <td><span class="pill ${resultClass}">${s.Final_Result}</span></td>
            <td><span class="grade-badge ${gradeClass}">${s.Grade}</span></td>
            <td>
                <div class="action-btn-cell">
                    <button class="action-btn" onclick="openEditStudent(${studentIndex})" title="Edit student parameters"><i class="fas fa-edit"></i></button>
                    <button class="action-btn delete-btn" onclick="deleteStudentRecord(${studentIndex})" title="Delete student"><i class="fas fa-trash-can"></i></button>
                </div>
            </td>
        `;
        tbody.appendChild(row);
    });

    // Update Pagination Labels
    document.getElementById("pagination-info").innerText = 
        `Showing ${totalRecords > 0 ? startIndex + 1 : 0} to ${endIndex} of ${totalRecords} entries`;
    
    document.getElementById("btn-prev-page").disabled = appState.currentPage === 1;
    document.getElementById("btn-next-page").disabled = appState.currentPage === maxPage;
}

window.openEditStudent = function(index) {
    const s = appState.students[index];
    document.getElementById("modal-title").innerText = "Edit Student Record";
    document.getElementById("student-index").value = index;
    
    document.getElementById("input-stu-name").value = s.Student_Name;
    document.getElementById("input-stu-study").value = s.Study_Hours;
    document.getElementById("input-stu-attend").value = s.Attendance;
    document.getElementById("input-stu-prev").value = s.Previous_Marks;
    document.getElementById("input-stu-assign").value = s.Assignments;
    document.getElementById("input-stu-internal").value = s.Internal_Marks;
    
    document.getElementById("modal-add-student").classList.add("active");
};

window.deleteStudentRecord = function(index) {
    if (confirm(`Are you sure you want to delete ${appState.students[index].Student_Name}'s record?`)) {
        logConsole("info", `Deleted student record: ${appState.students[index].Student_ID} (${appState.students[index].Student_Name})`);
        appState.students.splice(index, 1);
        refreshDataViews();
    }
};

function handleStudentSubmit(e) {
    e.preventDefault();
    const indexVal = document.getElementById("student-index").value;
    
    const name = document.getElementById("input-stu-name").value;
    const study = parseFloat(document.getElementById("input-stu-study").value);
    const attend = Math.round(parseFloat(document.getElementById("input-stu-attend").value));
    const prev = Math.round(parseFloat(document.getElementById("input-stu-prev").value));
    const assign = Math.round(parseFloat(document.getElementById("input-stu-assign").value));
    const internal = Math.round(parseFloat(document.getElementById("input-stu-internal").value));

    // Calculate score to predict Pass/Fail and Grade automatically for display purposes
    // (using our default mathematical distribution correlation)
    const normStudy = (study / 10) * 100;
    const normInternal = (internal / 50) * 100;
    const weightedSum = (0.25 * normStudy + 0.30 * attend + 0.20 * prev + 0.15 * assign + 0.10 * normInternal);
    const finalScore = Math.min(100, Math.max(0, weightedSum));
    
    const result = finalScore >= 50 ? "Pass" : "Fail";
    let grade;
    if (finalScore >= 85) grade = "A";
    else if (finalScore >= 70) grade = "B";
    else if (finalScore >= 55) grade = "C";
    else if (finalScore >= 45) grade = "D";
    else grade = "F";

    if (indexVal === "") {
        // Create student
        const newIdNum = appState.students.length + 1;
        const newId = `STU${String(newIdNum).padStart(3, '0')}`;
        
        const newStudent = {
            Student_ID: newId,
            Student_Name: name,
            Study_Hours: study,
            Attendance: attend,
            Previous_Marks: prev,
            Assignments: assign,
            Internal_Marks: internal,
            Final_Result: result,
            Grade: grade,
            Score_Estimate: Math.round(finalScore)
        };
        
        appState.students.push(newStudent);
        logConsole("info", `Added new student: ${newId} (${name})`);
    } else {
        // Update student
        const idx = parseInt(indexVal);
        const currentId = appState.students[idx].Student_ID;
        
        appState.students[idx] = {
            Student_ID: currentId,
            Student_Name: name,
            Study_Hours: study,
            Attendance: attend,
            Previous_Marks: prev,
            Assignments: assign,
            Internal_Marks: internal,
            Final_Result: result,
            Grade: grade,
            Score_Estimate: Math.round(finalScore)
        };
        logConsole("info", `Updated student record: ${currentId} (${name})`);
    }

    document.getElementById("modal-add-student").classList.remove("active");
    refreshDataViews();
}

// ----------------------------------------------------
// 5. File Import (XLSX/CSV) & Export
// ----------------------------------------------------
function handleFileImport(e) {
    const file = e.target.files[0];
    if (!file) return;

    logConsole("info", `Uploading file: ${file.name} (${(file.size/1024).toFixed(1)} KB)`);
    const reader = new FileReader();
    
    reader.onload = function(evt) {
        try {
            const data = new Uint8Array(evt.target.result);
            const workbook = XLSX.read(data, { type: 'array' });
            
            // Read first worksheet
            const sheetName = workbook.SheetNames[0];
            const worksheet = workbook.Sheets[sheetName];
            const jsonData = XLSX.utils.sheet_to_json(worksheet);

            if (jsonData.length === 0) {
                alert("Error: File contains no records.");
                logConsole("err", "File upload failed: Sheet is empty.");
                return;
            }

            // Map and validate columns
            const cleanRecords = [];
            let errorCount = 0;

            jsonData.forEach((row, idx) => {
                // Look for columns regardless of case
                const rowKeys = Object.keys(row);
                
                const getValueByKey = (keys, fallback) => {
                    const foundKey = rowKeys.find(k => keys.includes(k.toLowerCase().replace(/[\s_-]+/g, '')));
                    return foundKey !== undefined ? row[foundKey] : fallback;
                };

                const name = getValueByKey(["studentname", "name", "fullname"], `Student ${idx + 1}`);
                const study = parseFloat(getValueByKey(["studyhours", "hours", "studytime"], 4.0));
                const attend = Math.round(parseFloat(getValueByKey(["attendance", "attend", "attendancerate"], 80)));
                const prev = Math.round(parseFloat(getValueByKey(["previousmarks", "prevmarks", "marks", "previousgrades"], 70)));
                const assign = Math.round(parseFloat(getValueByKey(["assignments", "assignment", "assignmentscore"], 75)));
                const internal = Math.round(parseFloat(getValueByKey(["internalmarks", "internal", "internals"], 30)));
                
                // Re-evaluate outcomes based on uploaded features to prevent logical mismatches
                const normStudy = (study / 10) * 100;
                const normInternal = (internal / 50) * 100;
                const weightedSum = (0.25 * normStudy + 0.30 * attend + 0.20 * prev + 0.15 * assign + 0.10 * normInternal);
                const finalScore = Math.min(100, Math.max(0, weightedSum));
                
                const result = finalScore >= 50 ? "Pass" : "Fail";
                let grade;
                if (finalScore >= 85) grade = "A";
                else if (finalScore >= 70) grade = "B";
                else if (finalScore >= 55) grade = "C";
                else if (finalScore >= 45) grade = "D";
                else grade = "F";

                if (isNaN(study) || isNaN(attend) || isNaN(prev) || isNaN(assign) || isNaN(internal)) {
                    errorCount++;
                } else {
                    cleanRecords.push({
                        Student_ID: `STU${String(appState.students.length + cleanRecords.length + 1).padStart(3, '0')}`,
                        Student_Name: name,
                        Study_Hours: study,
                        Attendance: attend,
                        Previous_Marks: prev,
                        Assignments: assign,
                        Internal_Marks: internal,
                        Final_Result: result,
                        Grade: grade,
                        Score_Estimate: Math.round(finalScore)
                    });
                }
            });

            if (cleanRecords.length === 0) {
                alert("Upload failed. Could not parse any valid student records. Ensure numerical columns are present.");
                logConsole("err", "Upload failed: Invalid column schemas.");
                return;
            }

            appState.students = [...appState.students, ...cleanRecords];
            logConsole("info", `Imported ${cleanRecords.length} records. skipped ${errorCount} invalid rows.`);
            refreshDataViews();
            
        } catch(err) {
            console.error(err);
            logConsole("err", `Error reading file: ${err.message}`);
            alert("Error parsing file. Please upload a standard CSV or Excel sheet.");
        }
    };

    reader.readAsArrayBuffer(file);
}

function exportToCSV() {
    if (appState.students.length === 0) {
        alert("Cannot export empty dataset.");
        return;
    }
    
    // Create sheet data format
    const exportData = appState.students.map(s => ({
        "Student ID": s.Student_ID,
        "Student Name": s.Student_Name,
        "Daily Study Hours": s.Study_Hours,
        "Attendance (%)": s.Attendance,
        "Previous Marks (%)": s.Previous_Marks,
        "Assignments (%)": s.Assignments,
        "Internal Marks (/50)": s.Internal_Marks,
        "Final Result": s.Final_Result,
        "Grade": s.Grade
    }));

    const worksheet = XLSX.utils.json_to_sheet(exportData);
    const workbook = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(workbook, worksheet, "Students");
    
    // Trigger download
    XLSX.writeFile(workbook, "student_performance_records.xlsx");
    logConsole("info", `Exported dataset of ${appState.students.length} students to Excel workbook.`);
}

// ----------------------------------------------------
// 6. State Refresh & Sync Views
// ----------------------------------------------------
function refreshDataViews() {
    // 1. Sync Dashboard KPIs
    const total = appState.students.length;
    document.getElementById("kpi-total-students").innerText = total;

    if (total === 0) {
        document.getElementById("kpi-avg-attendance").innerText = "0%";
        document.getElementById("kpi-avg-study").innerText = "0 hrs";
        document.getElementById("kpi-at-risk").innerText = "0";
        document.getElementById("risk-alert-count").innerText = "0 Alerts";
        document.getElementById("dashboard-risk-list").innerHTML = `
            <div class="empty-state" style="padding: 20px;">
                <i class="fas fa-check-circle" style="font-size:24px; color:var(--success);"></i>
                <p style="font-size:12px; margin-top:4px;">No student records loaded.</p>
            </div>
        `;
        renderStudentTable();
        drawDashboardCharts();
        return;
    }

    const sumAttend = appState.students.reduce((acc, s) => acc + s.Attendance, 0);
    const sumStudy = appState.students.reduce((acc, s) => acc + s.Study_Hours, 0);
    
    document.getElementById("kpi-avg-attendance").innerText = `${Math.round(sumAttend / total)}%`;
    document.getElementById("kpi-avg-study").innerText = `${(sumStudy / total).toFixed(1)} hrs`;

    // 2. Identify weak at-risk students (Attendance < 70 OR (If model exists and predicts Fail))
    const riskStudents = [];
    appState.students.forEach(s => {
        let isAtRisk = s.Attendance < 70;
        
        // If we have a trained model, check if model predicts fail for this student
        if (appState.isTrained && appState.trainedModel) {
            const inputs = [s.Study_Hours, s.Attendance, s.Previous_Marks, s.Assignments, s.Internal_Marks];
            const scaled = appState.scaler.transform([inputs])[0];
            const pred = appState.trainedModel.predict([scaled])[0];
            if (pred === "Fail" || pred === "F") {
                isAtRisk = true;
            }
        } else {
            // Rule-based fallback if model not trained
            if (s.Score_Estimate < 50) {
                isAtRisk = true;
            }
        }

        if (isAtRisk) {
            riskStudents.push(s);
        }
    });

    document.getElementById("kpi-at-risk").innerText = riskStudents.length;
    document.getElementById("risk-alert-count").innerText = `${riskStudents.length} Alerts`;
    document.getElementById("risk-alert-count").className = riskStudents.length > 0 ? "pill pill-fail" : "pill pill-pass";

    // Draw risk cards in dashboard list
    const riskContainer = document.getElementById("dashboard-risk-list");
    riskContainer.innerHTML = "";
    
    if (riskStudents.length === 0) {
        riskContainer.innerHTML = `
            <div class="empty-state" style="padding: 40px 0;">
                <i class="fas fa-square-check" style="font-size:32px; color:var(--success);"></i>
                <h4 style="font-size: 14px; margin-top:8px;">Zero Academic Alerts</h4>
                <p style="font-size: 12px; margin-top:4px;">All students meet normal safety profiles.</p>
            </div>
        `;
    } else {
        // Sort at-risk by attendance rising
        riskStudents.sort((a, b) => a.Attendance - b.Attendance);
        riskStudents.slice(0, 10).forEach(s => { // limit to top 10 for dashboard display
            const item = document.createElement("div");
            item.className = "alert-item";
            
            let alertMsg = "";
            if (s.Attendance < 70) alertMsg = `Low Attendance: ${s.Attendance}%`;
            else if (s.Study_Hours < 3.0) alertMsg = `Low Study Hours: ${s.Study_Hours}h`;
            else alertMsg = `Low Exam Grades: ${s.Previous_Marks}%`;

            item.innerHTML = `
                <div class="alert-main">
                    <span class="alert-name">${s.Student_Name}</span>
                    <span class="alert-detail">${s.Student_ID} &bull; ${alertMsg}</span>
                </div>
                <span class="alert-action-badge">Intervene</span>
            `;
            riskContainer.appendChild(item);
        });
    }

    // Refresh Managers, tables and charts
    renderStudentTable();
    drawDashboardCharts();
}

// ----------------------------------------------------
// 7. Visual Logging Console
// ----------------------------------------------------
function logConsole(type, msg) {
    const consoleBox = document.getElementById("trainer-console-log");
    if (!consoleBox) return;

    const div = document.createElement("div");
    const timestamp = new Date().toTimeString().split(' ')[0];
    
    switch (type) {
        case "err":
            div.className = "log-err";
            div.innerHTML = `[${timestamp}] ❌ ERROR: ${msg}`;
            break;
        case "warn":
            div.className = "log-warn";
            div.innerHTML = `[${timestamp}] ⚠️ WARNING: ${msg}`;
            break;
        case "info":
        default:
            div.className = "log-info";
            div.innerHTML = `[${timestamp}] ℹ️ INFO: ${msg}`;
            break;
    }
    
    consoleBox.appendChild(div);
    consoleBox.scrollTop = consoleBox.scrollHeight;
}

// ----------------------------------------------------
// 8. Hyperparameter Panels & Config Transitions
// ----------------------------------------------------
function toggleHyperparametersPanel() {
    const algo = appState.activeAlgorithm;
    
    const groupLr = document.getElementById("group-lr");
    const groupEpochs = document.getElementById("group-epochs");
    const groupDepth = document.getElementById("group-depth");

    if (algo === "LogisticRegression" || algo === "SVM") {
        groupLr.style.display = "flex";
        groupEpochs.style.display = "flex";
        groupDepth.style.display = "none";
    } else if (algo === "DecisionTree") {
        groupLr.style.display = "none";
        groupEpochs.style.display = "none";
        groupDepth.style.display = "flex";
    } else if (algo === "NaiveBayes") {
        groupLr.style.display = "none";
        groupEpochs.style.display = "none";
        groupDepth.style.display = "none";
    }
}

function updateSystemStateUI() {
    const stateDot = document.getElementById("system-state-dot");
    const stateText = document.getElementById("system-state-text");

    if (appState.isTrained && appState.trainedModel) {
        stateDot.classList.add("trained");
        const algoName = appState.activeAlgorithm.replace(/([A-Z])/g, ' $1').trim();
        stateText.innerText = `Model: Ready (${algoName})`;
        
        // Show decision tree breakdown panel in predictor if DT is active
        const dtCard = document.getElementById("dt-explanation-card");
        if (appState.activeAlgorithm === "DecisionTree") {
            dtCard.style.display = "block";
        } else {
            dtCard.style.display = "none";
        }
    } else {
        stateDot.classList.remove("trained");
        stateText.innerText = "Model: Untrained";
        document.getElementById("dt-explanation-card").style.display = "none";
    }
}

// ----------------------------------------------------
// 9. Model Training Engine Orchestration
// ----------------------------------------------------
function executeModelTraining() {
    if (appState.students.length < 10) {
        alert("Error: Requires at least 10 student records to partition data and train.");
        logConsole("err", "Cannot train model: Student count too low.");
        return;
    }

    logConsole("info", `Initiating ${appState.activeAlgorithm} model training...`);
    logConsole("info", `Partitioning split: ${(appState.trainTestSplitRatio * 100)}% Train, ${Math.round((1 - appState.trainTestSplitRatio) * 100)}% Test`);
    
    // Simulate training delay to allow animations & progress logs
    const trainBtn = document.getElementById("btn-run-training");
    trainBtn.disabled = true;
    trainBtn.innerHTML = `<i class="fas fa-spinner fa-spin"></i> Training...`;
    
    setTimeout(() => {
        try {
            // Extract features and labels
            const featureList = ["Study_Hours", "Attendance", "Previous_Marks", "Assignments", "Internal_Marks"];
            const targetCol = appState.activeTarget;

            // Partition data
            const split = trainTestSplit(appState.students, appState.trainTestSplitRatio);
            
            const prepareMatrix = (dataset) => {
                const X = dataset.map(s => featureList.map(feat => s[feat]));
                const y = dataset.map(s => s[targetCol]);
                return { X, y };
            };

            const trainData = prepareMatrix(split.train);
            const testData = prepareMatrix(split.test);

            logConsole("info", `Train size: ${trainData.X.length} samples, Test size: ${testData.X.length} samples`);

            // Apply MinMaxScaler
            const scaler = new MinMaxScaler();
            const scaledXTrain = scaler.fitTransform(trainData.X);
            const scaledXTest = scaler.transform(testData.X);

            logConsole("info", "Min-Max normalization completed. Scaling ranges compiled.");

            // Select Model
            let model;
            const algo = appState.activeAlgorithm;

            if (algo === "LogisticRegression") {
                const lr = parseFloat(document.getElementById("param-lr").value);
                const epochs = parseInt(document.getElementById("param-epochs").value);
                model = new LogisticRegression(lr, epochs);
                
                logConsole("info", `Training parameters: lr=${lr}, epochs=${epochs}`);
                
                // Track loss convergence inside trainer callback
                model.fit(scaledXTrain, trainData.y, (epoch, loss) => {
                    logConsole("info", `Epoch ${epoch}/${epochs} - Current loss: ${loss.toFixed(4)}`);
                });
                
            } else if (algo === "DecisionTree") {
                const maxDepth = parseInt(document.getElementById("param-depth").value);
                model = new DecisionTree(maxDepth, 2);
                
                logConsole("info", `Training parameters: maxDepth=${maxDepth}`);
                model.fit(scaledXTrain, trainData.y);
                logConsole("info", "Decision Tree split rules generated successfully.");
                
            } else if (algo === "NaiveBayes") {
                model = new NaiveBayes();
                model.fit(scaledXTrain, trainData.y);
                logConsole("info", "Prior and continuous feature conditional probability parameters cached.");
                
            } else if (algo === "SVM") {
                const lr = parseFloat(document.getElementById("param-lr").value);
                const epochs = parseInt(document.getElementById("param-epochs").value);
                model = new SVM(lr, 0.01, epochs); // lambda = 0.01
                
                logConsole("info", `Training parameters: lr=${lr}, epochs=${epochs}, margin regularization lambda=0.01`);
                model.fit(scaledXTrain, trainData.y);
                logConsole("info", "Hyperplane boundary coefficients calculated.");
            }

            // Run Prediction on Test Set
            const testPredictions = model.predict(scaledXTest);

            // Evaluate Metrics
            const metrics = evaluateModelMetrics(testData.y, testPredictions);
            
            // Save state
            appState.scaler = scaler;
            appState.trainedModel = model;
            appState.isTrained = true;
            
            // Display Results
            displayEvaluationResults(metrics);
            drawFeatureImportanceChart(model.featureWeights);
            updateSystemStateUI();
            
            // Also refresh dashboard list of at-risk students since predictions could adjust based on the new model
            refreshDataViews();

            logConsole("info", `Successfully trained. Test set accuracy: ${(metrics.accuracy * 100).toFixed(1)}%`);
            document.getElementById("evaluation-status-pill").innerText = "Model Trained Successfully";
            document.getElementById("evaluation-status-pill").className = "pill pill-pass";
            
        } catch(err) {
            console.error(err);
            logConsole("err", `Training cycle failed: ${err.message}`);
            document.getElementById("evaluation-status-pill").innerText = "Training Failed";
            document.getElementById("evaluation-status-pill").className = "pill pill-fail";
        } finally {
            trainBtn.disabled = false;
            trainBtn.innerHTML = `<i class="fas fa-play"></i> Train Machine Model`;
        }
    }, 1200); // 1.2s delay to make it feel realistic and engaging
}

function displayEvaluationResults(metrics) {
    if (!metrics) return;

    // Draw gauges
    const drawGauge = (id, labelId, fraction) => {
        const fill = document.getElementById(id);
        const lbl = document.getElementById(labelId);
        
        // svg perimeter is 2 * pi * r = 2 * 3.14159 * 42 = 263.89
        const dashOffset = 264 - (fraction * 264);
        fill.style.strokeDashoffset = dashOffset;
        lbl.innerText = `${Math.round(fraction * 100)}%`;
    };

    drawGauge("gauge-accuracy", "lbl-accuracy", metrics.accuracy);
    drawGauge("gauge-precision", "lbl-precision", metrics.precision);
    drawGauge("gauge-recall", "lbl-recall", metrics.recall);
    drawGauge("gauge-f1", "lbl-f1", metrics.f1Score);

    // Confusion Matrix logic
    const matrixGrid = document.querySelector(".confusion-matrix-grid");
    const multiClassFallback = document.getElementById("multi-class-matrix-fallback");

    if (metrics.isBinary) {
        matrixGrid.style.display = "grid";
        multiClassFallback.style.display = "none";

        document.getElementById("mat-tp").innerText = metrics.confusionMatrix.tp;
        document.getElementById("mat-fn").innerText = metrics.confusionMatrix.fn;
        document.getElementById("mat-fp").innerText = metrics.confusionMatrix.fp;
        document.getElementById("mat-tn").innerText = metrics.confusionMatrix.tn;
    } else {
        // Multi class: grid cannot show 5x5 easily in 2x2. Show fallback text.
        matrixGrid.style.display = "none";
        multiClassFallback.style.display = "block";
    }
}

// ----------------------------------------------------
// 10. Single Prediction Inference
// ----------------------------------------------------
function setupPredictorSliders() {
    const updateLabel = (sliderId, labelId, postfix = "") => {
        const slider = document.getElementById(sliderId);
        const valLabel = document.getElementById(labelId);
        
        slider.addEventListener("input", (e) => {
            valLabel.innerText = `${e.target.value}${postfix}`;
        });
    };

    updateLabel("pred-study-hours", "val-pred-study", " hrs");
    updateLabel("pred-attendance", "val-pred-attendance", "%");
    updateLabel("pred-prev-marks", "val-pred-prev", "%");
    updateLabel("pred-assignments", "val-pred-assign", "%");
    updateLabel("pred-internal-marks", "val-pred-internal", " / 50");
}

function executeSinglePrediction() {
    const emptyBox = document.getElementById("result-box-empty");
    const completedBox = document.getElementById("result-box-completed");
    
    if (!appState.isTrained || !appState.trainedModel) {
        alert("Please configure and Train a Machine Learning model first in the 'Model Trainer' tab before executing predictions.");
        return;
    }

    // Retrieve input values
    const study = parseFloat(document.getElementById("pred-study-hours").value);
    const attend = parseFloat(document.getElementById("pred-attendance").value);
    const prev = parseFloat(document.getElementById("pred-prev-marks").value);
    const assign = parseFloat(document.getElementById("pred-assignments").value);
    const internal = parseFloat(document.getElementById("pred-internal-marks").value);

    const inputFeatures = [study, attend, prev, assign, internal];

    // Scale inputs
    const scaledFeatures = appState.scaler.transform([inputFeatures])[0];

    // Get predictions
    const predictionClass = appState.trainedModel.predict([scaledFeatures])[0];
    const details = appState.trainedModel.predictDetails(scaledFeatures);

    // Probability Math
    let prob = 1.0;
    if (details[predictionClass] !== undefined) {
        prob = details[predictionClass];
    }

    // UI Updates
    emptyBox.style.display = "none";
    completedBox.style.display = "block";

    const verdictLabel = document.getElementById("pred-verdict-glow");
    verdictLabel.innerText = predictionClass.toUpperCase();

    // Map styles based on prediction
    const isPositive = predictionClass.toLowerCase() === "pass" || ["a", "b", "c"].includes(predictionClass.toLowerCase());
    
    if (isPositive) {
        verdictLabel.className = "result-glow-text pass";
        document.getElementById("pred-prob-left-lbl").innerText = "Success Probability";
    } else {
        verdictLabel.className = "result-glow-text fail";
        document.getElementById("pred-prob-left-lbl").innerText = "Risk Probability";
        // If it's multi-class and predicts a fail/low grade, adjust text.
    }

    // Update bar
    const fillPercent = Math.round(prob * 100);
    document.getElementById("pred-prob-val").innerText = `${fillPercent}%`;
    document.getElementById("pred-prob-fill").style.width = `${fillPercent}%`;

    // Dynamic explanation builder
    let explanationText = "";
    if (appState.activeTarget === "Final_Result") {
        if (predictionClass === "Pass") {
            explanationText = `The student is predicted to **Pass** this academic term. `;
            if (attend >= 80 && study >= 5.0) {
                explanationText += `Their strong attendance (${attend}%) and solid study schedule (${study} hrs/day) are key contributing drivers to academic stability.`;
            } else {
                explanationText += `Although their indicators are moderate, internal assessments of ${internal}/50 offset minor shortcomings.`;
            }
        } else {
            explanationText = `The student is predicted to **Fail** this term. `;
            if (attend < 75) {
                explanationText += `Alert: Low lecture attendance (${attend}%) creates a highly compromised academic risk profile.`;
            } else {
                explanationText += `Despite adequate attendance, low study hours (${study} hrs/day) and low mock marks (${prev}%) indicate critical learning deficiencies.`;
            }
        }
    } else {
        // Multi-Class Grade
        explanationText = `The student is projected to finish the semester with a grade of **${predictionClass}**. `;
        if (["A", "B"].includes(predictionClass)) {
            explanationText += `High historical marks (${prev}%) and solid assignment execution (${assign}%) reinforce this high rating.`;
        } else if (predictionClass === "C") {
            explanationText += `Steady, average outputs across classes point towards a stable mid-tier grade trajectory.`;
        } else {
            explanationText += `Urgent warning: Weak historical scores combined with low study efforts indicate critical intervention is required.`;
        }
    }
    
    document.getElementById("pred-explanation").innerHTML = explanationText;

    // Decision Tree inference path explanation
    const dtCard = document.getElementById("dt-explanation-card");
    if (appState.activeAlgorithm === "DecisionTree") {
        dtCard.style.display = "block";
        const explanationList = document.getElementById("dt-explanation-list");
        explanationList.innerHTML = "";

        const explainData = appState.trainedModel.explainRow(
            appState.trainedModel.root, 
            scaledFeatures, 
            appState.featureNames
        );

        explainData.path.forEach(step => {
            const stepItem = document.createElement("div");
            stepItem.className = "alert-item";
            stepItem.style.background = "rgba(255, 255, 255, 0.02)";
            stepItem.style.borderColor = "var(--card-border)";
            stepItem.style.color = "var(--text-main)";
            stepItem.innerHTML = step;
            explanationList.appendChild(stepItem);
        });
    } else {
        dtCard.style.display = "none";
    }
}

// ----------------------------------------------------
// 11. Custom Charts Rendering Section (Chart.js)
// ----------------------------------------------------
function getChartThemeColors() {
    const isLight = appState.theme === "light";
    return {
        text: isLight ? "#1e293b" : "#f1f3f9",
        grid: isLight ? "rgba(0, 0, 0, 0.05)" : "rgba(255, 255, 255, 0.04)",
        tooltipBg: isLight ? "#ffffff" : "#111422",
        tooltipText: isLight ? "#1e293b" : "#f1f3f9",
        accent: "#6366f1",
        success: "#10b981",
        error: "#ef4444"
    };
}

function drawDashboardCharts() {
    const colors = getChartThemeColors();

    // 1. Study Hours vs Exam Marks (Scatter Chart)
    const scatterCtx = document.getElementById("chart-study-vs-marks").getContext("2d");
    
    // Prepare dataset coordinates
    const passPoints = [];
    const failPoints = [];

    appState.students.forEach(s => {
        const pt = { x: s.Study_Hours, y: s.Previous_Marks, label: s.Student_Name };
        if (s.Final_Result === "Pass") {
            passPoints.push(pt);
        } else {
            failPoints.push(pt);
        }
    });

    if (charts.studyVsMarks) {
        charts.studyVsMarks.destroy();
    }

    charts.studyVsMarks = new Chart(scatterCtx, {
        type: "scatter",
        data: {
            datasets: [
                {
                    label: "Passing Students",
                    data: passPoints,
                    backgroundColor: colors.success,
                    borderColor: colors.success,
                    pointRadius: 6,
                    pointHoverRadius: 8
                },
                {
                    label: "Failing Students",
                    data: failPoints,
                    backgroundColor: colors.error,
                    borderColor: colors.error,
                    pointRadius: 6,
                    pointHoverRadius: 8
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: colors.text, font: { family: "Inter", weight: 600 } }
                },
                tooltip: {
                    backgroundColor: colors.tooltipBg,
                    titleColor: colors.tooltipText,
                    bodyColor: colors.tooltipText,
                    callbacks: {
                        label: function(context) {
                            const pt = context.raw;
                            return `${pt.label}: Study ${pt.x} hrs, Prev Exam ${pt.y}%`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: "Daily Study Hours", color: colors.text, font: { weight: 600 } },
                    grid: { color: colors.grid },
                    ticks: { color: colors.text }
                },
                y: {
                    title: { display: true, text: "Previous Marks (%)", color: colors.text, font: { weight: 600 } },
                    grid: { color: colors.grid },
                    ticks: { color: colors.text }
                }
            }
        }
    });

    // 2. Attendance vs Result (Bar Chart)
    const barCtx = document.getElementById("chart-attendance-vs-outcome").getContext("2d");
    
    // Calculate average attendance for Pass vs Fail
    const passCount = passPoints.length;
    const failCount = failPoints.length;
    
    const avgPassAttend = passCount > 0 ? (appState.students.filter(s => s.Final_Result === "Pass").reduce((a, s) => a + s.Attendance, 0) / passCount) : 0;
    const avgFailAttend = failCount > 0 ? (appState.students.filter(s => s.Final_Result === "Fail").reduce((a, s) => a + s.Attendance, 0) / failCount) : 0;

    if (charts.attendanceVsOutcome) {
        charts.attendanceVsOutcome.destroy();
    }

    charts.attendanceVsOutcome = new Chart(barCtx, {
        type: "bar",
        data: {
            labels: ["Passing Students", "Failing Students"],
            datasets: [{
                data: [avgPassAttend.toFixed(1), avgFailAttend.toFixed(1)],
                backgroundColor: [colors.success + "b0", colors.error + "b0"],
                borderColor: [colors.success, colors.error],
                borderWidth: 1.5,
                borderRadius: 6,
                maxBarThickness: 50
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: { backgroundColor: colors.tooltipBg, titleColor: colors.tooltipText, bodyColor: colors.tooltipText }
            },
            scales: {
                y: {
                    title: { display: true, text: "Average Attendance (%)", color: colors.text, font: { weight: 600 } },
                    grid: { color: colors.grid },
                    ticks: { color: colors.text },
                    min: 0,
                    max: 100
                },
                x: {
                    grid: { display: false },
                    ticks: { color: colors.text }
                }
            }
        }
    });

    // 3. Grade Performance Distributions (Doughnut Chart)
    const gradeCtx = document.getElementById("chart-grade-distribution").getContext("2d");
    const grades = ["A", "B", "C", "D", "F"];
    const counts = grades.map(g => appState.students.filter(s => s.Grade === g).length);

    if (charts.gradeDistribution) {
        charts.gradeDistribution.destroy();
    }

    charts.gradeDistribution = new Chart(gradeCtx, {
        type: "doughnut",
        data: {
            labels: grades.map(g => `Grade ${g}`),
            datasets: [{
                data: counts,
                backgroundColor: [
                    "rgba(245, 158, 11, 0.7)",  // A
                    "rgba(59, 130, 246, 0.7)",  // B
                    "rgba(168, 85, 247, 0.7)",  // C
                    "rgba(14, 165, 233, 0.7)",  // D
                    "rgba(239, 68, 68, 0.7)"    // F
                ],
                borderColor: [
                    "rgba(245, 158, 11, 1)",
                    "rgba(59, 130, 246, 1)",
                    "rgba(168, 85, 247, 1)",
                    "rgba(14, 165, 233, 1)",
                    "rgba(239, 68, 68, 1)"
                ],
                borderWidth: 1.5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: "right",
                    labels: { color: colors.text, font: { family: "Inter", size: 11 } }
                },
                tooltip: { backgroundColor: colors.tooltipBg, titleColor: colors.tooltipText, bodyColor: colors.tooltipText }
            }
        }
    });
}

function drawFeatureImportanceChart(weights) {
    const colors = getChartThemeColors();
    const fiCtx = document.getElementById("chart-feature-importance").getContext("2d");

    const labels = ["Study Hours", "Attendance", "Prev Marks", "Assignments", "Internal Marks"];
    
    // Fallback if weights don't exist
    const dataVals = weights && weights.length > 0 ? weights.map(w => w * 100) : [20, 20, 20, 20, 20];

    if (charts.featureImportance) {
        charts.featureImportance.destroy();
    }

    charts.featureImportance = new Chart(fiCtx, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [{
                label: "Relative Importance (%)",
                data: dataVals.map(v => parseFloat(v.toFixed(1))),
                backgroundColor: colors.accent + "b0",
                borderColor: colors.accent,
                borderWidth: 1.5,
                borderRadius: 4,
                maxBarThickness: 35
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: 'y', // horizontal bars
            plugins: {
                legend: { display: false },
                tooltip: { backgroundColor: colors.tooltipBg, titleColor: colors.tooltipText, bodyColor: colors.tooltipText }
            },
            scales: {
                x: {
                    title: { display: true, text: "Weight Percentage (%)", color: colors.text, font: { weight: 600 } },
                    grid: { color: colors.grid },
                    ticks: { color: colors.text },
                    min: 0
                },
                y: {
                    grid: { display: false },
                    ticks: { color: colors.text }
                }
            }
        }
    });
}

// ----------------------------------------------------
// 12. Theme Management (Light / Dark Modes)
// ----------------------------------------------------
function toggleTheme() {
    const root = document.documentElement;
    const themeBtn = document.getElementById("theme-toggle");

    if (appState.theme === "dark") {
        appState.theme = "light";
        root.classList.add("light-mode");
        themeBtn.innerHTML = `<i class="fas fa-sun"></i>`;
    } else {
        appState.theme = "dark";
        root.classList.remove("light-mode");
        themeBtn.innerHTML = `<i class="fas fa-moon"></i>`;
    }

    // Refresh charts to match dark/light scales/borders
    drawDashboardCharts();
    if (appState.isTrained && appState.trainedModel) {
        drawFeatureImportanceChart(appState.trainedModel.featureWeights);
    }
}
