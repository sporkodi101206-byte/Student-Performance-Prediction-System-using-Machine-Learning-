// Dataset and Generation Utility for Student Performance Prediction System

const FIRST_NAMES = [
    "Aarav", "Ananya", "Vihaan", "Diya", "Reyansh", "Prisha", "Arjun", "Ira", "Sai", "Aadhya",
    "James", "Olivia", "Liam", "Emma", "Noah", "Ava", "Oliver", "Sophia", "Elijah", "Isabella",
    "Mason", "Mia", "Lucas", "Charlotte", "Ethan", "Amelia", "Logan", "Harper", "Alexander", "Evelyn",
    "Daniel", "Abigail", "Matthew", "Emily", "Henry", "Elizabeth", "Jackson", "Sofia", "Sebastian", "Avery",
    "David", "Ella", "Carter", "Madison", "Wyatt", "Scarlett", "Jayden", "Victoria", "John", "Aria"
];

const LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Mehta", "Joshi", "Rao", "Nair", "Reddy", "Gupta", "Sen",
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez",
    "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson",
    "Walker", "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores"
];

function getRandomElement(arr) {
    return arr[Math.floor(Math.random() * arr.length)];
}

function getRandomRange(min, max) {
    return Math.random() * (max - min) + min;
}

// Generate a single student based on realistic metrics and correlations
function generateStudent(idNumber) {
    const id = `STU${String(idNumber).padStart(3, '0')}`;
    const name = `${getRandomElement(FIRST_NAMES)} ${getRandomElement(LAST_NAMES)}`;
    
    // Generate features with some variation
    // Attendance: clustered towards higher values but with some low tail
    let attendance;
    if (Math.random() < 0.15) {
        attendance = Math.round(getRandomRange(40, 70)); // Low attendance group
    } else {
        attendance = Math.round(getRandomRange(70, 100)); // Normal/High attendance group
    }
    
    // Study Hours: clustered between 1 and 10 hours daily
    let studyHours;
    if (Math.random() < 0.20) {
        studyHours = parseFloat(getRandomRange(1, 3.5).toFixed(1)); // Low study
    } else {
        studyHours = parseFloat(getRandomRange(3.5, 9.5).toFixed(1)); // High study
    }
    
    // Previous Marks (out of 100)
    const previousMarks = Math.round(getRandomRange(30, 98));
    
    // Assignments (out of 100) - highly correlated with study hours and attendance
    const assignBase = (studyHours / 10) * 40 + (attendance / 100) * 40 + getRandomRange(10, 20);
    const assignments = Math.min(100, Math.max(0, Math.round(assignBase)));
    
    // Internal Marks (out of 50) - correlated with attendance and previous marks
    const internalBase = (attendance / 100) * 20 + (previousMarks / 100) * 20 + getRandomRange(2, 10);
    const internalMarks = Math.min(50, Math.max(0, Math.round(internalBase)));
    
    // Compute a score to determine Final Result and Grade.
    // Coefficients are designed so that attendance and study hours are key, but previous marks also matter.
    const normalizedStudy = (studyHours / 10) * 100; // Scaled to 0-100
    const normalizedInternal = (internalMarks / 50) * 100; // Scaled to 0-100
    
    const weightedSum = (
        0.25 * normalizedStudy +
        0.30 * attendance +
        0.20 * previousMarks +
        0.15 * assignments +
        0.10 * normalizedInternal
    );
    
    // Add noise (between -6 and +6)
    const noise = getRandomRange(-6, 6);
    const finalScore = Math.min(100, Math.max(0, weightedSum + noise));
    
    // Determine Result (Pass/Fail) and Grade
    // Pass mark threshold: 50%
    const finalResult = finalScore >= 50 ? "Pass" : "Fail";
    
    let grade;
    if (finalScore >= 85) grade = "A";
    else if (finalScore >= 70) grade = "B";
    else if (finalScore >= 55) grade = "C";
    else if (finalScore >= 45) grade = "D";
    else grade = "F";
    
    return {
        Student_ID: id,
        Student_Name: name,
        Study_Hours: studyHours,
        Attendance: attendance,
        Previous_Marks: previousMarks,
        Assignments: assignments,
        Internal_Marks: internalMarks,
        Final_Result: finalResult,
        Grade: grade,
        Score_Estimate: Math.round(finalScore) // hidden internal score for checking regression
    };
}

// Generate an array of N students
function generateDataset(count) {
    const students = [];
    for (let i = 1; i <= count; i++) {
        students.push(generateStudent(i));
    }
    return students;
}

// Default set of 40 students to ensure immediate data on load
const DEFAULT_STUDENTS = [
    { Student_ID: "STU001", Student_Name: "Aarav Sharma", Study_Hours: 8.2, Attendance: 92, Previous_Marks: 85, Assignments: 90, Internal_Marks: 45, Final_Result: "Pass", Grade: "A", Score_Estimate: 88 },
    { Student_ID: "STU002", Student_Name: "Ananya Patel", Study_Hours: 6.5, Attendance: 88, Previous_Marks: 72, Assignments: 82, Internal_Marks: 38, Final_Result: "Pass", Grade: "B", Score_Estimate: 76 },
    { Student_ID: "STU003", Student_Name: "Vihaan Mehta", Study_Hours: 3.1, Attendance: 65, Previous_Marks: 45, Assignments: 55, Internal_Marks: 24, Final_Result: "Fail", Grade: "F", Score_Estimate: 47 },
    { Student_ID: "STU004", Student_Name: "Diya Joshi", Study_Hours: 7.8, Attendance: 95, Previous_Marks: 89, Assignments: 95, Internal_Marks: 47, Final_Result: "Pass", Grade: "A", Score_Estimate: 91 },
    { Student_ID: "STU005", Student_Name: "Reyansh Gupta", Study_Hours: 4.5, Attendance: 78, Previous_Marks: 60, Assignments: 70, Internal_Marks: 31, Final_Result: "Pass", Grade: "C", Score_Estimate: 63 },
    { Student_ID: "STU006", Student_Name: "Prisha Nair", Study_Hours: 2.3, Attendance: 50, Previous_Marks: 35, Assignments: 40, Internal_Marks: 18, Final_Result: "Fail", Grade: "F", Score_Estimate: 36 },
    { Student_ID: "STU007", Student_Name: "Arjun Reddy", Study_Hours: 9.0, Attendance: 98, Previous_Marks: 94, Assignments: 98, Internal_Marks: 49, Final_Result: "Pass", Grade: "A", Score_Estimate: 96 },
    { Student_ID: "STU008", Student_Name: "Ira Sharma", Study_Hours: 5.8, Attendance: 84, Previous_Marks: 68, Assignments: 75, Internal_Marks: 34, Final_Result: "Pass", Grade: "B", Score_Estimate: 71 },
    { Student_ID: "STU009", Student_Name: "Sai Rao", Study_Hours: 1.8, Attendance: 42, Previous_Marks: 40, Assignments: 35, Internal_Marks: 15, Final_Result: "Fail", Grade: "F", Score_Estimate: 31 },
    { Student_ID: "STU010", Student_Name: "Aadhya Sen", Study_Hours: 7.2, Attendance: 90, Previous_Marks: 81, Assignments: 88, Internal_Marks: 42, Final_Result: "Pass", Grade: "A", Score_Estimate: 83 },
    { Student_ID: "STU011", Student_Name: "James Smith", Study_Hours: 5.0, Attendance: 82, Previous_Marks: 65, Assignments: 72, Internal_Marks: 33, Final_Result: "Pass", Grade: "C", Score_Estimate: 66 },
    { Student_ID: "STU012", Student_Name: "Olivia Johnson", Study_Hours: 8.5, Attendance: 94, Previous_Marks: 90, Assignments: 92, Internal_Marks: 46, Final_Result: "Pass", Grade: "A", Score_Estimate: 90 },
    { Student_ID: "STU013", Student_Name: "Liam Williams", Study_Hours: 3.5, Attendance: 70, Previous_Marks: 52, Assignments: 60, Internal_Marks: 26, Final_Result: "Fail", Grade: "D", Score_Estimate: 53 },
    { Student_ID: "STU014", Student_Name: "Emma Brown", Study_Hours: 6.2, Attendance: 85, Previous_Marks: 74, Assignments: 80, Internal_Marks: 37, Final_Result: "Pass", Grade: "B", Score_Estimate: 74 },
    { Student_ID: "STU015", Student_Name: "Noah Jones", Study_Hours: 2.1, Attendance: 55, Previous_Marks: 38, Assignments: 45, Internal_Marks: 20, Final_Result: "Fail", Grade: "F", Score_Estimate: 38 },
    { Student_ID: "STU016", Student_Name: "Ava Garcia", Study_Hours: 7.5, Attendance: 91, Previous_Marks: 84, Assignments: 89, Internal_Marks: 43, Final_Result: "Pass", Grade: "A", Score_Estimate: 84 },
    { Student_ID: "STU017", Student_Name: "Oliver Miller", Study_Hours: 4.8, Attendance: 80, Previous_Marks: 61, Assignments: 68, Internal_Marks: 30, Final_Result: "Pass", Grade: "C", Score_Estimate: 63 },
    { Student_ID: "STU018", Student_Name: "Sophia Davis", Study_Hours: 9.2, Attendance: 97, Previous_Marks: 96, Assignments: 99, Internal_Marks: 48, Final_Result: "Pass", Grade: "A", Score_Estimate: 96 },
    { Student_ID: "STU019", Student_Name: "Elijah Rodriguez", Study_Hours: 1.5, Attendance: 38, Previous_Marks: 30, Assignments: 30, Internal_Marks: 12, Final_Result: "Fail", Grade: "F", Score_Estimate: 26 },
    { Student_ID: "STU020", Student_Name: "Isabella Martinez", Study_Hours: 6.8, Attendance: 89, Previous_Marks: 77, Assignments: 84, Internal_Marks: 39, Final_Result: "Pass", Grade: "B", Score_Estimate: 78 },
    { Student_ID: "STU021", Student_Name: "Mason Hernandez", Study_Hours: 5.5, Attendance: 83, Previous_Marks: 70, Assignments: 74, Internal_Marks: 35, Final_Result: "Pass", Grade: "B", Score_Estimate: 71 },
    { Student_ID: "STU022", Student_Name: "Mia Lopez", Study_Hours: 7.0, Attendance: 92, Previous_Marks: 80, Assignments: 86, Internal_Marks: 41, Final_Result: "Pass", Grade: "B", Score_Estimate: 81 },
    { Student_ID: "STU023", Student_Name: "Lucas Gonzalez", Study_Hours: 2.8, Attendance: 60, Previous_Marks: 48, Assignments: 50, Internal_Marks: 22, Final_Result: "Fail", Grade: "F", Score_Estimate: 45 },
    { Student_ID: "STU024", Student_Name: "Charlotte Wilson", Study_Hours: 8.0, Attendance: 96, Previous_Marks: 91, Assignments: 94, Internal_Marks: 46, Final_Result: "Pass", Grade: "A", Score_Estimate: 91 },
    { Student_ID: "STU025", Student_Name: "Ethan Anderson", Study_Hours: 4.2, Attendance: 76, Previous_Marks: 58, Assignments: 65, Internal_Marks: 29, Final_Result: "Fail", Grade: "D", Score_Estimate: 59 },
    { Student_ID: "STU026", Student_Name: "Amelia Thomas", Study_Hours: 6.0, Attendance: 86, Previous_Marks: 75, Assignments: 78, Internal_Marks: 38, Final_Result: "Pass", Grade: "B", Score_Estimate: 75 },
    { Student_ID: "STU027", Student_Name: "Logan Taylor", Study_Hours: 3.2, Attendance: 68, Previous_Marks: 50, Assignments: 55, Internal_Marks: 25, Final_Result: "Fail", Grade: "F", Score_Estimate: 50 },
    { Student_ID: "STU028", Student_Name: "Harper Moore", Study_Hours: 8.8, Attendance: 97, Previous_Marks: 93, Assignments: 96, Internal_Marks: 47, Final_Result: "Pass", Grade: "A", Score_Estimate: 94 },
    { Student_ID: "STU029", Student_Name: "Alexander Jackson", Study_Hours: 4.6, Attendance: 79, Previous_Marks: 62, Assignments: 67, Internal_Marks: 32, Final_Result: "Pass", Grade: "C", Score_Estimate: 63 },
    { Student_ID: "STU030", Student_Name: "Evelyn Martin", Study_Hours: 7.4, Attendance: 91, Previous_Marks: 82, Assignments: 88, Internal_Marks: 42, Final_Result: "Pass", Grade: "A", Score_Estimate: 83 },
    { Student_ID: "STU031", Student_Name: "Daniel Lee", Study_Hours: 5.2, Attendance: 81, Previous_Marks: 66, Assignments: 73, Internal_Marks: 34, Final_Result: "Pass", Grade: "C", Score_Estimate: 67 },
    { Student_ID: "STU032", Student_Name: "Abigail Perez", Study_Hours: 8.3, Attendance: 93, Previous_Marks: 88, Assignments: 91, Internal_Marks: 44, Final_Result: "Pass", Grade: "A", Score_Estimate: 88 },
    { Student_ID: "STU033", Student_Name: "Matthew Thompson", Study_Hours: 2.5, Attendance: 52, Previous_Marks: 42, Assignments: 45, Internal_Marks: 19, Final_Result: "Fail", Grade: "F", Score_Estimate: 39 },
    { Student_ID: "STU034", Student_Name: "Emily White", Study_Hours: 6.4, Attendance: 87, Previous_Marks: 73, Assignments: 81, Internal_Marks: 37, Final_Result: "Pass", Grade: "B", Score_Estimate: 75 },
    { Student_ID: "STU035", Student_Name: "Henry Harris", Study_Hours: 1.9, Attendance: 45, Previous_Marks: 33, Assignments: 38, Internal_Marks: 16, Final_Result: "Fail", Grade: "F", Score_Estimate: 32 },
    { Student_ID: "STU036", Student_Name: "Elizabeth Sanchez", Study_Hours: 7.6, Attendance: 93, Previous_Marks: 86, Assignments: 90, Internal_Marks: 45, Final_Result: "Pass", Grade: "A", Score_Estimate: 87 },
    { Student_ID: "STU037", Student_Name: "Jackson Clark", Study_Hours: 4.9, Attendance: 80, Previous_Marks: 63, Assignments: 69, Internal_Marks: 31, Final_Result: "Pass", Grade: "C", Score_Estimate: 64 },
    { Student_ID: "STU038", Student_Name: "Sofia Ramirez", Study_Hours: 9.5, Attendance: 99, Previous_Marks: 97, Assignments: 99, Internal_Marks: 49, Final_Result: "Pass", Grade: "A", Score_Estimate: 98 },
    { Student_ID: "STU039", Student_Name: "Sebastian Lewis", Study_Hours: 1.2, Attendance: 30, Previous_Marks: 25, Assignments: 25, Internal_Marks: 10, Final_Result: "Fail", Grade: "F", Score_Estimate: 21 },
    { Student_ID: "STU040", Student_Name: "Avery Robinson", Study_Hours: 6.7, Attendance: 88, Previous_Marks: 76, Assignments: 83, Internal_Marks: 39, Final_Result: "Pass", Grade: "B", Score_Estimate: 77 }
];
