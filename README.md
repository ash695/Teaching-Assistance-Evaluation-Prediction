# Teaching Assistant Performance Prediction

**Author:** Ashish Abhishek  
**GitHub:** https://github.com/ash695  

## Overview

A machine learning model that predicts teaching assistant performance categories based on evaluation data, instructor characteristics, course type, and class demographics. This helps universities identify high-performing TAs and optimize teaching assignments.

### Objective
To build a machine learning model that accurately predicts TA performance categories (Low, Medium, High) from evaluation data, enabling better TA selection and training programs.

### Domain
**Education / Academic Performance Analysis**

---

## Dataset

**Source:** University of Wisconsin-Madison Statistics Department TA evaluations

**Size:** 151 TA assignments across regular and summer semesters

**Target Variable:** Performance Category (Multi-class: 1=Low, 2=Medium, 3=High)

### Key Features

- **Native English Speaker** (Binary: 1=Yes, 2=No)
- **Instructor** (Categorical: 25 different instructors)
- **Course** (Categorical: 26 different courses)
- **Semester** (Binary: 1=Summer, 2=Regular)
- **Class Size** (Numerical: number of students)

---

## Project Structure

```
teaching-assistant-evaluation/
├── README.md                    # Project documentation
├── SETUP.md                     # Setup and installation guide
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore file
│
├── notebooks/
│   └── TeachingAssistPred.ipynb # Complete Jupyter notebook with analysis
│
├── src/
│   └── main.py                 # Clean Python code for the project
│
├── data/
│   └── [dataset files]         # Dataset files
│
└── results/
    ├── model_comparison.txt    # Model performance comparison
    ├── confusion_matrix.png    # Confusion matrix visualization
    └── feature_importance.png # Feature importance plot
```

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Statistical analysis of 151 TA assignments
- Distribution of performance across instructors and courses
- Demographic analysis of TAs (native English speakers vs non-native)
- Correlation of class size and performance
- Instructor-course combinations analysis

### 2. Data Preprocessing
- Categorical encoding of instructor and course variables
- Feature scaling/normalization using StandardScaler
- Train-Test split: 80-20
- Handling multi-class classification (3 categories)

### 3. Model Development
Seven machine learning models were trained and evaluated:
- **Random Forest** - Ensemble of decision trees (best performer)
- **Decision Tree** - Single tree classifier
- **Logistic Regression** - Linear multi-class model
- **Naive Bayes** - Probabilistic classifier
- **Support Vector Machine (SVM)** - Non-linear classifier
- **Gradient Boosting** - Advanced ensemble method
- **K-Nearest Neighbors (KNN)** - Distance-based classifier

### 4. Model Evaluation
- Train-test split validation (80-20)
- Cross-validation for robustness
- Performance metrics:
  - Accuracy
  - Precision (per performance level)
  - Recall (per performance level)
  - F1-Score
  - Confusion Matrix

### 5. Model Comparison & Selection
Comprehensive comparison of all models for educational institution deployment.

---

## Results Summary

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** | **67.74%** | **0.6971** | **0.6774** | **0.6827** |
| Decision Tree | 64.52% | 0.6572 | 0.6452 | 0.6478 |
| Logistic Regression | 61.29% | 0.6298 | 0.6129 | 0.6077 |
| Naive Bayes | 61.29% | 0.6297 | 0.6129 | 0.6089 |
| Support Vector Machine | 54.84% | 0.6234 | 0.5484 | 0.5449 |
| Gradient Boosting | 51.61% | 0.5605 | 0.5161 | 0.5238 |
| K-Nearest Neighbors | 48.39% | 0.5419 | 0.4839 | 0.4727 |

### Best Performing Model: Random Forest

**Accuracy:** 67.74%  
**Precision:** 69.71%  
**Recall:** 67.74%  
**F1-Score:** 0.6827  

#### Per-Class Performance (Random Forest)

| Performance Level | Precision | Recall | F1-Score | Support |
|------------------|-----------|--------|----------|---------|
| Low (1) | 0.60 | 0.60 | 0.60 | 10 |
| Medium (2) | 0.58 | 0.70 | 0.64 | 10 |
| High (3) | 0.89 | 0.73 | 0.80 | 11 |

**Macro Average:** 0.69 Precision, 0.68 Recall  
**Weighted Average:** 0.70 Precision, 0.68 Accuracy

### Key Findings

1. **Random Forest is optimal** - Highest accuracy (67.74%) for multi-class TA evaluation prediction.

2. **High performance prediction strongest** - 89% precision for predicting high-performing TAs (0.80 F1-Score), useful for identifying top talent.

3. **Moderate overall performance** - 67.74% accuracy indicates TA performance is influenced by factors beyond the 5 available features (e.g., TA preparation, student background, specific teaching methods).

4. **Balanced performance across categories** - Model maintains reasonable precision and recall across all three performance levels, suitable for practical use.

5. **Native English speaker factor** - One of the influential features; non-native speakers can still achieve high performance with proper support.

---

## Challenges Faced and Solutions

### Challenge 1: Multi-class Classification with Limited Features
**Issue:** Predicting 3 performance categories (Low/Medium/High) with only 5 features proved challenging, limiting model accuracy to 67.74%.  
**Solution:** Used ensemble methods (Random Forest) to extract non-linear patterns and feature interactions. Ensemble's flexibility handles limited feature space better than linear models.

### Challenge 2: Small Dataset Size
**Issue:** Only 151 TA assignments across 151 semesters, limiting training data for robust patterns.  
**Solution:** Applied cross-validation for reliable performance assessment, regularization to prevent overfitting, and ensemble methods known to work well with smaller datasets.

### Challenge 3: Categorical Features Predominance
**Issue:** Most features were categorical (instructor, course), requiring careful encoding.  
**Solution:** Applied one-hot encoding for categorical variables and proper scaling of mixed feature types. Random Forest handles categorical features naturally without extensive preprocessing.

---

## Installation and Setup

For detailed setup instructions, see [SETUP.md](SETUP.md)

### Quick Start
```bash
# Clone the repository
git clone https://github.com/ash695/teaching-assistant-evaluation

# Install dependencies
pip install -r requirements.txt

# Run the analysis
python src/main.py
```

### Using Jupyter Notebook
```bash
jupyter notebook notebooks/TeachingAssistPred.ipynb
```

---

## Technologies Used

### Libraries
- **Pandas** (1.3.0+) - Data manipulation and analysis
- **NumPy** (1.21.0+) - Numerical computing
- **Scikit-learn** (0.24.0+) - Machine learning algorithms
  - RandomForestClassifier, DecisionTreeClassifier, GradientBoostingClassifier
  - LogisticRegression, KNeighborsClassifier, GaussianNB, SVC
  - StandardScaler, OneHotEncoder, train_test_split
- **Matplotlib** (3.3.0+) - Static visualizations
- **Seaborn** (0.11.0+) - Statistical visualizations
- **Jupyter Notebook** - Interactive analysis environment

### Techniques
- Multi-class classification
- Categorical feature encoding
- Feature scaling with StandardScaler
- Ensemble methods (Random Forest, Gradient Boosting)
- Cross-validation for robustness
- Per-class performance evaluation
- Feature importance analysis

---

## Model Recommendations

### For University/Department Implementation
**Recommended Model:** Random Forest

**Reasons:**
1. **Best accuracy (67.74%)** - Suitable for TA performance screening
2. **Excellent high-performer identification (89% precision)** - Useful for recognizing top talent
3. **Balanced predictions** - Works reasonably well across all performance categories
4. **Feature importance** - Can identify which instructor/course combinations lead to better performance
5. **Handles categorical data naturally** - Reduces preprocessing requirements
6. **Interpretable decisions** - Can explain predictions to department leadership

### Deployment Strategy
- Use predictions as supplementary tool, not sole evaluation criterion
- Combine with human instructor evaluations and student feedback
- Identify candidates for TA training programs (Medium → High potential)
- Recognize and reward high-performing TAs
- Analyze instructor-course combinations for optimal TA matching

### Important Note
**This model predicts historical evaluation outcomes.** For improving actual TA performance, additional interventions (training programs, mentoring, resources) are necessary beyond model predictions.

---

## Future Improvements

1. **Feature Engineering** - Add instructor experience, student demographics, course difficulty metrics
2. **Temporal Analysis** - Include semester trends and multi-year progression
3. **Text Analysis** - Incorporate qualitative feedback from evaluations
4. **Deep Learning** - Explore neural networks for complex pattern detection
5. **Recommendation System** - Suggest instructor-TA matches for optimal outcomes
6. **Intervention Tracking** - Measure impact of training programs on model predictions
7. **Fairness Analysis** - Ensure model treats native/non-native speakers equitably
8. **Real-time Feedback** - Provide mid-semester performance predictions for interventions

---

## Key Learnings

- Multi-class classification is more challenging than binary classification with similar features
- Categorical features (instructor, course) are highly predictive in educational contexts
- Small datasets require careful model selection (ensemble methods preferred)
- Department/institutional context significantly influences predictions
- Fairness and bias consideration important in educational assessment models

---

## References

- Multi-class Classification: https://scikit-learn.org/stable/modules/multiclass.html
- Teaching Evaluation Best Practices: CIRTL (Center for the Integration of Research, Teaching and Learning)
- Educational Data Mining: https://sites.google.com/view/edm2024/

---

## License

This project is open source and available under the MIT License.

---

## Contact

**Ashish Abhishek**
- GitHub: https://github.com/ash695
- LinkedIn: https://www.linkedin.com/in/ashish-abhishek-9128761b6
- Email: ash6ash9ash@gmail.com

---

**Last Updated:** June 2026  
**Status:** Complete & Production-Ready
