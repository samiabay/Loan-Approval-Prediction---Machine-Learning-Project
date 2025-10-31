# Loan Approval Prediction - Machine Learning Project

A comprehensive machine learning project that predicts loan approval status using classification algorithms. This project implements data preprocessing, exploratory data analysis, and multiple ML models to achieve accurate predictions.


## 🎯 Overview

This project aims to predict whether a loan application will be approved or rejected based on various applicant features such as income, credit history, education, and property area. The system uses machine learning algorithms to automate the loan approval decision-making process.

## ✨ Features

- **Comprehensive Data Preprocessing**: Handles missing values, outliers, and feature encoding
- **Exploratory Data Analysis (EDA)**: Visualizations and statistical analysis of loan data
- **Class Imbalance Handling**: Uses SMOTE (Synthetic Minority Over-sampling Technique)
- **Multiple ML Models**: Implements Logistic Regression and Random Forest classifiers
- **Model Evaluation**: Includes accuracy, precision, recall, F1-score, ROC curves, and confusion matrices
- **Pipeline Architecture**: Efficient preprocessing and model training pipelines
- **Hyperparameter Optimization**: Ready for GridSearchCV integration

## 📊 Dataset

The project uses a loan dataset (`loan_data.csv`) containing the following features:

**Input Features:**
- `Gender`: Male/Female
- `Married`: Marital status
- `Dependents`: Number of dependents
- `Education`: Graduate/Not Graduate
- `Self_Employed`: Employment status
- `ApplicantIncome`: Income of the applicant
- `CoapplicantIncome`: Income of the co-applicant
- `LoanAmount`: Loan amount requested
- `Loan_Amount_Term`: Loan repayment term
- `Credit_History`: Credit history meets guidelines
- `Property_Area`: Urban/Semi-Urban/Rural

**Target Variable:**
- `Loan_Status`: Y (Approved) / N (Rejected)

## 🚀 Installation

### Prerequisites

- Python 3.7+
- Google Colab (optional, for notebook execution)

### Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

### Installation Steps

1. Clone the repository:
```bash
git clone https://github.com/yourusername/loan-approval-prediction.git
cd loan-approval-prediction
```

2. Place your `loan_data.csv` file in the project directory

## 💻 Usage

### Running the Script

```bash
python prédiction_d'approbation_de_prêt.py
```

### Running in Google Colab

1. Upload the notebook to Google Colab
2. Upload your `loan_data.csv` when prompted
3. Run all cells sequentially

### Making Predictions

```python
# Load the trained model
import joblib
model = joblib.load('best_loan_model.pkl')

# Prepare new data
new_applicant = pd.DataFrame({
    'Gender': ['Male'],
    'Married': ['Yes'],
    'Dependents': ['0'],
    'Education': ['Graduate'],
    'Self_Employed': ['No'],
    'ApplicantIncome': [5000],
    'CoapplicantIncome': [1500],
    'LoanAmount': [150],
    'Loan_Amount_Term': [360],
    'Credit_History': [1.0],
    'Property_Area': ['Urban']
})

# Make prediction
prediction = model.predict(new_applicant)
print("Loan Approved!" if prediction[0] == 1 else "Loan Rejected")
```

## 📁 Project Structure

```
loan-approval-prediction/
│
├── Prédiction_d'approbation_de_prêt.ipynb    # Main script
├── loan_data.csv                           # Dataset 
├── README.md                               # Project documentation

```

## 🤖 Models

### 1. Logistic Regression
- **Hyperparameters**: C=0.01, solver='liblinear'
- **Use Case**: Baseline model for binary classification
- **Advantages**: Fast training, interpretable results

### 2. Random Forest
- **Hyperparameters**: n_estimators=200, max_depth=None, min_samples_split=2
- **Use Case**: Ensemble method for robust predictions
- **Advantages**: Handles non-linear relationships, feature importance analysis

## 📈 Results

The models are evaluated using multiple metrics:

- **Accuracy**: Overall correctness of predictions
- **Precision**: Proportion of correct positive predictions
- **Recall**: Ability to identify all positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the receiver operating characteristic curve
- **Confusion Matrix**: Detailed breakdown of prediction results

### Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD |

*Note: Run the script to populate actual results*

## 🛠️ Technologies Used

- **Python 3.x**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Matplotlib & Seaborn**: Data visualization
- **Scikit-learn**: Machine learning algorithms and tools
- **Imbalanced-learn**: SMOTE for handling class imbalance
- **Joblib**: Model serialization

## 📝 Key Steps in the Pipeline

1. **Data Loading**: Import loan dataset
2. **Exploratory Data Analysis**: Visualize distributions and relationships
3. **Data Preprocessing**:
   - Handle missing values using mode/median imputation
   - Remove outliers using IQR method
   - Encode categorical variables
   - Apply SMOTE for class balancing
4. **Feature Scaling**: Standardize numerical features
5. **Model Training**: Train Logistic Regression and Random Forest
6. **Model Evaluation**: Compare models using multiple metrics
7. **Model Selection**: Choose best model based on F1-score


## 📄 License

This project is created for educational purposes.

## 👥 Authors

- Samia BAYLOUL - Machine Learning Project - Loan Approval Prediction

## 🙏 Acknowledgments

- Dataset source: [Add source if applicable]
- Inspiration from various loan prediction projects
- Scikit-learn documentation and community

## 📧 Contact

For questions or feedback, please reach out to bayloul.samia1108@gmail.com

**Note**: This is an educational project for demonstrating machine learning techniques in loan approval prediction. It should not be used for actual loan decision-making without proper validation and regulatory compliance.

