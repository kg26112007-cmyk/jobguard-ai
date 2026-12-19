# 🛡️ JobGuard AI – Fake Job Posting Detection System

An AI-powered application that helps identify potentially fraudulent job postings using Machine Learning and Generative AI.

## 📌 About the Project

Online job platforms have made job searching easier, but fraudulent job postings can mislead applicants and expose them to scams.

**JobGuard AI** is a machine-learning-based application designed to analyse job descriptions and classify them as either **Genuine** or **Potentially Fraudulent**.

The project combines traditional Machine Learning with an optional Generative AI explanation feature to make predictions easier to understand.

## ✨ Key Features

- **Fake Job Detection:** Classifies job postings as genuine or potentially fraudulent.
- **Text Processing:** Uses TF-IDF to convert textual information into numerical features.
- **Machine Learning Classification:** Uses Logistic Regression to make predictions.
- **Keyword Insights:** Displays influential keywords associated with the prediction.
- **AI-Powered Explanations:** Offers an optional Gemini-powered explanation of the result.
- **Interactive Interface:** Built using Streamlit for a simple user experience.
- **Cloud Deployment:** Accessible through a publicly hosted web application.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data handling and preprocessing |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification model |
| Streamlit | Web application interface |
| Google Gemini API | Optional AI-generated explanations |
| Joblib | Saving and loading trained model files |
| Git & GitHub | Version control and collaboration |

## ⚙️ How It Works

The application follows these steps:

1. **Input:** The user enters a job description into the application.
2. **Preprocessing:** The text is cleaned and prepared for analysis.
3. **Feature Extraction:** TF-IDF converts the text into numerical features.
4. **Prediction:** The trained Logistic Regression model analyses the features.
5. **Result:** The application displays whether the posting is classified as genuine or potentially fraudulent.
6. **Keyword Insights:** Influential keywords are displayed to provide additional context.
7. **AI Explanation:** If enabled, Google Gemini generates a natural-language explanation of the result.

## 🏗️ Model Architecture

**TF-IDF + Logistic Regression**

- TF-IDF converts job-description text into numerical representations.
- Logistic Regression learns patterns from labelled examples.
- Class weighting is used to help address the imbalance between genuine and fraudulent postings in the training dataset.

The model is trained using a labelled dataset of job postings.

## 🚀 Live Application

Try JobGuard AI here:

**https://jobguard-ai-k26112007.streamlit.app**

## 💻 Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/kg26112007-cmyk/jobguard-ai.git
```

### 2. Navigate to the project directory

```bash
cd jobguard-ai
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application should open in your browser.

**Note:** The trained model and vectorizer files must be present in their expected locations. Gemini explanations also require a correctly configured API key through Streamlit secrets.

## 📂 Project Structure

```text
jobguard-ai/
│
├── app.py
├── requirements.txt
├── runtime.txt
│
├── model_files/
│   ├── model.joblib
│   └── vectorizer.joblib
│
└── README.md
```

## 🔍 Limitations

- Predictions are based on patterns learned from the training dataset.
- The model cannot independently verify whether a company or recruiter is genuine.
- A genuine posting may sometimes be classified as fraudulent, and vice versa.
- The model's score should not be treated as a guaranteed probability of fraud.
- Gemini explanations are optional and depend on API availability and configuration.

**Important:** JobGuard AI is an assistance tool, not a guarantee of job-posting authenticity. Users should independently verify recruiters and employers before sharing personal information or accepting job offers.

## 🔮 Future Scope

- Experiment with advanced NLP and transformer-based models.
- Expand and improve the training dataset.
- Add more detailed explanations of suspicious job-posting patterns.
- Improve model performance on previously unseen job descriptions.
- Explore additional verification features for recruiters and companies.

## 👥 Team Collaboration

This project was developed collaboratively as part of an academic learning project.

**Contributors:**
- Kritika Gupta [Team Leader]
- Aekam singh
- Bhanvi Thakur

## 🎯 Project Objective

Our objective is to apply Machine Learning and Generative AI to a real-world problem by developing an accessible tool that helps job seekers identify potentially fraudulent job postings.

---

**Built with Python, Machine Learning, and AI.**
