# CuraSix: Multi-Model Healthcare Diagnostics & IoT Platform

CuraSix is an integrated hardware and machine learning ecosystem designed to predict, classify, and monitor various patient health metrics. The platform leverages multiple specialized Machine Learning and Deep Learning models along with an IoT hardware layer (Arduino) to process patient vitals, clinical data, lifestyle characteristics, and environmental factors.

---

## 🌿 Repository Branch Navigation

The repository uses a branch-per-model structure. Each branch contains the specific dataset, training pipelines, evaluation reports, and serialized model files for that clinical area.

| Branch Name | Health Focus Area | Primary Model Types | Core Dataset |
| :--- | :--- | :--- | :--- |
| **[`Fever-Model`](https://github.com/SciAditya03/CuraSix/tree/Fever-Model)** *(Default)* | Fever & Infection Symptoms Classification | Random Forest Classifier | `enhanced_fever_medicine_recommendation.csv` |
| **[`Dehydration-Model`](https://github.com/SciAditya03/CuraSix/tree/Dehydration-Model)** | Dehydration Diagnosis | Deep Neural Network (TensorFlow) | `dehydration_estimation_with_labels.csv` |
| **[`Respiratory-Model`](https://github.com/SciAditya03/CuraSix/tree/Respiratory-Model)** | Respiratory Symptoms Classification | Random Forest & Deep Neural Network | `Respiratory data sets.csv` |
| **[`SleepCycle-Model`](https://github.com/SciAditya03/CuraSix/tree/SleepCycle-Model)** | Sleep Quality Prediction | Tuned Random Forest Classifier | `Sleep_health_and_lifestyle_dataset.csv` |
| **[`StressModel`](https://github.com/SciAditya03/CuraSix/tree/StressModel)** | Stress Level Evaluation | Deep Neural Network (TensorFlow) | `Stress_dataset.csv` |
| **[`ArduinoCuraSix`](https://github.com/SciAditya03/CuraSix/tree/ArduinoCuraSix)** | Hardware Sensor Data Streaming | Arduino C++ Sketch (`.ino`) | IoT Sensor Libraries |

---

## 🛠️ Hardware Integration (`ArduinoCuraSix` Branch)

The hardware layer collects raw clinical vitals and streams them via Serial communication to feed the predictive models. The code is located in `sketch_feb16a.ino` and supports the following sensor integrations:

- **MAX30102 (`MAX30105.h`):** Reads photoplethysmography (PPG) signals to calculate **Heart Rate Variability (HRV)**, **Heart Rate**, and **SpO2 (Blood Oxygen Saturation)**.
- **MLX90632 (`SparkFun_MLX90632.h`):** Measures non-contact infrared **Skin Temperature**.
- **MAX30001 (`MAX30001.h`):** Captures **Bioelectrical Impedance** for body fluid estimation.
- **Analog GSR Sensor (Pin 34):** Measures Galvanic Skin Response (skin conductance) to evaluate physiological arousal/stress.

---

## 📊 Detailed Model Overview

### 1. Fever & Infection Model (`Fever-Model` Branch)
Classifies a patient's overall state into flu, fever, cold, or healthy based on a broad list of symptoms and patient metrics.
- **Input Features (20):** `Temperature`, `Fever_Severity`, `Age`, `Gender`, `BMI`, `Headache`, `Body_Ache`, `Fatigue`, `Chronic_Conditions`, `Allergies`, `Smoking_History`, `Alcohol_Consumption`, `Humidity`, `AQI`, `Physical_Activity`, `Diet_Type`, `Heart_Rate`, `Blood_Pressure`, `Previous_Medication`, `Recommended_Medication`
- **Target Classes:** `flu`, `fever`, `cold`, `healthy` (defined via clinical vitals heuristics)
- **Algorithm:** Random Forest Classifier
- **Artifacts:** `random_forest_model.pkl`

---

### 2. Dehydration Model (`Dehydration-Model` Branch)
Estimates dehydration state based on body mass changes and electrical bioimpedance.
- **Input Features (5):** `weight measured using InBody 720 [kg]`, `impedance right arm at 1000kHz [Ohm]`, `temperature right hand [degree C]`, `weight_change_%`
- **Target Classes:** `dehydrated` vs `not dehydrated` (Binary classification)
- **Algorithm:** Deep Neural Network (Dense 128 -> Dropout 0.5 -> Dense 64 -> Dropout 0.5 -> Sigmoid)
- **Artifacts:** `dehyd_model.h5`, `dehyd_scaler.pkl`

---

### 3. Respiratory Symptoms Model (`Respiratory-Model` Branch)
Predicts the nature of respiratory symptoms by analyzing cardiopulmonary vitals.
- **Input Features (5):** `HR` (Heart Rate), `PULSE`, `RESP` (Respiration Rate), `SpO2` (Oxygen Saturation), `Temperature`
- **Target Classes:** `flu`, `fever`, `cold`, `healthy`
- **Algorithms:**
  1. **Random Forest Classifier** (`random_forest_infection_model.pkl`)
  2. **Feedforward Neural Network** (Dense 32 -> Dense 16 -> Softmax; `neural_network_infection_model.h5`)

---

### 4. Sleep Quality Predictor (`SleepCycle-Model` Branch)
Predicts sleep quality ratings using demographic, lifestyle, and health indicators.
- **Input Features:** `Age`, `Sleep Duration`, `Stress Level`, `Heart Rate`, `Sleep Disorder` (e.g., Insomnia, Sleep Apnea), `Gender`
- **Target Output:** `Quality of Sleep` (Discrete rating from 1 to 10)
- **Algorithm:** Baseline & Hyperparameter-Tuned Random Forest Classifier (`n_estimators=200`, `max_depth=10`, `min_samples_split=5`)
- **Artifacts:** `rf_model_tuned.pkl`, `rf_model_tuned.h5`

---

### 5. Stress Level Classifier (`StressModel` Branch)
Evaluates real-time psychological stress from cardiorespiratory and electrodermal responses.
- **Input Features (3):** `HRV` (Heart Rate Variability), `HeartRate`, `GSR` (Galvanic Skin Response)
- **Target Classes:** `0` (No Stress), `1` (Mild Stress), `2` (High Stress)
- **Algorithm:** Deep Neural Network (Dense 128 -> Dropout 0.5 -> Dense 64 -> Dropout 0.5 -> Softmax)
- **Artifacts:** `stress_model.h5`, `stress_scaler.pkl`

---

## 🛠️ Setup and Installation

### 1. Clone the Repository
```bash
git clone https://github.com/SciAditya03/CuraSix.git
cd CuraSix
```

### 2. Navigate to a Specific Model Branch
Because different models reside on different branches, check out the branch of interest:
```bash
# E.g., to explore the Dehydration Model
git checkout Dehydration-Model

# E.g., to explore the Stress Model
git checkout StressModel
```

### 3. Create a Virtual Environment and Install Dependencies
Ensure you have Python 3.10+ installed.
```bash
# Create environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required libraries (Adjust depending on branch requirements)
pip install pandas numpy scikit-learn tensorflow joblib
```

### 4. Train and Evaluate
Run the respective Python pipeline script on the checked-out branch:
```bash
# E.g., on the StressModel branch
python stress_prediction_model.py
```
This will fit the model, print evaluation metrics (accuracy, classification reports, confusion matrices), and serialize the model files.
