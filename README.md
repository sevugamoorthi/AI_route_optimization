# 🤖 Industrial Optimization Models – Transportation, Inventory & Maintenance

This project builds **three intelligent machine learning models** to optimize industrial operations — covering **transportation efficiency**, **inventory management**, and **predictive maintenance**.

Each model is trained on simulated datasets and saved as `.pkl` files for later deployment or integration into larger systems.

---

## 📁 Project Structure

```
📦 AI_route_optimization-Models
 ┣ 📜 train_models.py
 ┣ 📜 transport_prediction_model.pkl
 ┣ 📜 inventor_prediction_model.pkl
 ┗ 📜 maintenance_prediction_model.pkl
```

---

## 🚀 Overview

| Domain | Model Used | Description |
|:-------|:------------|:------------|
| **Transportation Route Optimization** | Linear Regression | Predicts delivery time based on distance, fuel cost, and load. |
| **Inventory Management** | Decision Tree Regressor | Predicts optimal stock levels from demand and existing inventory. |
| **Predictive Maintenance** | Neural Network (Keras) | Estimates failure probability based on machine usage hours. |

---

## ⚙️ Technologies Used

- **Python 3.10+**
- **NumPy**
- **Pandas**
- **Scikit-learn**
- **TensorFlow / Keras**
- **Pickle (for model serialization)**

---

## 🧠 Model Details

### 🛣️ 1. Route Optimization (Linear Regression)
- Inputs:  
  - `distance_km`  
  - `fuel_cost_per_km`  
  - `load_tons`
- Target:  
  - `time_hours`
- Output: Predicted transportation time for route planning.

---

### 🏭 2. Inventory Management (Decision Tree Regressor)
- Inputs:  
  - `stock`  
  - `demand_rate`
- Target:  
  - `stock` (predicted optimal level)
- Output: Helps balance inventory vs. demand.

---

### ⚙️ 3. Predictive Maintenance (Neural Network)
- Inputs:  
  - `hours_used`
- Target:  
  - `failure_rate`
- Architecture:
  - Dense(16, relu)
  - Dense(8, relu)
  - Dense(1, sigmoid)
- Output: Probability of machine failure.

---

## 🧩 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/sevugamoorthi/AI_route_optimization.git
   cd AI_route_optimization/Trainig/
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the training script:
   ```bash
   python logistic_project.py
   ```

4. The following models will be saved automatically:
   ```
   transport_prediction_model.pkl
   inventor_prediction_model.pkl
   maintenance_prediction_model.pkl
   ```

---

## 🧪 Example Use Case

You can load any trained model for prediction:

```python
import pickle
import numpy as np

# Load the transport model
with open("transport_prediction_model.pkl", "rb") as file:
    model_transport = pickle.load(file)

# Example prediction
example_data = np.array([[500, 1.2, 20]])  # [distance_km, fuel_cost_per_km, load_tons]
predicted_time = model_transport.predict(example_data)
print(f"Predicted Transport Time: {predicted_time[0]:.2f} hours")
```

---

## 📊 Dataset Description

This project uses **synthetic datasets** generated with NumPy for demonstration purposes:

- `transport_data` – distance, fuel cost, time, and load
- `inventory_data` – stock levels and demand rate
- `maintenance_data` – machine hours and failure rates

These datasets mimic real-world operational patterns in logistics and manufacturing.

---

## 📈 Model Export

All models are serialized using `pickle` for later deployment:
```python
with open("inventor_prediction_model.pkl", "wb") as file:
    pickle.dump(model_inventory, file)
```

## 👤 Author

**Sevugamoorthi**  
📧 [sevugamoorthi738@gmail.com](mailto:sevugamoorthi738@gmail.com)    

> ⚡ Industrial AI Models for smarter logistics, manufacturing, and maintenance.
