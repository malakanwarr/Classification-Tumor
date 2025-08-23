# Breast Cancer Classification using Neural Networks

This project focuses on predicting whether a tumor is **benign** or **malignant** based on the **Wisconsin Breast Cancer Dataset** using a deep learning model implemented with **TensorFlow/Keras**.

## Dataset
- The dataset contains **569 samples** with **30 numeric features** extracted from digitized images of breast masses.
- Target variable: `benign_0__mal_1`  
  - `0` → Benign  
  - `1` → Malignant

## Exploratory Data Analysis (EDA)
- The dataset was inspected using `describe()` and visualized with:
  - **Countplot** for target distribution  
  - **Correlation heatmap** to identify relationships between features  
  - **Bar plot** to check correlation with the target
- Observed that some features are highly correlated, which is important for model performance.

## Data Preprocessing
- Split the dataset into **training (75%)** and **testing (25%)** sets.  
- Applied **MinMaxScaler** to normalize feature values between 0 and 1.  

## Model Architecture
- Used a **Sequential Neural Network** with:
  - Input layer: 30 neurons, ReLU activation  
  - Hidden layer: 15 neurons, ReLU activation  
  - Output layer: 1 neuron, **Sigmoid activation** for binary classification
- Loss function: `binary_crossentropy`  
- Optimizer: `adam`  

## Training
- Model trained for **600 epochs** with validation on the test set.  
- Performance was monitored using **loss curves** during training.  

## Results
- The model successfully learned to classify tumors as benign or malignant.  
- High accuracy can be achieved with proper preprocessing and normalization.  

## Tools & Libraries
- Python 3  
- pandas, numpy  
- matplotlib, seaborn  
- scikit-learn (train_test_split, MinMaxScaler)  
- TensorFlow/Keras (Sequential, Dense, Dropout)  

## Conclusion
- Neural networks are effective for binary classification tasks on medical datasets.  
- Proper scaling and architecture selection are crucial for high predictive performance.  
- Further improvements can include **dropout layers, hyperparameter tuning**, or **cross-validation**.
