# Prediction of Obesity Levels Using PySpark

## 📌 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis-see-main-notebook-for-eda)
- [Tools and Techniques](#tools--techniques)
- [Results & Insights](#results-see-main-notebook-for-results)
- [Author](#author)

## Overview

Obesity is a growing public health concern affecting many adult individuals in the world. This project focuses on using three machine learning algorithms in <b>PySpark</b> to classify individuals into seven obesity categories, as shown in <b>Table 1</b>. Our approach involved exploring the distribution and trends in our data using Tableau and then implementing a z-score normalisation of certain features before employing a grid search hyperparameter tuning method to optimise our model’s performance. We used a 5-fold cross-validation to get a robust estimate of our model's performance and selected the performance of our models on the cross-validation set as the baseline performance. The result of our experiments showed that all our models, besides logistic regression, exceeded the baseline after hyperparameter tuning. Overall, logistic regression (F1: 0.944, accuracy: 0.944) emerged the best classifier on the test set followed by random forest (F1: 0.939, accuracy: 0.939) and decision tree (F1: 0.904, accuracy: 0.904).


#### Table 1. Categories of Obesity  *(Adapted from De-La-Hoz-Correa et al. (2019))*  

| **Obesity Category**   | **Body Mass Index (BMI) Range** |
|-------------------------|----------------------------------|
| Insufficient Weight     | Less than 18.5                  |
| Normal Weight           | 18.5 – 24.9                     |
| Overweight Level I      | 25.0 – 29.9*                    |
| Overweight Level II     | 25.0 – 29.9*                    |
| Obesity Type I          | 30.0 – 34.9                     |
| Obesity Type II         | 35.0 – 39.9                     |
| Obesity Type III        | Greater than 40                 |

\* The dataset creators did not specify the subdivision of overweight levels; however, the general WHO classification of overweight is **25.0 – 29.9**. 


---

## Dataset
- **Source:** [UCI ML Repo](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition)  
- **Size:** 2111 rows × 17 columns  
- **Key Features:** Age, Gender, Height, Weight, BMI, Obesity Level, Physical Activity, Alcohol Consumption, Smoking Habits, Food Between Meals, Family Obesity History, Technology Use  

---
## Exploratory Data Analysis (See main notebook for EDA)
### Overview of EDA


...initial exploration of data indicated that the number of participants by obesity category was roughly balanced, as shown in Figure B1, with the gender distribution of participants being roughly equal, with the number of males (1068, 51%) slightly more than the females (1043, 49%), as illustrated in Figure B2 (see Appendix B). Further analysis of the distribution of gender by obesity category revealed that more males suffered from obesity type II (295, 99%), obesity type 1 (195, 56%), and overweight level II (187, 65%). Simultaneously, females suffered more from insufficient weight (173, 64%) and obesity type III (323, 99%), as shown in Figure B2. The distribution of participants' ages was right-skewed, indicating that many participants were younger than the mean, as illustrated in Figure B3. Figure 1 shows an overview of the participants' demographics...


<figure>
    <img src="EDA Images (Tableau)\Overview of Demographics_dashboard.png" width=1000>
    <figcaption style="font-size: 16px;"><b> Figure 1. Static dashboard illustrating demographics of participants</b></figcaption>
</figure>


<figure>
    <img src="EDA Images (Tableau)\Risk Factors and Behavioural Patterns_dashboard.png" width=1000>
    <figcaption style="font-size: 16px;"><b> Figure 2.  Static dashboard illustrating obesity risk factors and behavioural patterns of participants</b></figcaption>
</figure>


<figure>
    <img src="EDA Images (Tableau)\Advanced_dashboard.png" width=1000>
    <figcaption style="font-size: 16px;"><b> Figure 3. Advanced Analytics into Behavioural and Demographic patterns of Participants</b></figcaption>
</figure>

---

## Tools & Techniques
- **Language:** Python  
- **Libraries:** `PySpark`, `matplotlib`, `seaborn`  
- **Techniques:** EDA, Feature Engineering, Classification Models, Hyperparameter Tuning, Confusion Matrix Analysis  

---

## Results (See main notebook for Results)
### Overview of Results


The results of our experiments show that all our models exceeded the baseline F1 after hyperparameter tuning with Random Forest seeing the highest performance increase and logistic regression emerging the highest performing model (f1: 0.947) as shown in Table 2.

#### Table 2. F1 Score after Hyperparameter Tuning

| Model               | F1 before Tuning | F1 after Tuning | % Increase  |
|--------------------|-----------------|----------------|------------|
| Decision Tree       | 0.831           | 0.918          | +10.4%     |
| Logistic Regression | 0.949           | 0.947          | -0.21%     |
| Random Forest       | 0.819           | 0.941          | +14.9%     |

#### Table 3. Evaluation Metrics on Test Set

| Model               | F1     | Accuracy |
|--------------------|--------|---------|
| Decision Tree       | 0.904  | 0.904   |
| Logistic Regression | 0.944  | 0.944   |
| Random Forest       | 0.939  | 0.939   |

### Confusion Matrix Analysis
The confusion matrix analysis shows that all models struggled to categorise individuals with **overweight levels I and II**.  

- For **overweight level I**, the decision tree correctly classified 61 and misclassified 23, followed by random forest with 68 accurate and 16 incorrect classifications.  
- Overall, while the other models struggled with the two categories, **logistic regression** handled it better, classifying 75 correctly and 9 incorrectly as shown below.


  <figure>
    <img src="results\confusion_matrix_log_reg.png" width=400>
    <figcaption style="font-size: 16px;"><b> Figure 4. Confusion Matrix Logistic Regression</b></figcaption>
  </figure>

  <figure>
    <img src="results\confusion_matrix_dec_tree.png" width=400>
    <figcaption style="font-size: 16px;"><b> Figure 5. Confusion Matrix Decision Tree</b></figcaption>
  </figure>

    <figure>
        <img src="results\confusion_matrix_random_forest.png" width=400>
        <figcaption style="font-size: 16px;"><b> Figure 6. Confusion Matrix Random Forest</b></figcaption>
    </figure>

---

## Author
**Olabanji Olaniyan** – Data Scientist  
📫 [LinkedIn](https://www.linkedin.com/in/olabanji-olaniyan-59a6b0198/) | [Portfolio](https://banjiola.github.io/Olabanji-Olaniyan/)
