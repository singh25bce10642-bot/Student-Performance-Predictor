Overview

This project is a simple machine learning application that predicts a student’s final exam marks based on a combination of academic and lifestyle factors. The idea is inspired by a small coaching class scenario where teachers may want a rough estimate of student performance using past data such as study habits, attendance, and previous scores. The goal of this project is not to build a highly accurate system, but to understand how basic machine learning models can be applied to real-world-like problems.

Problem Statement

In many academic environments, it can be useful to estimate how a student might perform in upcoming exams. This project attempts to address that by analyzing a few key indicators like study time, attendance, sleep patterns, and previous exam performance, and then using these inputs to predict the final marks. It provides a simple way to explore how different factors may influence student outcomes.

Features Used

The model takes into account several input features, including the number of hours a student studies daily, their attendance percentage, their average sleep duration, and their marks in the previous exam. Based on these inputs, the model predicts the final exam score. These features were chosen based on general assumptions about what might affect academic performance.

Approach

The project follows a straightforward machine learning workflow. A small dataset was manually created to simulate student records. Basic checks were performed to ensure the data was usable. Relevant features were selected, and the dataset was split into training and testing portions. Feature scaling was applied to handle differences in value ranges. A Linear Regression model was then trained on the data. After training, the model’s performance was evaluated using the R² score. To better understand the results, several visualizations were created.

Visualizations

To support the analysis, the project includes a few simple graphs. These include a comparison between study hours and final marks to observe trends, a plot comparing actual and predicted scores to evaluate model accuracy, and a residual plot to understand the distribution of prediction errors. These visualizations help in interpreting how well the model is performing and whether the predictions are reasonable.

Sample Prediction

For example, if a student studies for around 5 hours daily, has an attendance of about 78%, sleeps for 7 hours on average, and scored 68 marks in the previous exam, the model can generate an estimated final exam score based on learned patterns from the dataset.

Tech Stack

This project is implemented using Python and relies on a few commonly used libraries such as pandas for data handling, matplotlib for visualization, and scikit-learn for building and evaluating the machine learning model.

Project Structure

The project consists of a main Python script containing the implementation and this README file for documentation. The structure is kept simple to focus more on understanding the workflow rather than managing complexity.

Limitations

There are several limitations to this project. The dataset used is very small and manually created, which means it does not fully represent real-world data. The model assumes linear relationships between variables, which may not always be accurate. Additionally, many important factors such as student motivation, exam difficulty, and external conditions are not considered.
