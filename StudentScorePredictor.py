import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score


# this dataset is like records from a small coaching batch
coaching_batch_data = {
    'hours_studied_daily': [1,2,3,4,5,6,7,8,2,3,6,7],
    'attendance_rate': [50,60,65,70,75,80,85,90,55,68,78,88],
    'avg_sleep': [6,7,5,6,7,8,6,7,5,6,7,8],
    'last_exam_marks': [40,50,55,60,65,70,75,85,45,58,72,80],
    'final_exam_marks': [35,45,50,60,65,75,80,90,40,52,78,85]
}

batch_df = pd.DataFrame(coaching_batch_data)


# quick sanity check (i noticed sometimes values can go out of range)
if batch_df.isnull().sum().sum() > 0:
    print("Some values are missing, filling with average")
    batch_df = batch_df.fillna(batch_df.mean())


# i want to see if anything looks weird
print("\nBasic info:\n")
print(batch_df.describe())


# selecting columns that actually matter (based on assumption)
features_used = ['hours_studied_daily', 'attendance_rate', 'avg_sleep', 'last_exam_marks']
target_output = 'final_exam_marks'

X_data = batch_df[features_used]
y_data = batch_df[target_output]


# splitting data (not too big dataset so keeping most for training)
train_X, test_X, train_y, test_y = train_test_split(X_data, y_data, test_size=0.25)


# scaling because marks and attendance are on different scales
scaler_used = StandardScaler()
train_X = scaler_used.fit_transform(train_X)
test_X = scaler_used.transform(test_X)


# using linear regression (kept simple for now, might try tree later)
marks_predictor = LinearRegression()
marks_predictor.fit(train_X, train_y)


# predictions
predicted_marks = marks_predictor.predict(test_X)


# checking accuracy roughly
print("\nModel check:")
print("R2 score:", r2_score(test_y, predicted_marks))


# ---- visualization part ----

# i was curious if study hours alone show a trend
plt.figure()
plt.scatter(batch_df['hours_studied_daily'], batch_df['final_exam_marks'])
plt.xlabel("Daily Study Time")
plt.ylabel("Final Marks")
plt.title("Do more hours actually help?")
plt.show()


# comparing predicted vs actual (should be close ideally)
plt.figure()
plt.scatter(test_y, predicted_marks)
plt.xlabel("Actual marks")
plt.ylabel("Predicted marks")
plt.title("Model performance check")
plt.show()


# checking errors manually (just to see pattern)
error_values = test_y - predicted_marks

plt.figure()
plt.scatter(predicted_marks, error_values)
plt.xlabel("Predicted")
plt.ylabel("Error")
plt.title("Error spread (not perfectly zero, which is expected)")
plt.show()


# testing with a random student profile
# assuming: medium study, decent attendance, average past marks
sample_student = [[5, 78, 7, 68]]

try:
    sample_scaled = scaler_used.transform(sample_student)
    output = marks_predictor.predict(sample_scaled)
    print("\nPredicted final marks:", output[0])
except Exception as e:
    print("Something went wrong while predicting:", e)