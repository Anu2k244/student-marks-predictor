from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Study hours and marks data
hours = [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]]
marks = [35, 40, 50, 55, 65, 70, 75, 85, 90, 95]

X_train, X_test, y_train, y_test = train_test_split(hours, marks, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model Accuracy:", model.score(X_test, y_test))

study_hours = float(input("Enter study hours: "))
predicted_marks = model.predict([[study_hours]])
print("Predicted Marks:", predicted_marks[0])
