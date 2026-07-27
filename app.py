import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# Student dataset
data = {
    "study_hours": [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5,
                    5, 5.5, 6, 6.5, 7, 7.5, 8, 9],
    "result": [0, 0, 0, 0, 0, 0, 0, 0,
               1, 1, 1, 1, 1, 1, 1, 1]
}


# Convert the data into a DataFrame
df = pd.DataFrame(data)

print("Student Dataset:")
print(df)


# X contains the feature
X = df[["study_hours"]]

# y contains the target
y = df["result"]


# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)
# Create the machine learning model
model = LogisticRegression()


# Train the model
model.fit(X_train, y_train)


# Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")


# Take input from the user
try:
    hours = float(input("\nEnter student's study hours: "))

    if hours < 0 or hours > 24:
        print("Please enter study hours between 0 and 24.")

    else:
        new_student = pd.DataFrame({
            "study_hours": [hours]
        })

        prediction = model.predict(new_student)[0]
        probability = model.predict_proba(new_student)[0]

        if prediction == 1:
            print("Prediction: PASS")
            print(f"Pass probability: {probability[1] * 100:.2f}%")
        else:
            print("Prediction: FAIL")
            print(f"Fail probability: {probability[0] * 100:.2f}%")

except ValueError:
    print("Please enter a valid number.")