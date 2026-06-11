import pandas as pd
import random

data = []

for i in range(500):

    sleep = random.randint(3, 10)
    exercise = random.randint(0, 3)
    social = random.randint(1, 10)
    overthinking = random.randint(1, 10)
    phone = random.randint(1, 10)

    score = (
        (10 - sleep)
        + overthinking
        + phone
        + (10 - social)
        + (3 - exercise)
    )

    if score >= 30:
        risk = "High"
    elif score >= 20:
        risk = "Medium"
    else:
        risk = "Low"

    data.append([
        sleep,
        exercise,
        social,
        overthinking,
        phone,
        risk
    ])

df = pd.DataFrame(
    data,
    columns=[
        "SleepHours",
        "ExerciseHours",
        "SocialInteraction",
        "OverthinkingLevel",
        "PhoneAddiction",
        "Risk"
    ]
)
df.to_csv("mental_health.csv", index=False)

print("Dataset Created Successfully")
print("Total Records:", len(df))
print(df.head())