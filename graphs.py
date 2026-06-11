import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("mental_health.csv")

# Risk Distribution

sns.countplot(x="Risk", data=df)

plt.title("Mental Health Risk Distribution")

plt.savefig("risk_distribution.png")

plt.show()
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("mental_health.csv")

numeric_df = df.drop("Risk", axis=1)

sns.heatmap(
    numeric_df.corr(),
    annot=True
)

plt.title("Feature Correlation Heatmap")

plt.savefig("correlation_heatmap.png")

plt.show()