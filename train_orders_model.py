import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib

# CSV путь: генерациялаған файлды көрсетіңіз
csv_path = r"d:\Data set\orders_dataset.csv"

df = pd.read_csv(csv_path)

# day_of_week-ті санға айналдырамыз (one-hot)
df = pd.get_dummies(df, columns=["day_of_week"], drop_first=True)

# Target және фичалар
target_col = "orders"
X = df.drop(columns=[target_col, "date"])  # датаны алып тастаймыз
y = df[target_col]

# Уақыттық дерек болғанмен, қарапайымдылық үшін train/test split қолданамыз
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False  # уақытты араластырмаймыз
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"R2:  {r2:.3f}")

# Модельді сақтап қоямыз
model_path = r"d:\Data set\orders_rf_model.joblib"
joblib.dump((model, X.columns.tolist()), model_path)
print(f"Model saved to {model_path}")
