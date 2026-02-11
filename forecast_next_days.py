import pandas as pd
import numpy as np
import joblib
from datetime import timedelta
import matplotlib.pyplot as plt

model_path = r"d:\Data set\orders_rf_model.joblib"
csv_path = r"d:\Data set\orders_dataset.csv"
days_ahead = 30  # қанша күн алға болжау керек

(model, feature_cols) = joblib.load(model_path)
df = pd.read_csv(csv_path)
df["date"] = pd.to_datetime(df["date"])

history_df = df.copy()

for _ in range(days_ahead):
    last_date = df["date"].iloc[-1]
    next_date = last_date + timedelta(days=1)
    day_name = next_date.day_name()[:3]

    last_row = df.iloc[-1].copy()

    visitors = int(last_row["visitors"] * np.random.uniform(0.98, 1.08))
    is_promo = np.random.binomial(1, 0.2)
    marketing_spend = int(last_row["marketing_spend"] * (1 + 0.3 * is_promo))

    avg_order_value = last_row["avg_order_value"]
    device_mobile_share = last_row["device_mobile_share"]
    conversion_rate = last_row["conversion_rate"]

    base = {
        "visitors": visitors,
        "conversion_rate": conversion_rate,
        "avg_order_value": avg_order_value,
        "revenue": 0,
        "is_promo": is_promo,
        "marketing_spend": marketing_spend,
        "device_mobile_share": device_mobile_share,
    }

    row = pd.DataFrame([base])

    for col in feature_cols:
        if col.startswith("day_of_week_"):
            row[col] = 0

    col_name = f"day_of_week_{day_name}"
    if col_name in row.columns:
        row[col_name] = 1

    row = row.reindex(columns=feature_cols, fill_value=0)

    pred_orders = model.predict(row)[0]
    pred_orders = max(0, int(round(pred_orders)))

    new_row = {
        "date": next_date,
        "day_of_week": day_name,
        "orders": pred_orders,
        "visitors": visitors,
        "conversion_rate": conversion_rate,
        "avg_order_value": avg_order_value,
        "revenue": pred_orders * avg_order_value,
        "is_promo": is_promo,
        "marketing_spend": marketing_spend,
        "device_mobile_share": device_mobile_share,
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

forecast_df = df[df["date"] > history_df["date"].max()].copy()

print(forecast_df[["date", "orders"]].head())
print("...")
print(forecast_df[["date", "orders"]].tail())

plt.figure(figsize=(12, 5))
plt.plot(history_df["date"], history_df["orders"], label="Тарихи", color="blue")
plt.plot(forecast_df["date"], forecast_df["orders"], label="Болжам", color="orange")
plt.xlabel("Күн")
plt.ylabel("Тапсырыс саны")
plt.title(f"{days_ahead} күн алға тапсырыс болжау")
plt.legend()
plt.tight_layout()
plt.show()

