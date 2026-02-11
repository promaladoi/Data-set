import pandas as pd
import joblib
from datetime import timedelta

model_path = r"d:\Data set\orders_rf_model.joblib"
csv_path = r"d:\Data set\orders_dataset.csv"

(model, feature_cols) = joblib.load(model_path)
df = pd.read_csv(csv_path)

df["date"] = pd.to_datetime(df["date"])

last_date = df["date"].iloc[-1]
next_date = last_date + timedelta(days=1)
day_name = next_date.day_name()[:3]  # Mon, Tue, ...

# Соңғы күннің кейбір фичаларын база ретінде аламыз
last_row = df.iloc[-1].copy()

# Мысалы, сайтыңызға келесі күні сәл көбірек адам келеді деп болжап көрейік
visitors = int(last_row["visitors"] * 1.05)
is_promo = 0  # промо жоқ деп алайық
marketing_spend = int(last_row["marketing_spend"] * 1.02)

# device_mobile_share және avg_order_value-ны шамамен соңғы күнге ұқсас қыламыз
avg_order_value = last_row["avg_order_value"]
device_mobile_share = last_row["device_mobile_share"]
conversion_rate = last_row["conversion_rate"]

base = {
    "visitors": visitors,
    "conversion_rate": conversion_rate,
    "avg_order_value": avg_order_value,
    "revenue": 0,  # модельге керек емес болса да, баған бар болса – нөл қоямыз
    "is_promo": is_promo,
    "marketing_spend": marketing_spend,
    "device_mobile_share": device_mobile_share,
}

row = pd.DataFrame([base])

# Бар day_of_week бағандарын (one-hot) қосу
for col in feature_cols:
    if col.startswith("day_of_week_"):
        row[col] = 0

col_name = f"day_of_week_{day_name}"
if col_name in row.columns:
    row[col_name] = 1

# Фичаларды модель күткендей реттілікпен орналастырамыз
row = row.reindex(columns=feature_cols, fill_value=0)

pred_orders = model.predict(row)[0]
print(f"Келесі күн ({next_date.date()}) болжамды тапсырыс саны: {pred_orders:.1f}")
