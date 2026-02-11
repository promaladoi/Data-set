import pandas as pd
import numpy as np

# Параметрлер
start_date = "2024-01-01"
end_date = "2024-12-31"
output_path = r"d:\Data set\orders_dataset.csv"

# Күндер диапазоны
dates = pd.date_range(start=start_date, end=end_date, freq="D")
n = len(dates)

np.random.seed(42)  # нәтижені қайталай алу үшін

day_of_week = dates.day_name().str[:3]  # Mon, Tue, ...

# Негізгі паттерндер: демалыс күндері аздап өзгеше, промо күндерде жоғары
is_weekend = dates.weekday >= 5

# Промо күндерді кездейсоқ таңдаймыз
is_promo = np.random.binomial(1, 0.2, size=n)  # 20% күн – промо

# Кірушілер саны
base_visitors = np.where(
    is_weekend,
    np.random.randint(2500, 4000, size=n),
    np.random.randint(2000, 3500, size=n),
)

# Промо күндері кірушілерді көтереміз
visitors = base_visitors + is_promo * np.random.randint(500, 1500, size=n)

# Конверсия коэффициенті
base_conv = np.where(is_weekend, 0.035, 0.04)
noise_conv = np.random.normal(0, 0.003, size=n)
conversion_rate = np.clip(base_conv + noise_conv + is_promo * 0.005, 0.01, 0.08)

# Тапсырыс саны
orders = (visitors * conversion_rate).round().astype(int)

# Орташа чек
avg_order_value = np.random.randint(7000, 10000, size=n)

# Түсім
revenue = orders * avg_order_value

# Жарнама шығыны
marketing_spend = (
    is_promo * np.random.randint(80000, 150000, size=n)
    + (1 - is_promo) * np.random.randint(30000, 70000, size=n)
)

# Мобиль үлесі
device_mobile_share = np.clip(
    np.random.normal(0.65, 0.05, size=n) + is_promo * 0.02,
    0.4,
    0.9,
)

df = pd.DataFrame(
    {
        "date": dates.strftime("%Y-%m-%d"),
        "day_of_week": day_of_week,
        "orders": orders,
        "visitors": visitors,
        "conversion_rate": conversion_rate.round(4),
        "avg_order_value": avg_order_value,
        "revenue": revenue,
        "is_promo": is_promo,
        "marketing_spend": marketing_spend,
        "device_mobile_share": device_mobile_share.round(3),
    }
)

df.to_csv(output_path, index=False, encoding="utf-8-sig")
print(f"Saved to {output_path}")
