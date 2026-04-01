import requests
from datetime import datetime, timezone


def get_btc_monthly_high_low():
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": "BTCUSDT",
        "interval": "1d",
        "limit": 30,
    }

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    klines = response.json()

    if not klines:
        print("No data returned from Binance API.")
        return

    highest_price = None
    highest_date = None
    lowest_price = None
    lowest_date = None

    for kline in klines:
        open_time_ms = kline[0]
        high = float(kline[2])
        low = float(kline[3])
        date = datetime.fromtimestamp(open_time_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

        if highest_price is None or high > highest_price:
            highest_price = high
            highest_date = date

        if lowest_price is None or low < lowest_price:
            lowest_price = low
            lowest_date = date

    start_date = datetime.fromtimestamp(klines[0][0] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    end_date = datetime.fromtimestamp(klines[-1][0] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

    print(f"BTC/USDT Price Analysis (Past 30 Days)")
    print(f"Date range: {start_date} to {end_date}")
    print(f"Highest price: ${highest_price:,.2f} on {highest_date}")
    print(f"Lowest price:  ${lowest_price:,.2f} on {lowest_date}")


if __name__ == "__main__":
    get_btc_monthly_high_low()
