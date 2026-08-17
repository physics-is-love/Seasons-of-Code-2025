import requests
headers = {
  'Accept': 'application/json'
}

r = requests.get('https://api.india.delta.exchange/v2/history/candles', params={
  'resolution': '5m',  'symbol': 'C-BTC-50000-030125', 'start': '1735689600',  'end': '1735775999'
}, headers = headers)

print (r.json())