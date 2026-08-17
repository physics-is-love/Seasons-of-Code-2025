import requests
headers = {
  'Accept': 'application/json'
}

r = requests.get('https://api.india.delta.exchange/v2/history/candles', params={
  'resolution': '5m',  'symbol': 'MARK:C-BTC-98400-150525',  'start': '1746835200',  'end': '1747094340'
}, headers = headers)

print (r.json())