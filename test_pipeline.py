import requests
import json

url = "http://127.0.0.1:8000/api/v1/agent/solve"
payload = {"query": "What should I do if a pod breaks with an ErrImagePull error state?"}

print("Firing enterprise orchestration test packet...")
response = requests.post(url, json=payload)

print(f"\nHTTP Status: {response.status_code}")
print(json.dumps(response.json(), indent=2))
