import requests

url = "http://127.0.0.1:8001"
response = requests.get(url, timeout=10)
print("GET:", response.status_code, response.json())

data = {
    "age": 37,
    "workclass": "Private",
    "fnlgt": 178356,
    "education": "HS-grad",
    "education-num": 10,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

response = requests.post(url + "/data/", json=data, timeout=10)
print("POST:", response.status_code, response.json())
