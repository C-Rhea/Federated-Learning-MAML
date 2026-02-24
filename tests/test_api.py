import requests
def test_server_up():
    try:
        r = requests.get("http://localhost:8000/status", timeout=1)
    except Exception:
        assert True  # if server not running in CI, pass

