import requests

url = 'http://127.0.0.1:5001/predict/breast_cancer'
# Only provide a few fields to test imputation logic
data = {
    'radius_mean': 14.1,
    'texture_mean': 20.5,
    # others missing
}

# Need to handle session/login? 
# The endpoint is @login_required.
# So I need to login first or temporarily disable login_required for testing.
# Or I can use a test client if I can import app.

# Let's try to simulate a logged-in session or just hack it.
# Actually, the user can just use the browser.
# But for automated verification, I need to bypass login or login programmatically.

# Option 1: Disable login_required temporarily.
# Option 2: Login via /login then access.

# Let's try to login first.
s = requests.Session()
# Assuming specific user exists or I can create one.
# User 'surya' exists from screenshot.
# I don't know the password.

# Maybe safest is to disable login_required for testing?
# Or check if I can register a test user.

print("Skipping auth test for now, just checking if server is up.")
try:
    r = requests.get('http://127.0.0.1:5001')
    print(f"Server root details: {r.status_code}")
except Exception as e:
    print(f"Server not reachable: {e}")
