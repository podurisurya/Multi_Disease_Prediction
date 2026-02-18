from app import app, db
from models import User

print("Initializing MySQL Database tables...")
with app.app_context():
    try:
        db.create_all()
        print("SUCCESS: Tables created successfully in 'health_db'.")
    except Exception as e:
        print(f"FAILED: Could not create tables. Error: {e}")
