from flask_pymongo import PyMongo
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from bson.objectid import ObjectId
import pymongo

class User(UserMixin):
    def __init__(self, user_data):
        self.id = str(user_data.get('_id'))
        self.username = user_data.get('username')
        self.email = user_data.get('email')
        self.password_hash = user_data.get('password_hash')
        self.role = user_data.get('role', 'Patient')

    @staticmethod
    def get_by_id(mongo, user_id):
        try:
            user_data = mongo.db.users.find_one({"_id": ObjectId(user_id)})
            return User(user_data) if user_data else None
        except (pymongo.errors.PyMongoError, Exception) as e:
            print(f"Database error in get_by_id: {e}")
            return None

    @staticmethod
    def get_by_email(mongo, email):
        try:
            user_data = mongo.db.users.find_one({"email": email})
            return User(user_data) if user_data else None
        except (pymongo.errors.PyMongoError, Exception) as e:
            print(f"Database error in get_by_email: {e}")
            return None
    
    @staticmethod
    def get_by_username(mongo, username):
        try:
            user_data = mongo.db.users.find_one({"username": username})
            return User(user_data) if user_data else None
        except (pymongo.errors.PyMongoError, Exception) as e:
            print(f"Database error in get_by_username: {e}")
            return None

    @staticmethod
    def create_user(mongo, username, email, password, role='Patient'):
        try:
            password_hash = generate_password_hash(password)
            mongo.db.users.insert_one({
                "username": username,
                "email": email,
                "password_hash": password_hash,
                "role": role
            })
            return True
        except (pymongo.errors.PyMongoError, Exception) as e:
            print(f"Database error in create_user: {e}")
            return False
    
    def check_password(self, password):
        if not self.password_hash:
            return False
        return check_password_hash(self.password_hash, password)
