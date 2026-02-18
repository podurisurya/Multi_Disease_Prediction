from flask_pymongo import PyMongo
import os

mongo = PyMongo()

def init_db(app):
    # The MONGO_URI is now loaded from the app.config (via Config class in app.py)
    if not app.config.get("MONGO_URI"):
        # Fallback if not set via environment or Config class
        app.config["MONGO_URI"] = "mongodb+srv://suryadb:<Password>@cluster0.6dkwocd.mongodb.net/health_db?appName=Cluster0"
    mongo.init_app(app)
