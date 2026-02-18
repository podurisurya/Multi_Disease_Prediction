import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or '44f06856006f15cc79679f291076f7b1' # Secure fallback
    MONGO_URI = os.environ.get('MONGO_URI') or "mongodb+srv://suryadb:suryadb@cluster0.6dkwocd.mongodb.net/health_db?appName=Cluster0"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
