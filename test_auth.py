import unittest
from app import app, db, User

class AuthTestCase(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///:memory:'
        self.app = app.test_client()
        with app.app_context():
            db.create_all()

    def tearDown(self):
        with app.app_context():
            db.session.remove()
            db.drop_all()

    def register(self, username, email, password, role):
        return self.app.post('/signup', data=dict(
            username=username,
            email=email,
            password=password,
            role=role
        ), follow_redirects=True)

    def login(self, email, password):
        return self.app.post('/login', data=dict(
            email=email,
            password=password
        ), follow_redirects=True)

    def logout(self):
        return self.app.get('/logout', follow_redirects=True)

    def test_signup_login(self):
        # Signup
        response = self.register('patient1', 'patient1@test.com', 'password', 'Patient')
        self.assertIn(b'Your account has been created', response.data)
        self.assertIn(b'Log In', response.data) # Should be on login page

        # Login
        response = self.login('patient1@test.com', 'password')
        self.assertIn(b'Welcome, patient1!', response.data)
        self.assertIn(b'Patient Actions', response.data)

        # Logout
        response = self.logout()
        self.assertIn(b'Log In', response.data)

    def test_doctor_access(self):
        self.register('doctor1', 'doctor1@test.com', 'password', 'Doctor')
        response = self.login('doctor1@test.com', 'password')
        self.assertIn(b'Welcome, doctor1!', response.data)
        self.assertIn(b'Doctor Actions', response.data)

    def test_login_invalid(self):
        self.register('user1', 'user1@test.com', 'password', 'Patient')
        response = self.login('user1@test.com', 'wrongpassword')
        self.assertIn(b'Login Unsuccessful', response.data)

if __name__ == '__main__':
    unittest.main()
