"""
Configuration Template for Resume Screening System
Copy this file to config.py and update with your actual values
"""

# Database Configuration
DATABASE_CONFIG = {
    'type': 'sqlite',  # or 'postgresql', 'mysql'
    'host': 'localhost',
    'port': 5432,
    'database': 'resume_screening',
    'username': 'your_username',
    'password': 'your_password'
}

# API Keys (if using external services)
API_KEYS = {
    'openai': 'your_openai_api_key',
    'google_cloud': 'your_google_cloud_api_key',
    'azure': 'your_azure_api_key'
}

# Email Configuration (for notifications)
EMAIL_CONFIG = {
    'smtp_server': 'smtp.gmail.com',
    'smtp_port': 587,
    'username': 'your_email@gmail.com',
    'password': 'your_app_password',
    'from_address': 'noreply@yourcompany.com'
}

# Security Settings
SECRET_KEY = 'your_secret_key_here'
JWT_SECRET_KEY = 'your_jwt_secret_key_here'

# File Upload Settings
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'doc'}

# Logging Configuration
LOG_LEVEL = 'INFO'
LOG_FILE = 'logs/app.log'

# External Services
ENABLE_EXTERNAL_APIS = False
ENABLE_EMAIL_NOTIFICATIONS = False

# Rate Limiting
RATE_LIMIT_PER_MINUTE = 10

# Session Configuration
SESSION_TIMEOUT = 3600  # 1 hour

# Development/Production
DEBUG = False
ENVIRONMENT = 'development'  # 'development', 'production', 'testing'
