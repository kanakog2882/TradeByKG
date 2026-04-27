"""Application configuration values."""

import os


class Config:
    APP_NAME = "Trading Decision Engine"
    ENV = os.getenv("FLASK_ENV", "development")
    DEBUG = ENV == "development"
