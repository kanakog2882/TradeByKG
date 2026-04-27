"""Application entrypoint for the Trading Decision Engine."""

from flask import Flask

from app.routes import api_bp
from app.utils.logger import configure_logging


def create_app() -> Flask:
    """Application factory."""
    configure_logging()

    app = Flask(__name__)
    app.register_blueprint(api_bp)

    @app.get("/health")
    def health() -> tuple[dict[str, str], int]:
        return {"status": "ok"}, 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
