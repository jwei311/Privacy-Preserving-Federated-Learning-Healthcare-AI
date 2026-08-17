from backend import app
import os


if __name__ == "__main__":
    host = os.getenv("CENTRAL_BACKEND_HOST", "0.0.0.0")
    port = int(os.getenv("CENTRAL_BACKEND_PORT", "5000"))

    app.run(
        host=host,
        port=port,
        debug=False,
        use_reloader=False,
    )