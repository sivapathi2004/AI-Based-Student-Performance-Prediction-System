from db import init_db
import app


if __name__ == "__main__":
    init_db()
    app.app.run(debug=True)
