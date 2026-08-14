from flask import Flask, render_template, request, jsonify


def create_app():

    app = Flask(__name__)

    from app.api.routes import api

    app.register_blueprint(api, url_prefix="/api")

    @app.route("/")
    def home():
        return render_template("index.html")

    @app.route("/predict", methods=["POST"])
    def predict_route():

        from src.prediction.prediction import predict

        data = request.get_json()

        prediction = predict(data)

        return jsonify({
    "predicted_solar_generation": round(prediction, 2)
})

    return app