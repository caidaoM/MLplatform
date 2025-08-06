from flask import Flask
from .predict import apipredict
from .preprocessing import apipreprocess
from .train import apitrain
app = Flask(__name__)

app.register_blueprint(apipredict.apipd)
app.register_blueprint(apitrain.apitr)
app.register_blueprint(apipreprocess.apipp)