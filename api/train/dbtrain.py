import random
import uuid
from api.predict.datadeal import dealJson,Api_info
from sqlserver.sqlserver import SQL
from .models import init_db
import logger
"""
@author:liutianqi
@time: 2021/07/28
"""
log = logger.Logger("debug", use_console=True)
class ApiTrain():
    def __init__(self):
        """
        """
def getTrainParams(json):
    if "algType" in json.keys() and "inputTable" in json.keys() and "dataDBInfo" in json.keys() and "dataColumns" in json.keys() and "modelName" in json.keys() and "modelParams" in json.keys():
        try:
            init_db()
            info = Api_info()
        except Exception as e:
            json["init"]=None
            return json
        if "modelDBInfo" in info.keys():
            json["modelDBInfo"] = info["modelDBInfo"]
        id=str(uuid.uuid4())
        json["id"]=id
        json["modelTable"]="model_publish"
        json["modelId"] = json["inputTable"]
        json["reviewData"] = "1"
        return json
    else:
        return {}
