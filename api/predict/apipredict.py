from flask import request, jsonify, Blueprint
from .selectmodellist import SelectModelList
import logger
from .datadeal import Deal
from .filepredictor import FilePredictor
from .dbdatapredict import ApiPredict
from api.train.getalgfile import readAlgFile
from .querypredictparams import ModelParams
from .recordquery import RecordQuery
from .common import dealJson

log = logger.Logger("debug", use_console=False)
apipd = Blueprint('predict', __name__)


@apipd.route("/api/queryModelList", methods=["GET", "POST"])
def queryModelList():
    ress = SelectModelList().selectModel()
    RecordQuery().save_record(request.remote_addr, 'queryModelList', **{})
    return ress


# API查询接口:预测参数查询

@apipd.route("/api/query", methods=["GET", "POST"])
def query():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        jdata = request.json
        RecordQuery().save_record(request.remote_addr, 'query', **jdata)
        if jdata:
            result = ModelParams().getparams(**jdata)
            return result
        else:
            # log.warining("查询失败")
            algParameters = {"algParameters": ""}
            dataType = {"dataType": ""}
            dealInfo = {"dealInfo": {"code": "000018", "info": "请求参数为空！"}}
            state = {"state": "faild"}
            return dict(
                list(algParameters.items()) + list(dataType.items()) + list(dealInfo.items()) + list(state.items()))
    except Exception as e:
        algParameters = {"algParameters": ""}
        dataType = {"dataType": ""}
        dealInfo = {"dealInfo": {"code": "000018", "info": "请求参数不合法！"}}
        state = {"state": "faild"}
        return dict(list(algParameters.items()) + list(dataType.items()) + list(dealInfo.items()) + list(state.items()))


@apipd.route("/api/predict", methods=["GET", "POST"])
def predict():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        jdata = request.json
        RecordQuery().save_record(request.remote_addr, 'predict', **jdata)
        if "params" in jdata:
            result = Deal().Ismodel(**jdata)
            if result:
                return result
        if jdata and "fileName" in jdata:
            result = FilePredictor().file_predict(**jdata)
            return result
        elif jdata:
            result = ApiPredict().dbpredict(**jdata)
            return result
        else:
            # log.warining("预测失败")
            tableName = {"tableName": ""}
            dealInfo = {"dealInfo": {"code": "000018", "info": "请求参数为空！"}}
            state = {"state": "faild"}
            return dict(list(tableName.items()) + list(dealInfo.items()) + list(state.items()))
    except Exception as e:
        tableName = {"tableName": ""}
        dealInfo = {"dealInfo": {"code": "000018", "info": "请求参数不合法！"}}
        state = {"state": "faild"}
        return dict(list(tableName.items()) + list(dealInfo.items()) + list(state.items()))


@apipd.route("/api/queryrecords", methods=["GET", "POST"])
def queryrecords():
    reMess = RecordQuery().read_record()
    return jsonify(reMess)

