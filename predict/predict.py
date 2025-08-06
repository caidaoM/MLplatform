"""
@Author  : yangchch
@Time    : 2020/11/10 10:21
"""

import base64
import copy
import traceback
from Crypto.Cipher import AES
import logger
from api.predict.common import Evaluator
from api.predict.datadeal import Deal, Api_info,Is_Id, Receive
from api.predict.dbdatapredict import ApiPredict
from sqlserver.sqlserver import SQL
import pandas as pd
log = logger.Logger("debug", use_console=True)


class PKLUniversalPredict(ApiPredict):

    def __init__(self):
        self.TABLE_MODEL_INFO = 'model_info'

    def predict(self, **data):
             try:
                json_data = data
                self.id = data["id"]
                if "modelId" in json_data.keys():
                    json_data["Id"]=json_data["modelId"]
                if "params" in json_data.keys() and "k" in json_data["params"]:
                    result = Deal().Ismodel(**json_data)
                    if result:
                        return self._dealJson(predict=list(result["predictionResult"]))
                if "modelDBInfo" in json_data:
                    self.model_SQL = SQL(**json_data["modelDBInfo"])
                else:
                    return self._dealJson(stateflag="failed", errorcode="00006", errorinfo="未获取到模型数据源")
                if "Id" in json_data.keys():
                    model = self.model_SQL.api_read_model(Id=json_data["Id"])
                else:
                    return self._dealJson(stateflag="failed", errorcode="00009", errorinfo="未获取到模型")
                if not Is_Id(model):
                    return self._dealJson(stateflag="failed", errorcode="00009", errorinfo="未获取到模型")
                if "dataDBInfo" in json_data:
                    self.table_SQL = SQL(**json_data["dataDBInfo"])
                else:
                    return self._dealJson(stateflag="failed", errorcode="000013", errorinfo="未获取到数据源")
                try:
                    if json_data["inputTable"]:
                        self.inputdata = self.table_SQL.read_data(table=json_data["inputTable"], reviewData="1")
                    else:
                        log.error("未获取到数据")
                        return self._dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")
                except:
                    traceback.format_exc()
                    log.error("未获取到数据", traceback.format_exc())
                    return self._dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")
                if not self.inputdata.empty:
                    self.predictdata = copy.deepcopy(self.inputdata)
                    inputfields = self.inputdata.columns
                else:
                    log.error("未获取到数据")
                    return self._dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")

                fields = Evaluator(model).get_fields()
                features = fields["features"]
                if features.size == 0:
                    features = self.model_SQL.getcmeansfields(Id=data["modelId"])
                if features.size > 0:
                    self.rs = self._checksize(input_fields=inputfields, features=features)
                else:
                    log.error("数据与模型不匹配")
                    return self._dealJson(stateflag="failed", errorcode="000010", errorinfo="数据与模型不匹配")
                if not self.rs:
                    log.error("数据与模型不匹配")
                    return self._dealJson(stateflag="failed", errorcode="000010", errorinfo="数据与模型不匹配")
                model_feathures = list()
                for i in inputfields:
                    for j in features:
                        if i.lower()==j.lower():
                            model_feathures.append(i)
                columns_dic = dict(zip(model_feathures,features))
                self.predictdata.rename(columns=columns_dic,inplace=True)
                return self._getResult(model=model, data=data, inputdata=self.inputdata, predictdata=self.predictdata)
             except Exception as e:
                traceback.print_exc()
                log.error("请检查输入数据与模型", traceback.format_exc())
                return self._dealJson(stateflag="failed", errorcode="000017", errorinfo="请检查输入数据与模型")

    def _getResult(self, model, data, inputdata, predictdata):
        """
        将预测结果写入表
        :param model：传入模型
        :param data：传入api获取数据
        :return:状态信息
        """
        # 得到预测结果,填入数据或参数
        predict = Evaluator(model).predict(features=predictdata)
        # 改变预测列字段名
        # predict.columns = ["predictionResult"]
        # 合并数据
        if not predict.empty:
            if 'predictionProba' in list(predict):
                inputdata["predictionResult"] = predict["predictionResult"]
                try:
                    inputdata.drop(['PREDICTIONPROBA'],axis=1,inplace=True)
                except:
                    log.error("输入字段无predictionProba")
                inputdata["predictionProba"] = predict["predictionProba"]
            elif predict.columns.size > 1:
                num = predict.columns.size
                for i in range(num):
                    inputdata["predictionResult" + str(i)] = predict["predictionResult" + str(i)]
            else:
                inputdata["predictionResult"] = predict["predictionResult"]
        else:
            return self._dealJson(stateflag="failed", errorcode="000012", errorinfo="请检查输入数据")
        # 新表命名

        tablename = data["inputTable"]
        # 在新表中插入预测数据
        result = self.table_SQL.writemany_predict_result(tablename, inputdata)#将结果写入表
        if "success" in result["status"]:
            return self._dealJson(tablename=tablename)
        else:
            return self._dealJson(stateflag="failed", errorcode="000011", errorinfo="插入数据库失败")

    def _dealJson(self, stateflag="succ", errorcode="00000", errorinfo="成功！", tablename="", predict=[]):
        """
        返回状态信息
        :param stateflag:状态成功与否
        :param errorcode:错误代号
        :param errorinfo:错误信息
        :param tablename:存放预测结果的表名
        :return: 信息
        """
        id = self.id
        status = stateflag if stateflag != "succ" else "success"
        predict = predict
        message = errorinfo

        if len(predict) > 0:
            return {"id": id, "status": status, "predict": predict, "message": message}
        else:
            return {"id": id, "status": status, "message": message}
