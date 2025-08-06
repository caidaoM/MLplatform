import base64
import os
import traceback
from Crypto.Cipher import AES
import logger
import json
from .common import Evaluator
import pandas as pd
from api.train.models import getdbinfo, decryption

from sqlserver.sqlserver import SQL
"""
@author:liutianqi
@time: 2020/06/29
"""
log = logger.Logger("debug", use_console=True)
class Deal:
    def __init__(self):
        """
        """
    #获取模型并解析预测
    def Ismodel(self, **data):
        try:
            json_data=Api_info()
            if json_data:
                self.model_SQL=SQL(**json_data["modelDBInfo"])
            else:
                return dealJson(stateflag="failed", errorcode="00006", errorinfo="未获取到模型数据源")
            if "Id" in data.keys():
                model = self.model_SQL.api_read_model(Id=data["Id"])
                if not Is_Id(model):
                    return dealJson(stateflag="failed", errorcode="00009", errorinfo="未获取到模型")
                return self.Hasparms(model=model, data=data)
        except Exception as e:
            traceback.print_exc()
            log.error("请检查输入数据与模型: {e}".format(e=e))
            return dealJson(stateflag="failed", errorcode="000017", errorinfo="请检查输入数据与模型")

    #带参数预测
    def Hasparms(self,model,data):
        """
        :param model：模型源
        :param data：传入字段
        :return:状态信息
        """
        model_deal=Evaluator(model) #模型对象赋值给model_deal
        model_params = model_deal.get_params() #读取模型中所存储参数
        if model_params.__len__() > 0:
            if "k" in model_params and model_params.__len__()==1: #单变量时间序列预测
                if "k" in data["params"] and data["params"]["k"]:
                    predict_param={"k":int(data["params"]["k"])}
                    self.predict = model_deal.predict(params=predict_param)
                    if not self.predict.empty:
                        return dealJson(predict=self.predict['predictionResult'])
                    else:
                        return dealJson(stateflag="failed", errorcode="000014",errorinfo="请检查输入参数与模型")
                else:
                    return dealJson(stateflag="failed", errorcode="000014", errorinfo="请检查输入参数与模型")
            elif model_params.__len__()>=1: #多变量时间序列预测
                normal_model_params = []
                for str_model_param in model_params:
                    normal_model_params.append(Normalized(str_model_param))
                result_dict = {}
                for param_key in model_params:
                    for input_param in data["params"]:
                        if Normalized(param_key) == Normalized(input_param):
                            if "k" in data["params"][input_param] and data["params"][input_param]["k"]:
                                data["params"][input_param]["k"] = int(data["params"][input_param]["k"])
                                self.predict = model_deal.predict(params=data["params"][input_param], time_field=param_key)
                                if not self.predict.empty:
                                    result_dict[input_param] = list(self.predict[param_key])
                                else:
                                    self.predict = pd.DataFrame()
                                    result_dict[input_param] = list(self.predict)
                            else:
                                self.predict = pd.DataFrame()
                                result_dict[input_param] = list(self.predict)
                        elif Normalized(input_param) not in normal_model_params:
                            self.predict = pd.DataFrame()
                            result_dict[input_param] = list(self.predict)
                return mul_result(resultdict=result_dict)
            else:
                return None
        else:
            return None
#接受参数解析
def Receive(data):
    try:
        if "dbInfo" in data.keys():
            decrypted_text=decryption(data["dbInfo"]["passWord"],"0933910847463829")
            data["dbInfo"]["passWord"] = decrypted_text
            return data
        else:
            return {}
    except Exception as e:
        traceback.print_exc()
        log.error("未获取到模型数据源: {e}".format(e=e))
        return {}
#检查Id信息
def Is_Id(model):
    # 判断模型是否存在
    if model:
        if isinstance(model, str):
            log.error("未获取到模型")
            return False
        return True
    else:
        log.error("未获取到模型")
        return False
#ApiInfo文件获取参数并解码
def Api_info():
    """
    """
    json_data={}
    modelDBInfo={}

    try:
        db_info=getdbinfo()
        modelDBInfo["passWord"]=db_info['passWord']
        modelDBInfo["dbType"] = db_info['dbType']
        modelDBInfo["userName"] = db_info['userName']
        modelDBInfo["host"] = db_info['host']
        modelDBInfo["port"] = db_info['port']
        modelDBInfo["dataBaseName"] = db_info['dataBaseName']
        json_data["modelDBInfo"] = modelDBInfo
        decrypted_text = decryption(json_data["modelDBInfo"]["passWord"], "0933910847463829")
        json_data["modelDBInfo"]["passWord"] = decrypted_text
        return json_data
    except Exception as e:
        traceback.print_exc()
        log.error("请检查API配置文件: {e}".format(e=e))
        return {}

#归一化处理
def Normalized(str):
    """
    params:str:待转换的字符串
    """
    num = len(str)
    str2 = list(str)
    for i in range(num):
        if str[i].isalpha():
            str2[i] = str[i].lower()
    str2 = ''.join(str2)
    return str2

#多变量arima预测结果
def mul_result(resultdict):
    """
    params:resultdic:待转换的字符串
    """
    succ_info_a = "预测成功！"
    failed_info_b = "预测失败，请检查上述字段参数信息！"
    s_fields = [] #存储预测成功字段
    f_fields = [] #存储预测失败字段
    for predcit_result in resultdict.keys():
        if resultdict[predcit_result]:
            s_fields.append(predcit_result)
        else:
            f_fields.append(predcit_result)
    if s_fields and not f_fields: #全部预测成功
        return dealJson(predict_dict=resultdict)
    elif not s_fields and f_fields: #全部预测失败
        return dealJson(stateflag="failed", errorcode="000014",
                        errorinfo="请检查输入参数与模型")
    else: #部分预测成功
        s_fields = "[" + ",".join(s_fields) + "]" + succ_info_a
        f_fields = "[" + ",".join(f_fields) + "]" + failed_info_b
        result_info = s_fields + f_fields
        return dealJson(errorinfo=result_info, predict_dict=resultdict)
   # 反回状态信息
def dealJson(stateflag="succ", errorcode="00000", errorinfo="成功！", filename=None,tablename=None,predict=pd.Series([]),predict_dict=None, algParam=None,algList=None,id=None):
        """
        返回状态信息
        :param stateflag:状态成功与否
        :param errorcode:错误代号
        :param errorinfo:错误信息
        :param tablename:存放预测结果的表名
        :param algParam:算法参数
        :param algList:算法列表
        :return: 信息
        """
        state = {"state": stateflag}
        dealInfo = {"dealInfo": {"code": errorcode, "info": errorinfo}}
        fileName = {"filename": filename}
        tableName = {"tableName": tablename}
        if id is not None:
            id = {"id": id}
            return dict(list(state.items()) + list(dealInfo.items()) + list(id.items()))
        if algList is not None:
            algListInfo = {"algList": algList}
            return dict(list(state.items()) + list(dealInfo.items()) + list(algListInfo.items()))
        if algParam is not None:
            return dict(list(state.items()) + list(dealInfo.items()) + list(algParam.items()))
        if predict_dict is not None:
            predictionResult = {"predictionResult": predict_dict}
            return dict(list(state.items()) + list(dealInfo.items()) + list(predictionResult.items()))
        elif predict.size>0:
            predictionResult={"predictionResult":list(predict.values)}
            return dict(list(state.items()) + list(dealInfo.items())+ list(predictionResult.items()))
        else:
            if tablename:
                return dict(list(tableName.items()) + list(state.items()) + list(dealInfo.items()))
            elif filename:
                return dict(list(fileName.items()) + list(state.items()) + list(dealInfo.items()))
            else:
                return dict(list(state.items()) + list(dealInfo.items()))
