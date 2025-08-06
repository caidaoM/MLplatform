"""
api-数据预处理
"""
import json
import traceback
from copy import deepcopy
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler
import pandas as pd
from api.predict.datadeal import dealJson
from sqlserver.sqlserver import SQL
import numpy as np
from flask import Flask, Blueprint
import logger
log = logger.Logger("debug",use_console=True)

class dataSolve():
    def __init__(self):
        """
        """
def fillValue(json):
    if ("dataColumns" in json.keys() or "method" in json.keys()) and "dataDBInfo" in json.keys() and "inputTable" in json.keys() and "outputTable" in json.keys():
        try:
            data_SQL = SQL(**json["dataDBInfo"])
            try:
                data,types = data_SQL.read_data(table=json['inputTable'])
                types=dict(types)
            except Exception as e:
                traceback.print_exc()
                log.error('未获取到数据: {e}'.format(e=e))
                return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据！")
            if "method" in json.keys():
                if json["method"] == "ffill":
                    data.fillna(method="ffill", inplace=True)
                elif json["method"] == "bfill":
                    data.fillna(method="bfill", inplace=True)
            else:
                json_data=dict()
                json_data['dataColumns']={}
                for x in list(json['dataColumns'].keys()):
                    json_data['dataColumns'][x.upper()]=json['dataColumns'][x]
                data_cols=list(json_data['dataColumns'].keys())
                for field in data.columns:
                    if field.upper() in data_cols:
                        method = json_data["dataColumns"][field.upper()]
                        if method is not "" and method is not None:
                            if method == "min":
                                data.fillna({field:data[field].min()},inplace=True)
                                data[field].replace("", data[field].min(),inplace=True)
                            elif method == "max":
                                data.fillna({field: data[field].max()},inplace=True)
                                data[field].replace("", data[field].max(),inplace=True)
                            elif method == "mean":
                                data.fillna({field: data[field].mean()},inplace=True)
                                data[field].replace("", data[field].mean(),inplace=True)
                            elif method == "median":
                                data.fillna({field: data[field].median()},inplace=True)
                                data[field].replace("", data[field].median(),inplace=True)
                            else:
                                data.fillna({field: method},inplace=True)
                                data[field].replace("",method,inplace=True)
            for col in data.columns:
                if str(data[col].dtype) is not "object":
                    data[[col]] = data[[col]].astype(types[col])
            if data_SQL.createTable(newtable=json["outputTable"],oldtable=json["inputTable"]):
                result = data_SQL.writemany_predict_result(json["outputTable"], data)  # 将结果写入表
                if "success" in result["status"]:
                    return dealJson()
                else:
                    return dealJson(stateflag="failed", errorcode="000011", errorinfo="插入数据库失败！")
            else:
                return dealJson(stateflag="failed", errorcode="00007", errorinfo="创建表失败！")
        except Exception as e:
            traceback.print_exc()
            log.error('请检查填充值类型与字段类型是否一致: {e}'.format(e=e))
            return dealJson(stateflag="failed", errorcode="000024", errorinfo="请检查填充值类型与字段类型是否一致！")
    else:
        return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")

def standardzing(json):
    if "dataColumns" in json.keys() and "method" in json.keys() and "dataDBInfo" in json.keys() and "inputTable" in json.keys() and "outputTable" in json.keys():
        try:
            data_SQL = SQL(**json["dataDBInfo"])
            try:
                data = data_SQL.read_data(table=json['inputTable'])
            except Exception as e:
                traceback.print_exc()
                log.error('未获取到数据: {e}'.format(e=e))
                return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据！")
            json_data = dict()
            standardzing_cls=deepcopy(json['dataColumns'])
            json_data['dataColumns']= json['dataColumns'].upper()
            data_col=[]
            data_col.append(json_data['dataColumns'])
            for ii in data.columns:
                if ii.upper() in data_col:
                    if json["method"] == "maxAndMinMethod":
                        tool=MinMaxScaler(feature_range=(0,1))
                        data[ii]=tool.fit_transform(data[ii].values.reshape(-1,1))
                        break
                    elif json["method"] == "zScoreMethod":
                        scaler = StandardScaler()
                        scaler.fit(data[ii].values.reshape(-1,1))  # 使用transfrom必须要用fit语句
                        data[ii] = scaler.transform(data[ii].values.reshape(-1,1))  # fit_transfrom为先拟合数据,然后转化它将其转化为标准形式
                        break
                    elif json["method"] == "decimalMethod":
                        data[ii]=data[ii]/10**np.ceil(np.log10(data[ii].abs().max()))
                        break
                    elif json["method"] == "maxMethod":
                        tool= MaxAbsScaler().fit(data[ii].values.reshape(-1,1))
                        data[ii]=tool.transform(data[ii].values.reshape(-1,1))
                        break
                    else:
                        return dealJson(stateflag="failed", errorcode="000026", errorinfo="请检查标准化方法是否输入正确！")
            if data_SQL.createTable(newtable=json["outputTable"],oldtable=json["inputTable"]):
                result = data_SQL.writemany_predict_result(json["outputTable"], data,standardzing=standardzing_cls)  # 将结果写入表
                if "success" in result["status"]:
                    return dealJson()
                else:
                    return dealJson(stateflag="failed", errorcode="000011", errorinfo="插入数据库失败！")
            else:
                return dealJson(stateflag="failed", errorcode="00007", errorinfo="创建表失败！")
        except Exception as e:
            traceback.print_exc()
            log.error("请检查所选字段类型: {e}".format(e=e))
            return dealJson(stateflag="failed", errorcode="000025", errorinfo="请检查所选字段类型！")
    else:
        return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")

def destandardzing(json):
    if "dataColumns" in json.keys() and "method" in json.keys() and "dataDBInfo" in json.keys() and "inputTable" in json.keys() and "predictionResult" in json.keys():
        try:
            data_SQL = SQL(**json["dataDBInfo"])
            try:
                data = data_SQL.read_data(table=json['inputTable'])
            except Exception as e:
                traceback.print_exc()
                log.error('未获取到数据: {e}'.format(e=e))
                return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据！")
            predictData=pd.DataFrame(json["predictionResult"],columns=["predictionResult"])
            json_data = dict()
            json_data['dataColumns']= json['dataColumns'].upper()
            data_col=[]
            data_col.append(json_data['dataColumns'])
            value=[]
            for ii in data.columns:
                if ii.upper() in data_col:
                    if json["method"] == "maxAndMinMethod":
                        tool = MinMaxScaler(feature_range=(0, 1)).fit(data[ii].values.reshape(-1,1))
                        data[ii] = tool.fit_transform(data[ii].values.reshape(-1, 1))
                        predictData["predictionResult"]=tool.inverse_transform(predictData["predictionResult"].values.reshape(-1,1))
                        break
                    elif json["method"] == "zScoreMethod":
                        scaler = StandardScaler()
                        scaler.fit(data[ii].values.reshape(-1,1))  # 使用transfrom必须要用fit语句
                        data[ii] = scaler.transform(data[ii].values.reshape(-1, 1))
                        predictData["predictionResult"] = scaler.inverse_transform(predictData["predictionResult"].values.reshape(-1,1),copy=True)
                        break
                    elif json["method"] == "decimalMethod":
                        predictData["predictionResult"]=predictData["predictionResult"]*10**np.ceil(np.log10(data[ii].abs().max()))
                        break
                    elif json["method"] == "maxMethod":
                        tool= MaxAbsScaler().fit(data[ii].values.reshape(-1,1))
                        data[ii] = tool.transform(data[ii].values.reshape(-1, 1))
                        predictData["predictionResult"]=tool.inverse_transform(predictData["predictionResult"].values.reshape(-1,1))
                        break
                    else:
                        return dealJson(stateflag="failed", errorcode="000026", errorinfo="请检查标准化方法是否输入正确！")
            if not predictData.empty:
                return dealJson(predict=predictData['predictionResult'])

        except Exception as e:
            traceback.print_exc()
            log.error('请检查所选字段类型: {e}'.format(e=e))
            return dealJson(stateflag="failed", errorcode="000025", errorinfo="请检查所选字段类型！")
    else:
        return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
