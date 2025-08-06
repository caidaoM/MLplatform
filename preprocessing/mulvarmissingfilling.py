"""
多变量空值填充
"""
import sys
sys.path.append(".")
import json
import pandas as pd
import traceback
from  sqlserver.sqlserver import SQL
import numpy as np
from pandas.api.types import is_numeric_dtype
from flask import Flask, Blueprint
from api.predict.datadeal import dealJson

class MulVarMissingFilling  :
    def predict(self, **data):
        return self.filling(**data)

    def filling(self,**json):
        cols=json["dataColumns"]
        fillType=json["fillType"]
        if len(cols) < 1 :
           return  {"id": id, "status": "failed", "message": "dataColumns数量不合法"}
        if fillType not in {'avg','median','bfill','ffill','max','min'} :
           return  {"id": id, "status": "failed", "message": "fillType不合法"}
        dbtype = json["dataDBInfo"]['dbType']
        if dbtype == "ORACLE" :
           cols=[x.upper() for x in cols]
        data_SQL = SQL(**json["dataDBInfo"])
        if json["dataDBInfo"]['dbType'].lower() == "oracle":
            cols = [x.upper() for x in json['dataColumns']]
        try :
            data = data_SQL.read_data(
                    table=json['inputTable'],
                    reviewData=json.get("reviewData", "0")
                )
            if fillType == "median":
                for col in cols:
                    data[col].fillna(value=data[col].astype('float').median(),inplace=True)
            if fillType in {'bfill','ffill'}:
                for col in cols:
                     data[col].fillna(method=fillType,inplace=True)
                    
            if fillType == "avg":
                for col in cols:
                    data[col].fillna(value=data[col].astype('float').mean(),inplace=True)

            if fillType == "min":
                for col in cols:
                   data[col].fillna(value=data[col].astype('float').min(),inplace=True)
                       
            if fillType == "max":
                for col in cols:
                    data[col].fillna(value=data[col].astype('float').max(),inplace=True)
            data_SQL.writemany_predict_result(table=json['inputTable'],predict=data) 
            return {"id": id, "status": "success", "message": "done"}
        except Exception  as e:
            traceback.print_exc()
            return {"id": id, "status": "failed", "message": "空值填充出错:{e}".format(e=e)}
