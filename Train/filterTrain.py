#!/usr/bin/env python
# -*- coding:utf-8 -*-
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
import pandas as pd
import joblib
from sqlserver.sqlserver import SQL
import os
import warnings
from sklearn2pmml import PMMLPipeline, sklearn2pmml
from sqlserver.sqlserver import datasplit
from Train.SKTrain import SKTrain

class FilterTrain(SKTrain):
    def __init__(self): 
        self.WRITE_PKL = False
        self.importantce={}

    def set_params(self, **json):
        """
        设置模型参数
        :param json: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        params=self._model.get_params(deep=True)

        for k,v in json.items():
            if k not in params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
        feed_dict = {k: v for k, v in json.items() if k in params.keys()}
        if len(feed_dict) == 0:
            warnings.warn("模型参数未被修改")
        self._model.set_params(**feed_dict)


    def train_from_sql_pmml(self, **json):
        """
        主要方法
        训练模型并将模型保存
        :param json: 入参，json
        :return:是否成功
        """
        try:
            if "dataDBInfo" in json.keys():
                #查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**json["dataDBInfo"])               
            if "modelDBInfo" in json.keys():
                #查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**json["modelDBInfo"])
            jdata = json
            data_cols = list(json['dataColumns'])
            features= self.data_SQL.read_data(table=json['inputTable'], data_cols=data_cols,reviewData=json.get("reviewData","0"))
            features, jdata['dataColumns']=datasplit(features,jdata['dataColumns'])
            self.set_params(**json['modelParams'])
            #设置超参
            self._pipeline = PMMLPipeline([("filter", self._model)])
            self._pipeline.fit(features)

            self.model_dir="./models/" + json["modelId"]+"/"                   
            self._mkdir(self.model_dir)
            self.model_path=self.model_dir+ json["modelId"]+ ".pmml" 
            self.save_model_pmml(json["modelId"])
            # reMess=self.model_SQL.write_model(json,self.importantce,self.model_path)
            if "modelName" in jdata.keys():
                reMess = self.model_SQL.write_api_all_model(jdata, self.importantce, self.model_path, self._pipeline)
            else:
                reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)

            self.del_file(self.model_dir, self.model_path)
            if self.WRITE_PKL == True:
                #保存pkl模型             
                self._model.columns = features.values.tolist()
                self.save_model(self.model_dir+ json["modelId"]+ ".pkl")
            return reMess
        except KeyError as e:
            #返回错误信息
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
            #返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)



    def _mkdir(self, path):
        """
        创建文件夹(保存pkl模型时使用)
        :param path: 创建路径 str(需要是合法路径)
        :return:
        """
        if not os.path.exists(path):
            os.makedirs(path)

    def save_model(self, model_path):
        """
        保存模型
        :param model_path: 模型保存路径 str
        """
        joblib.dump(self._model, model_path)

    def save_model_pmml(self, model_name):
        """
        保存pmml模型到本地存储
        :param model_name: 模型名称 str
        :return:
        """
        # pwd = os.getcwd()

        sklearn2pmml(self._pipeline,self.model_path,with_repr=True)

class IsolationForestFilter(FilterTrain):
    """
    "model_params": "n_estimators" : 包含树的个数，提高会导致训练时间增长，可能可以提升精度
                    "contamination": 可以反映过滤强度， 越大过滤强度越大
                    "max_samples": 每棵树包含的最大样本数
    """
    def __init__(self, name="孤立森林"):        
        self.name = name
        self.pmml=True
        self._model = IsolationForest()
        super().__init__()

class OneClassSVMFilter(FilterTrain):
    def __init__(self, name="SVM过滤"):
        self.name = name
        self.pmml=True
        self._model = OneClassSVM()
        super().__init__()


