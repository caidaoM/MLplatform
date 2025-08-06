#!/usr/bin/env python
# -*- coding:utf-8 -*-
# import traceback
import joblib
import warnings
import copy
import os
import pandas as pd
from sqlserver.sqlserver import SQL
from sklearn2pmml import PMMLPipeline, sklearn2pmml
import json
import pickle
import numpy as np
import traceback
from sqlserver.sqlserver import datasplit
import logger
import re

log = logger.Logger("debug", use_console=True)


class SKTrain:
    def __init__(self):
        self.WRITE_PKL = False
        self.importantce = {}

        # 是否保存pkl模型，1：保存，0：不保存

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        params = self._model.get_params(deep=True)

        for k, v in jdata.items():
            if k not in params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")

        feed_dict = {k: v for k, v in jdata.items() if k in params.keys()}
        if len(feed_dict) == 0:
            warnings.warn("模型参数未被修改")
        for k in feed_dict.keys():
            if feed_dict[k] == "None":
                feed_dict[k] = None
        self._model.set_params(**feed_dict)

    def train_from_sql_pmml(self, **jdata):
        """
        主要方法
        训练模型并将模型保存
        :param jdata: 入参，jdata
        :return:是否成功
        """
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签
            data_cols = list(jdata['dataColumns'])
            data_cols.extend(list(jdata['labelColumns']))
            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
            data, jdata['dataColumns'] = datasplit(data=data, dataColumns=jdata['dataColumns'])
            features = data[jdata['dataColumns']]
            for each_col in features.columns:
                features[each_col] = features[each_col].astype('float')
            labels = data[jdata['labelColumns']]
            for each_col in labels.columns:
                try:
                    labels[each_col] = labels[each_col].astype('float')
                except:
                    pass
            # self.examination(jdata,len(features))
            self.set_params(**jdata['modelParams'])
            self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            self._pipeline.fit(features, labels)
            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True:
                feature_im = self.get_importantce()
                self.importantce = dict(zip(list(jdata['dataColumns']), feature_im))
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)

            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_all_model(jdata, self.importantce, self.model_path,
                                                                self._pipeline)
                else:
                    reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                self.del_file(self.model_dir, self.model_path)
            else:
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)
                else:
                    reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)
            # if self.WRITE_PKL == True:
            #     # 保存pkl模型
            #     self._model.columns = features.values.tolist()
            #     self.save_model(self.model_dir+ jdata["modelId"]+ ".pkl")
            return reMess
        except KeyError as e:
            # 返回错误信息
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            traceback.print_exc()
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
            # 返回错误信息(全部类型)
            traceback.print_exc()
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def examination(self, jdata, max_k):
        pass

    def predict(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])

            # 划分为数据和标签
            data_cols = list(jdata['dataColumns'])
            # data_cols.extend(['rowFlag'])
            # data= self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,reviewData="1")
            """
            yang cheng cheng 
            """
            if jdata["dataDBInfo"]['dbType'].lower() == "oracle":
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(columns=["predictionResult".upper()])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag'.upper(), ascending=True)  # 按照rowFlag列升序排列
                features = data[[x.upper() for x in jdata['dataColumns']]]
                features.columns = jdata['dataColumns']
            else:
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(columns=["predictionResult"])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag', ascending=True)  # 按照rowFlag列升序排列
                features = data[jdata['dataColumns']]

            """
            end
            """

            for each_col in features.columns:
                features[each_col] = features[each_col].astype('float')

            modelId = jdata['modelId']
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            predict = model_load.predict(features)
            # reMess=self.data_SQL.write_predict_result(table=jdata['inputTable'],predict=predict)
            predict = pd.DataFrame(predict)
            predict.columns = ["predictionResult"]

            if "predictionResult" in data.columns:
                data["predictionResult"] = predict
            else:
                data["PREDICTIONRESULT"] = predict

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            # import matplotlib.pyplot as plt          
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'fitted': model_load.fittedvalues,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()
            # predict=json.dumps(predict.tolist())
            # return {"status": "success", "predict": predict}
            return reMess
        except Exception as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}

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
        joblib.dump(self._pipeline, model_path)

    def save_model_pmml(self):
        """
        保存pmml模型到本地存储
        :param model_name: 模型名称 str
        :return:
        """
        sklearn2pmml(self._pipeline, self.model_path, with_repr=True)

    def del_file(self, dir_path=None, file_path=None):
        if file_path is not None:
            try:
                if os.path.exists((file_path)):
                    os.remove(file_path)
                os.rmdir(dir_path)
            except Exception as e:
                log.warning("本地模型删除失败")
        else:
            pass

    def get_features(self, db_columns, json_columns):
        """
        将json中传入的字段与数据库中的字段进行匹配,以解决大小写的问题
        :param db_columns:
        :param json_columns:
        :return:
        """
        result = []
        for dc in db_columns:
            for jc in json_columns:
                if dc.lower() == jc.lower():
                    result.append(dc)
        return result

    def field_pushback(self, old, new_one):
        """
        将 new_one 加入 old中,如果old中已经存在 则加后缀数字
        :param old:
        :param new_one:
        :return:
        """
        if new_one not in old:
            old.append(new_one)
            return old

        if new_one in old:
            temp = re.split('([0-9]+)', new_one)
            if len(temp) == 1:
                return self.field_pushback(old, new_one + '1')
            else:
                return self.field_pushback(old, ''.join(temp[:-2]) + str(int(temp[-2]) + 1))
