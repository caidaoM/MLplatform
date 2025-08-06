#!/usr/bin/env python
# -*- coding:utf-8 -*-
# import traceback
import os
import pickle
import warnings
from sklearn.isotonic import IsotonicRegression
import traceback

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV  # 网格搜索/随机搜索
from sklearn.model_selection import StratifiedKFold
from sklearn2pmml import PMMLPipeline, sklearn2pmml
from sklearn.cluster import KMeans
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN as DBSCANClustering

from sqlserver.sqlserver import SQL


class AutoTrain:
    def __init__(self):
        self.WRITE_PKL = True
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

    def auto_train_from_sql_pmml(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签
            data_cols = list(jdata['dataColumns'])
            if "labelColumns" in jdata:
                data_cols.append(jdata['labelColumns'][0])
            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols, reviewData=1)
            features = data[jdata['dataColumns']]
            if "labelColumns" in jdata:
                labels = data[jdata['labelColumns']]
            adjustParameters = jdata["algsParameters"][jdata["alg"]]["adjParameters"]
            adjustParameters = eval(str(adjustParameters).replace('\'None\'', 'None'))

            for par in adjustParameters.keys():
                if type(adjustParameters[par]) != list:
                    adjustParameters[par] = [adjustParameters[par]]
                if adjustParameters[par][0] == "None":
                    adjustParameters[par] = [None]
            n_splits = jdata["testTimes"]
            # kflod = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=7)
            if isinstance(self._model, KMeans):
                pass
            else:
                scoring = jdata["scoring"]

            if jdata["algsParameters"][jdata["alg"]]["parsAdjMethod"] == "GridSearchCV":
                if isinstance(self._model, KMeans):
                    pds = list()
                    for x in adjustParameters["precompute_distances"]:
                        if x == "True":
                            pds.append(True)
                        elif x == "False":
                            pds.append(False)
                        else:
                            pds.append(x)
                    adjustParameters["precompute_distances"] = pds

                    grid = GridSearchCV(self._model, param_grid=adjustParameters, cv=n_splits)
                else:
                    grid = GridSearchCV(self._model, adjustParameters, scoring=scoring, n_jobs=-1, cv=n_splits)

            elif jdata["algsParameters"][jdata["alg"]]["parsAdjMethod"] == "RandomizedSearchCV":
                n_iter = jdata["algsParameters"][jdata["alg"]]["n_iter"]
                if n_iter == "None":
                    if isinstance(self._model, KMeans):
                        grid = RandomizedSearchCV(
                            self._model, adjustParameters, cv=n_splits, n_iter=None, n_jobs=-1
                        )
                    else:
                        grid = RandomizedSearchCV(
                            self._model, adjustParameters, cv=n_splits, scoring=scoring, n_iter=None, n_jobs=-1
                        )
                else:
                    if isinstance(self._model, KMeans):
                        grid = RandomizedSearchCV(
                            self._model, adjustParameters, cv=n_splits, n_iter=n_iter, n_jobs=-1
                        )
                    else:
                        grid = RandomizedSearchCV(
                            self._model, adjustParameters, cv=n_splits, scoring=scoring, n_iter=n_iter, n_jobs=-1
                        )

            if isinstance(self._model, IsotonicRegression):  # 对保序回归的特征和标签做特殊处理
                features = np.array(features)
                labels = np.array(labels)
                features = features.reshape(features.shape[0])
                labels = labels.reshape(labels.shape[0])
                grid_result = grid.fit(features, labels)
                features = pd.DataFrame(features)
            else:
                if "labelColumns" in jdata:
                    grid_result = grid.fit(features, labels)
                else:
                    grid_result = grid.fit(features)

            self._pipeline = PMMLPipeline([("AutoTrain", grid_result.best_estimator_)])
            self._pipeline.active_fields = np.array(jdata['dataColumns'])
            print("Best: %f using %s" % (grid_result.best_score_, grid.best_params_))
            best_params = grid.best_params_
            for x in best_params.keys():
                if best_params[x] is None:
                    best_params[x] = 'None'
            jdata["best_params"] = best_params
            jdata["best_params"]["accuracy"] = grid.best_score_
            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True and jdata.get(
                    "featureImportances") != None:
                feature_im = self.get_importantce()
                self.importantce = dict(zip(list(jdata['dataColumns']), feature_im))
            self.model_dir = "./models/" + jdata["algsParameters"][jdata["alg"]]["modelId"] + "/"
            self._mkdir(self.model_dir)
            if self.pmml:
                self.model_path = self.model_dir + jdata["algsParameters"][jdata["alg"]]["modelId"] + ".pmml"
                self.save_model_pmml()
                reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)
            self._model.columns = features.values.tolist()
            self.save_model(self.model_dir + jdata["algsParameters"][jdata["alg"]]["modelId"] + ".pkl")
            print(jdata["alg"] + ":    " + jdata["algsParameters"][jdata["alg"]]["modelId"] + "  model saved")
            return reMess
        except KeyError as e:
            # 返回错误信息
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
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
            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(columns=["predictionResult".upper()])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                # data = data.sort_values(by='rowFlag'.upper(), ascending=True)  # 按照rowFlag列升序排列
                features = data[[x.upper() for x in jdata['dataColumns']]]
            else:
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(
                #     columns=["predictionResult"])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                # data = data.sort_values(by='rowFlag', ascending=True)  # 按照rowFlag列升序排列
                features = data[jdata['dataColumns']]

            """
            end
            """
            modelId = jdata['modelId']
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            predict = model_load.predict(features)

            # reMess=self.data_SQL.write_predict_result(table=jdata['inputTable'],predict=predict)

            predict = pd.DataFrame(predict)
            predict.columns = ["predictionResult"]
            predict_all = pd.concat([data, predict], axis=1)
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=predict_all)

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
        保存 pmml 模型到本地存储
        :param model_name: 模型名称 str
        :return:
        """
        sklearn2pmml(self._pipeline, self.model_path, with_repr=True)