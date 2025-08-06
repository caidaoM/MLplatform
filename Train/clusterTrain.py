import copy
import pickle
import traceback

import numpy as np
import pandas as pd
from skfuzzy.cluster import cmeans, cmeans_predict
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN as DBSCANClustering
from sklearn.cluster import KMeans
from sklearn import metrics
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import calinski_harabaz_score
from sklearn.metrics import fowlkes_mallows_score
from sklearn.metrics import silhouette_score
from sklearn2pmml import PMMLPipeline
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from Train.AutoTrain import AutoTrain
from Train.SKTrain import SKTrain
from sqlserver.sqlserver import SQL
from sqlserver.sqlserver import datasplit
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_predict
import copy


class AutoClusterTrain(AutoTrain):
    def __init__(self, name="AutoClusterTrain"):
        self.name = name
        self.pmml = True
        self._models = None
        super().__init__()
        """
        可选参数： n_estimators：分类器个数（整数型，默认50）
                 learning_rate：学习效率（浮点型，默认1）
        :return:
        """

    class grid_search_cv():

        def __init__(self, model, params, cv):
            self.model = model
            self.params = params
            self.cv = cv
            self.best_params_ = ''
            self.best_score_ = 0
            self.best_estimator_ = ''

        def fit(self, features):
            """
            训练模型, 选择最佳的参数参数集和
            :param features:
            :return: best_estimator_
            """
            # 对dbscan处理
            if isinstance(self.model, DBSCANClustering):
                return self.fit_dbscan(features)
            else:
                # 其他算法扩充接口
                pass

        def fit_dbscan(self, features):
            try:
                param_names = list(self.params.keys())
                params_matrix = list(self.params.values())

                params_zuhe = copy.deepcopy([[x] for x in params_matrix[0]])
                for i in range(1, len(params_matrix)):
                    record_len = len(params_zuhe)
                    n = len(params_matrix[i])
                    tmp = copy.deepcopy(params_zuhe)
                    for cishu in range(n - 1):
                        tmp2 = copy.deepcopy(tmp)
                        params_zuhe.extend(tmp2)

                    for j in range(len(params_zuhe)):
                        col = int(j / record_len)
                        params_zuhe[j].append(params_matrix[i][col])
                params_list = []
                for x in params_zuhe:
                    params_list.append(dict(zip(param_names, x)))

                for x in params_list:
                    self.model.set_params(**x)
                    y_pred = self.model.fit_predict(features)
                    if len(set(y_pred)) != 1:
                        score = silhouette_score(features, y_pred)
                        if score > self.best_score_:
                            self.best_score_ = score
                            self.best_params_ = x
                            self.best_estimator_ = self.model
                    else:
                        self.best_params_ = x
                        self.best_estimator_ = self.model
                return self
            except Exception as e:
                traceback.print_exc()

    def auto_train_from_sql_pmml(self, **jdata):
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.model_SQL = SQL(**jdata["modelDBInfo"])
            data_cols = list(jdata['dataColumns'])
            if "labelColumns" in jdata: data_cols.append(jdata['labelColumns'][0])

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
                    grid_result = grid.fit(features)
                else:
                    # 扩展其他聚类
                    grid = self.grid_search_cv(self._model, adjustParameters, n_splits)
                    grid_result = grid.fit(features)

            elif jdata["algsParameters"][jdata["alg"]]["parsAdjMethod"] == "RandomizedSearchCV":
                n_iter = jdata["algsParameters"][jdata["alg"]]["n_iter"]
                if n_iter == "None":
                    if isinstance(self._model, KMeans):
                        grid = RandomizedSearchCV(
                            self._model, adjustParameters, cv=n_splits, n_iter=None, n_jobs=-1
                        )
                        grid_result = grid.fit(features)
                    else:
                        # 其他聚类方法
                        pass
                else:
                    if isinstance(self._model, KMeans):
                        grid = RandomizedSearchCV(
                            self._model, adjustParameters, cv=n_splits, n_iter=n_iter, n_jobs=-1
                        )
                        grid_result = grid.fit(features)
                    else:
                        # 其他聚类方法
                        pass

            # 对结果进行处理
            self._pipeline = PMMLPipeline([("AutoTrain", grid_result.best_estimator_)])
            self._pipeline.active_fields = np.array(jdata['dataColumns'])
            best_params = grid.best_params_
            for x in best_params.keys():
                if best_params[x] is None:
                    best_params[x] = 'None'

            jdata["best_params"] = best_params
            jdata["best_params"]["accuracy"] = grid.best_score_

            # 计算变量重要性保存至 self.importantce
            if jdata.get("featureImportances", "0") == "1" or \
                    jdata.get("featureImportances", "0") == True and \
                    jdata.get("featureImportances") != None:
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


class KMeansTrain(SKTrain, AutoClusterTrain):
    def __init__(self, name="KMeans"):
        self.name = name
        self.pmml = True
        self._model = KMeans()
        super().__init__()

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

            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
            data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
            features = data[jdata['dataColumns']]

            # 划分为数据和标签
            # self.examination(jdata,len(features))
            if "modelParams" in jdata:
                self.set_params(**jdata['modelParams'])
            # 设置超参
            self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            self._pipeline.fit(features)
            sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True:
                feature_im = self.get_importantce(features)
                self.importantce = dict(zip(list(jdata['dataColumns']), feature_im))
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)
            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                else:
                    reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)

                self.del_file(self.model_dir, self.model_path)
            else:
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)
                else:
                    reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)

            # predict = self._pipeline.predict(features)
            # predict_proba = self._pipeline.predict_proba(features)

            # if self.WRITE_PKL == True:
            #     #保存pkl模型
            #     self._model.columns = features.values.tolist()
            #     self.save_model(self.model_dir+ jdata["modelId"]+ ".pkl")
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
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def examination(self, jdata, max_k):
        if jdata['modelParams']['n_clusters'] < 2 or jdata['modelParams']['n_clusters'] > max_k - 1:
            raise ValueError("聚类数目取值范围应在[2,样本总数目-1]范围内")

    def get_importantce(self, features):
        feature_importances = []
        if len(set(self._model.labels_)) == 1:
            for i in features:
                feature_importances.append(np.float64(0.1))
        else:
            model = copy.deepcopy(self._model)
            sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            for i in features:
                features_temp = copy.deepcopy(features)
                features_temp[i] = 0
                model.fit(features_temp)
                try:
                    sil_coeff_temp = silhouette_score(features_temp, model.labels_, metric='euclidean')
                except:
                    sil_coeff_temp = -1
                feature_importances.append(abs(sil_coeff_temp - sil_coeff))
        feature_importances = feature_importances / sum(feature_importances)
        return feature_importances


class MeanShiftTrain(SKTrain, AutoTrain):
    def __init__(self, name="MeanShift"):
        self.name = name
        self.pmml = False
        self.params_dict = {'bandwidth': 'auto', "quantile": 0.3, "n_samples": None}
        self._model = MeanShift()
        super().__init__()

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

            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
            data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
            features = data[jdata['dataColumns']]

            for k, v in jdata['modelParams'].items():
                if k not in self.params_dict.keys():
                    raise ValueError("传入参数含有模型中不包含的参数")
                else:
                    if v == "None":
                        v = None
                    self.params_dict[k] = v
            if self.params_dict["bandwidth"] == 'auto':

                bandwidth = estimate_bandwidth(features, quantile=self.params_dict["quantile"],
                                               n_samples=self.params_dict["n_samples"])
                ##设置均值偏移函数
                if bandwidth == 0:
                    bandwidth = None
                # 划分为数据和标签
            else:
                bandwidth = self.params_dict["bandwidth"]
            self.set_params(**{'bandwidth': bandwidth})
            # 设置超参

            self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            self._pipeline.fit(features)
            # sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True:
                feature_im = self.get_importantce(features)
                self.importantce = dict(zip(list(jdata['dataColumns']), feature_im))
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)
            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                else:
                    reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                self.del_file(self.model_dir, self.model_path)
            else:
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)
                else:
                    reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)

            # predict = self._pipeline.predict(features)
            # predict_proba = self._pipeline.predict_proba(features)

            # if self.WRITE_PKL == True:
            #     #保存pkl模型
            #     self._model.columns = features.values.tolist()
            #     self.save_model(self.model_dir+ jdata["modelId"]+ ".pkl")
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
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def get_importantce(self, features):
        feature_importances = []
        if len(set(self._model.labels_)) == 1:
            for i in features:
                feature_importances.append(np.float64(0.1))
        else:
            model = copy.deepcopy(self._model)
            sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            for i in features:
                features_temp = copy.deepcopy(features)
                features_temp[i] = 0
                model.fit(features_temp)
                try:
                    sil_coeff_temp = silhouette_score(features_temp, model.labels_, metric='euclidean')
                except:
                    sil_coeff_temp = -1
                feature_importances.append(abs(sil_coeff_temp - sil_coeff))
        feature_importances = feature_importances / sum(feature_importances)
        return feature_importances


class Hierarchical(SKTrain, AutoTrain):
    def __init__(self, name="Hierarchical"):
        self.name = name
        self.pmml = False
        self._model = AgglomerativeClustering()
        super().__init__()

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
            # data_cols.extend(['rowFlag'])
            # data= self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols, reviewData="1")
            # data, jdata['dataColumns']=datasplit(data,jdata['dataColumns'])
            # data = data.sort_values(by='rowFlag', ascending=True)
            # features = data[jdata['dataColumns']]

            if jdata["modelDBInfo"]["dbType"].lower() == "oracle":
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag'.upper(), ascending=True)  # 按照rowFlag列升序排列
                features = data[[x.upper() for x in jdata['dataColumns']]]
            else:
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag', ascending=True)  # 按照rowFlag列升序排列
                features = data[jdata['dataColumns']]

            # 划分为数据和标签
            self.set_params(**jdata['modelParams'])
            # 设置超参
            self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            self._pipeline.fit(features)
            predict = self._model.labels_
            predict = pd.DataFrame(predict)
            # predict.columns=["predictionResult"]
            # # predict_all=pd.concat([data,predict],axis=1)
            # data["predictionResult"] = predict

            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                predict.columns = ["PREDICTIONRESULT"]
                data["PREDICTIONRESULT"] = predict
            else:
                predict.columns = ["predictionResult"]
                data["predictionResult"] = predict
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            if reMess.get("status", "failed") != 'success':
                return reMess.get("message", "Error:数据保存失败")
            sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True:
                feature_im = self.get_importantce(features)
                self.importantce = dict(zip(list(jdata['dataColumns']), feature_im))
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)
            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                self.del_file(self.model_dir, self.model_path)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)

            # predict = self._pipeline.predict(features)
            # predict_proba = self._pipeline.predict_proba(features)

            if self.WRITE_PKL == True:
                # 保存pkl模型
                self._model.columns = features.values.tolist()
                self.save_model(self.model_dir + jdata["modelId"] + ".pkl")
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
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def get_importantce(self, features):
        feature_importances = []
        model = copy.deepcopy(self._model)
        sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
        for i in features:
            features_temp = copy.deepcopy(features)
            features_temp[i] = 0
            model.fit(features_temp)
            try:
                sil_coeff_temp = silhouette_score(features_temp, model.labels_, metric='euclidean')
            except:
                sil_coeff_temp = -1
            feature_importances.append(abs(sil_coeff_temp - sil_coeff))
        feature_importances = feature_importances / sum(feature_importances)
        return feature_importances


class DBSCAN(SKTrain, AutoClusterTrain):
    def __init__(self, name="DBSCAN"):
        self.name = name
        self.pmml = False
        self._model = DBSCANClustering()
        super().__init__()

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
            # data_cols.extend(['rowFlag'])
            # data= self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols, reviewData="1")
            # data, jdata['dataColumns']=datasplit(data,jdata['dataColumns'])
            # data=data.sort_values(by='rowFlag',ascending=True)
            # features = data[jdata['dataColumns']]

            if jdata["modelDBInfo"]["dbType"].lower() == "oracle":
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag'.upper(), ascending=True)  # 按照rowFlag列升序排列
                data_copy = copy.deepcopy(data)
                data_copy.columns = data_copy.columns.map(lambda x: x.upper())
                features = data_copy[[x.upper() for x in jdata['dataColumns']]]
                features.columns = jdata['dataColumns']
            else:
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag', ascending=True)  # 按照rowFlag列升序排列
                features = data[jdata['dataColumns']]

            # 划分为数据和标签
            self.set_params(**jdata['modelParams'])
            # 设置超参
            self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            self._pipeline.fit(features)

            predict = self._model.labels_
            predict = pd.DataFrame(predict)
            # predict.columns=["predictionResult"]
            # # predict_all=pd.concat([data,predict],axis=1)
            # data["predictionResult"] = predict

            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                predict.columns = ["PREDICTIONRESULT"]
                data["PREDICTIONRESULT"] = predict
            else:
                predict.columns = ["predictionResult"]
                data["predictionResult"] = predict

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            if reMess.get("status", "failed") != 'success':
                return reMess.get("message", "Error:数据保存失败")

            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True:
                feature_im = self.get_importantce(features)
                self.importantce = dict(zip(list(jdata['dataColumns']), feature_im))
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)
            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                self.del_file(self.model_dir, self.model_path)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)

            # predict = self._pipeline.predict(features)
            # predict_proba = self._pipeline.predict_proba(features)

            if self.WRITE_PKL == True:
                # 保存pkl模型
                self._model.columns = features.values.tolist()
                self.save_model(self.model_dir + jdata["modelId"] + ".pkl")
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
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            traceback.print_exc()
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def get_importantce(self, features):
        feature_importances = []
        if len(set(self._model.labels_)) == 1:
            for i in features:
                feature_importances.append(np.float64(0.1))
        else:
            model = copy.deepcopy(self._model)
            sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            for i in features:
                features_temp = copy.deepcopy(features)
                features_temp[i] = 0
                model.fit(features_temp)
                try:
                    sil_coeff_temp = silhouette_score(features_temp, model.labels_, metric='euclidean')
                except:
                    sil_coeff_temp = -1
                feature_importances.append(abs(sil_coeff_temp - sil_coeff))
        feature_importances = feature_importances / sum(feature_importances)
        return feature_importances


class cmeansTrain(SKTrain, AutoTrain):
    def __init__(self, name="cmeans"):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = True
        self.params_dict = {"c": 2, "m": 3, "error": 0.005, "maxiter": 100, "metric": 'euclidean', "init": None,
                            "seed": None}
        super().__init__()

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

            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
            data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
            features = data[jdata['dataColumns']]

            features = features.values.T
            self.set_params(**jdata['modelParams'])
            # 设置超参
            center, u, u0, d, jm, p, fpc = cmeans(features, c=self.params_dict["c"], m=self.params_dict["m"],
                                                  error=self.params_dict["error"],
                                                  maxiter=self.params_dict["maxiter"],
                                                  metric=self.params_dict["metric"], init=self.params_dict["init"],
                                                  seed=self.params_dict["seed"])
            # self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            # self._pipeline .fit(features)
            # sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            # if jdata.get("featureImportances","0")=="1"or jdata.get("featureImportances","0")==True:
            #     feature_im=self.get_importantce()
            #     self.importantce=dict(zip(list(jdata['dataColumns']),feature_im))

            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)

            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                else:
                    reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)

                self.del_file(self.model_dir, self.model_path)
            else:
                self._pipeline = {"center": center, "params": self.params_dict}
                if "modelName" in jdata.keys():
                    reMess = self.model_SQL.write_api_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)
                else:
                    reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=self.pmml)

            # predict = self._pipeline.predict(features)
            # predict_proba = self._pipeline.predict_proba(features)

            if self.WRITE_PKL == True:
                # 保存pkl模型
                # self._model.columns = features.values.tolist()
                self.save_model(self.model_dir + jdata["modelId"] + ".pkl")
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
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        for k, v in jdata.items():
            if k not in self.params_dict.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
            else:
                if v == "None":
                    v = None
                self.params_dict[k] = v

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

            # data= self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols, reviewData="1")
            # data, jdata['dataColumns']=datasplit(data,jdata['dataColumns'])
            # data=data.sort_values(by='rowFlag',ascending=True)
            # features = data[jdata['dataColumns']]
            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag'.upper(), ascending=True)  # 按照rowFlag列升序排列
                features = data[[x.upper() for x in jdata['dataColumns']]]
            else:
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                # data = data.sort_values(by='rowFlag', ascending=True)  # 按照rowFlag列升序排列

                features = data[jdata['dataColumns']]

            features = features.values.T
            modelId = jdata['modelId']
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            cntr_trained = model_load["center"]
            params = model_load["params"]
            u, u0, d, jm, p, fpc = cmeans_predict(features, cntr_trained, m=params["m"], error=params["error"],
                                                  maxiter=params["maxiter"], metric=params["metric"],
                                                  init=params["init"], seed=params["seed"])
            predict = u.T
            predict_columns = []
            if predict.shape[1] != jdata['predictParams']["c"]:
                return {"status": "failed", "message": "聚类数目不匹配"}
            for i in range(predict.shape[1]):
                predict_columns.append("predictionResult" + str(i))
            predict = pd.DataFrame(predict)
            predict.columns = predict_columns
            # predict_all=pd.concat([data,predict],axis=1)
            # data["predictionResult"] = predict
            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                for x in range(predict.shape[1]):
                    col_pd = "predictionResult" + str(x)
                    col = "predictionResult".upper() + str(x)
                    data[col] = predict[col_pd]
            else:
                for x in range(predict.shape[1]):
                    col = "predictionResult" + str(x)
                    data[col] = predict[col]

            # reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            # reMess=self.data_SQL.write_predict_result(table=jdata['inputTable'],predict=u)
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
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            traceback.print_exc()
            return {"status": "failed", "message": reMess}


class ClusterScorer(SKTrain):
    def __init__(self, name="聚类得分器"):
        self.name = name
        self.params_dict = {"external": True, "internal": True}

    def train_from_sql_pmml(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签
            self.set_params(**jdata['scorerParams'])

            # data_cols = list(jdata['predictionResult'])
            #
            # if self.params_dict["internal"]:
            #     # label = list(jdata['dataColumns'])[0]
            #     label = data_cols[0]
            #     if label.lower() not in [x.lower() for x in data_cols]:
            #         data_cols.extend(list(jdata['dataColumns']))
            #     else:
            #         pass
            # if self.params_dict["external"]:
            #     label = list(jdata['labelColumns'])[0]
            #     if label.lower() not in [x.lower() for x in data_cols]:
            #         data_cols.extend(list(jdata['labelColumns']))
            #     else:
            #         pass

            data_cols = list(jdata['dataColumns'])
            if self.params_dict["internal"]:
                label_in = list(jdata['predictionResult'])[0]
                if label_in.lower() not in [x.lower() for x in data_cols]:
                    data_cols.append(label_in)
                else:
                    pass
            if self.params_dict["external"]:
                label_ex = list(jdata['labelColumns'])[0]
                if label_ex.lower() not in [x.lower() for x in data_cols]:
                    data_cols.append(label_ex)
                else:
                    pass

            # data_cols.extend(['rowFlag'])
            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
            data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
            # data=data.sort_values(by='rowFlag',ascending=True)

            predictionResult = data[jdata['predictionResult']]
            predictionResult = np.array(predictionResult)
            predictionResult = predictionResult.reshape(predictionResult.shape[0])
            if self.params_dict["internal"]:
                features = data[jdata['dataColumns']]
                features = np.array(features)
            if self.params_dict["external"]:
                labels = data[jdata['labelColumns']]
                labels = np.array(labels)
                labels = labels.reshape(labels.shape[0])

            # 划分为数据和标签

            score = {}
            if self.params_dict["internal"]:
                # 轮廓系数
                if len(set(predictionResult)) != 1:
                    SIL = silhouette_score(features, predictionResult)
                    # Calinski-Harabaz指数
                    CH = calinski_harabaz_score(features, predictionResult)
                    score['SIL'] = SIL
                    score['CH'] = CH
                else:
                    score['SIL'] = '--'
                    score['CH'] = '--'
            if self.params_dict["external"]:
                # 调整兰德系数
                ARI = adjusted_rand_score(labels, predictionResult)
                # 互信息
                AMI = adjusted_mutual_info_score(labels, predictionResult)
                # 同质性 完整性 V-measure
                H_score = metrics.homogeneity_score(labels, predictionResult)

                C_score = metrics.completeness_score(labels, predictionResult)

                V_measure = metrics.v_measure_score(labels, predictionResult)
                # Fowlkes-Mallows Index
                FMI = fowlkes_mallows_score(labels, predictionResult)
                score['ARI'] = ARI
                score['AMI'] = AMI
                score['H_score'] = H_score
                score['C_score'] = C_score
                score['V_measure'] = V_measure
                score['FMI'] = FMI

            return {"status": "success", "score": score}
        except Exception as e:
            traceback.print_exc()
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        for k, v in jdata.items():
            if k not in self.params_dict.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
            else:
                if v == "None":
                    v = None
                self.params_dict[k] = v
