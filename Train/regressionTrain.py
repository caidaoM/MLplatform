#!/usr/bin/env python
# -*- coding:utf-8 -*-

import os
import pickle
import warnings

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn2pmml import PMMLPipeline, sklearn2pmml
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split
from Train.AutoTrain import AutoTrain
from Train.SKTrain import SKTrain
from sqlserver.sqlserver import SQL
from sqlserver.sqlserver import datasplit
import pickle
import traceback
from lightgbm.sklearn import LGBMRegressor
import traceback


class PolynomialRegression(SKTrain):
    """
    多项式线性回归模型
    """

    def __init__(self):
        self.WRITE_PKL = False

        self.importantce = {}
        self._Poly_model = PolynomialFeatures(degree=2)
        self._Line_model = LinearRegression()

        # •	degree：控制多项式的次数；
        # •	interaction_only：默认为 False，如果指定为 True，那么就不会有特征自己和自己结合的项，组合的特征中没有 a2a2 和 b2b2；
        # •	include_bias：默认为 True 。如果为 True 的话，那么结果中就会有 0 次幂项，即全为 1 这一列

        # 是否保存pkl模型，1：保存，0：不保存

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """

        Poly_params = self._Poly_model.get_params(deep=True)
        Line_params = self._Line_model.get_params(deep=True)
        for k, v in jdata.items():
            if k not in Poly_params.keys() and k not in Line_params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")

        for k, v in jdata.items():
            if v == 'False':
                jdata[k] = False
            elif v == 'True':
                jdata[k] = True

        Poly_params = {k: v for k, v in jdata.items() if k in Poly_params.keys()}
        Line_params = {k: v for k, v in jdata.items() if k in Line_params.keys()}
        if len(Poly_params) == 0 and len(Line_params) == 0:
            warnings.warn("模型参数未被修改")

        self._Poly_model.set_params(**Poly_params)
        self._Line_model.set_params(**Line_params)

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
            data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
            features = data[jdata['dataColumns']]
            labels = data[jdata['labelColumns']]
            # features=np.array(features)
            labels = np.array(labels)
            labels = labels.reshape(labels.shape[0])

            # self._Poly_model.fit(features)
            # features2 = self._Poly_model.transform(features)
            # self._Line_model.fit(features2,labels)

            # import matplotlib.pyplot as plt        
            # x = np.random.uniform(-3,3,size=100)
            # X = x.reshape(-1,2)
            # x1=X[:,0]
            # x2=X[:,1]
            # y = 100 * x1**2 + 200*x2 + 300 + np.random.normal(0,1,50)
            # features=X
            # labels=y

            # 划分为数据和标签

            self.set_params(**jdata['modelParams'])
            # 设置超参
            self._pipeline = PMMLPipeline([
                ('poly', self._Poly_model),
                ('lin_reg', self._Line_model)
            ])
            self._pipeline.fit(features, labels)
            self._pipeline.target_fields = np.array(jdata['labelColumns'])
            # if jdata.get("featureImportances","0")=="1"or jdata.get("featureImportances","0")==True:
            #     feature_im=self.get_importantce()
            #     self.importantce=dict(zip(list(jdata['dataColumns']),feature_im))
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)
            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                # os.remove(self.model_path)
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

            # X2 = self._Poly_model.transform(features)
            # predict = self._pipeline.predict(features)
            # plt.scatter(features,labels)
            # plt.plot(np.sort(features),predict[np.argsort(features)],color='r')
            # plt.show()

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


class PolynomialRegressionTrain(PolynomialRegression):
    """
    多项式回归，此类为自制类，稳定性需测试
    """

    def __init__(self, name="多项式回归"):
        self.name = name
        self._model = PolynomialRegression()
        self.pmml = True
        super().__init__()

    #     """
    #      多项式回归（不含Lasso & ridge）
    #      重要参数：degree : 多项式次数 int
    #      API：https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html#sklearn.preprocessing.PolynomialFeatures
    #     """
    #     super().set_params(**new_params)


class SVRTrain(SKTrain, AutoTrain):
    def __init__(self, name="SVM回归"):
        self.name = name
        self.pmml = True
        self._model = SVR()
        super().__init__()
        """
        SVM回归
            重要参数：：kernel：核函数 str
		    epsilon: 正则化参数 float
		    全部参数：https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html#sklearn.svm.SVR
        """


class LinearRegressionTrain(SKTrain, AutoTrain):
    """
    包含Lasso & ridge
    """

    def __init__(self, name="线性回归"):
        self.name = name
        self.pmml = True
        self._model = ElasticNet()
        super().__init__()
        """
        线性回归（包含Lasso & ridge）
        重要参数：alpha :正则化参数 float
        l1_ratio :lasso比例 取值范围[0,1] float
        max_iter : 最大迭代次数 int
        tol : 残差 float
        全部参数：https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html#sklearn.linear_model.ElasticNet
        """


class DecisionTreeRTrain(SKTrain, AutoTrain):
    def __init__(self, name="决策树回归"):
        self.name = name
        self.pmml = True
        self._model = DecisionTreeRegressor()
        super().__init__()
        """
        决策树回归
        重要参数：criterion：优化目标函数，例如MSE， MAE等 str
        max_depth：最大深度 int or None
        min_samples_leaf ： 最小叶节点包含样本数 int（个数） or float（百分比）
        max_feature: 寻找最佳分割时要考虑的功能数量：int(个数） or float（百分比） or str(auto, sqrt, log2)
        全部参数： https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html#sklearn.tree.DecisionTreeRegressor
        """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class GradientBoostingRTrain(SKTrain, AutoTrain):
    def __init__(self, name="梯度提升树回归"):
        self.name = name
        self.pmml = False
        self._model = GradientBoostingRegressor()
        super().__init__()

        """
         梯度提升树回归
        重要参数：
        loss : {‘ls’, ‘lad’, ‘huber’, ‘quantile’}, 损失函数 ls： least square， lad： least absolute deviation str
        learning_rate： 学习速率，迭代步长 float
        max_depth：最大深度 int
        n_estimators：树的个数 int
        max_depth：最大深度 int
        tol: 容差 float
        全部参数：https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html#sklearn-ensemble-gradientboostingregressor
       """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class MLPRegressorTrain(SKTrain, AutoTrain):
    def __init__(self, name="BP神经网络回归"):
        self.name = name
        self.pmml = True
        self._model = MLPRegressor()
        super().__init__()

        """
         BP神经网络回归
        重要参数：
        hidden_layer_sizes：每层神经元个数, length为隐藏层数-2  tuple
        activation : {‘identity’, ‘logistic’, ‘tanh’, ‘relu’}, default ‘relu’ 激活函数 str
        solver： {‘lbfgs’, ‘sgd’, ‘adam’}  优化方法 str
        alpha : L2正则化系数 float
        batch_size : 每次喂入神经网络样本数 int
        learning_rate : 迭代步长 float
        tol :残差 float
        max_iter ： 最大迭代步数 int
        API：https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor
        """


class IsotonicRTrain(SKTrain, AutoTrain):
    """
    输入值只能包含一列
    """

    def __init__(self, name="保续回归"):
        self.name = name
        self.pmml = False
        # self.params_dict={"increasing":True}
        self._model = IsotonicRegression()
        super().__init__()

        """
        保续回归
        重要参数：
        increasing : 上升或下降 boolean
        API：https://scikit-learn.org/stable/modules/generated/sklearn.isotonic.IsotonicRegression.html#sklearn.isotonic.IsotonicRegression
        """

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
            data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
            features = data[jdata['dataColumns']]
            labels = data[jdata['labelColumns']]
            features = np.array(features)
            labels = np.array(labels)
            features = features.reshape(features.shape[0])
            labels = labels.reshape(labels.shape[0])

            # 划分为数据和标签
            self.set_params(**jdata['modelParams'])
            # 设置超参
            self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            self._pipeline.fit(features, labels)
            self._pipeline.active_fields = np.array(jdata['dataColumns'])
            self._pipeline.target_fields = np.array(jdata['labelColumns'])
            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True:
                feature_im = self.get_importantce()
                self.importantce = dict(zip(list(jdata['dataColumns']), feature_im))
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)
            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                # os.remove(self.model_path)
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

    def predict(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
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
            features = features.values.reshape(features.shape[0])
            modelId = jdata['modelId']
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            predict = model_load.predict(features)
            predict = pd.DataFrame(predict)
            predict = predict.fillna(0)
            if "predictionResult" in data.columns:
                data["predictionResult"] = predict
            else:
                data["PREDICTIONRESULT"] = predict

            # predict_all = pd.concat([data, predict], axis=1)
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            return reMess
        except Exception as e:
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class RandomForestRTrain(SKTrain, AutoTrain):
    def __init__(self, name="随机森林回归"):
        self.name = name
        self.pmml = True
        self._model = RandomForestRegressor()
        super().__init__()

        """
         随机森林回归
        :param kwargs:参数键值
        重要参数：n_estimators :树的个数 int
        criterion :目标函数 str
        max_depth : 最大深度 int
        max_features : 特征选择方法 str
        max_leaf_nodes : 最大节点数 int
        API文档：
        https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html#sklearn.ensemble.RandomForestRegressor
        """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class XGBRegressorTrain(SKTrain, AutoTrain):
    def __init__(self, name="极端梯度提升回归"):
        self.name = name
        self.pmml = False
        self._model = xgb.XGBRegressor()
        super().__init__()

        """
        极端梯度提升回归
        :param kwargs:参数键值
        重要参数：
        n_estimator：迭代次数，默认20
        learning_rate：学习率，默认0.05
        alpha：L1正则化权重，默认0
        colsample_bynode：节点属性列采样比例，默认0.8
        max_depth： 最大深度，默认5
        """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class AutoRegress(AutoTrain):
    def __init__(self, name="自动回归"):
        self.name = name
        self.pmml = False
        self._model = None
        super().__init__()


class CatboostRegressionTrain(SKTrain, AutoTrain):

    def __init__(self, name="CatboostRegression"):
        self.name = name
        self.pmml = False

    def train_from_sql_pmml(self, **jdata):
        """
        训练 catboost回归训练
        :param jdata: 训练参数json
        :return:
        """
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.model_SQL = SQL(**jdata["modelDBInfo"])

            data_cols = list(jdata['dataColumns'])
            data_cols.extend(list(jdata['labelColumns']))
            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
            data, jdata['dataColumns'] = datasplit(data=data, dataColumns=jdata['dataColumns'])
            features = data[jdata['dataColumns']]
            labels = data[jdata['labelColumns']]

            for k in jdata["modelParams"].keys():
                if jdata["modelParams"][k] == "True":
                    jdata["modelParams"][k] = True
                elif jdata["modelParams"][k] == "False":
                    jdata["modelParams"][k] = False

            jdata["modelParams"].update({"logging_level": "Silent"})

            self._model = CatBoostRegressor(**jdata["modelParams"])

            num_variables = []
            cat_variables = []
            for i in features.columns:
                if features[i].dtype == "bool":
                    features[i] = features[i].astype("str")
                    cat_variables.append(i)
                elif features[i].dtype == "object":
                    cat_variables.append(i)
                else:
                    num_variables.append(i)

            features_numeric = features[num_variables].astype(float)
            features_categories = features[cat_variables]
            features_data = pd.concat([features_numeric, features_categories], axis=1)

            X_train, X_validation, y_train, y_validation = train_test_split(features_data, labels,
                                                                            train_size=jdata['train_size'],
                                                                            random_state=42)
            categorical_features_indices = np.where(features_data.dtypes != np.float)[0]
            train_pool = Pool(X_train, y_train, cat_features=categorical_features_indices)
            validate_pool = Pool(X_validation, y_validation, cat_features=categorical_features_indices)
            self._model.fit(train_pool, eval_set=validate_pool)

            if jdata.get("featureImportances", "0") == "1" or jdata.get("featureImportances", "0") == True:
                feature_im = self.get_importantce()
                feature_im2 = dict(zip(list(jdata['dataColumns']), feature_im))
                self.importantce = {}
                for k in sorted(feature_im2, key=feature_im2.__getitem__, reverse=True):
                    self.importantce[k] = feature_im2[k]
            else:
                self.importantce = {}
            if "modelName" in jdata.keys():
                reMess = self.model_SQL.write_api_model(jdata, self.importantce, self._model, pmml=self.pmml)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importantce, self._model, pmml=self.pmml)
            return reMess

        except KeyError as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            traceback.print_exc()
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed,内存不足'
        except ValueError as e:
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            if e == 'Input X must be non-negative':
                return 'failed, 训练数据中不允许包含负值, 请检查原数据'
            return 'failed,{t}: {e}'.format(t=t, e=e)
        except Exception as e:
            traceback.print_exc()
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)

    def predict(self, **jdata):
        """
        预测 catboost回归预测
        :param jdata: 预测参数json
        :return: result
        """
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.model_SQL = SQL(**jdata["modelDBInfo"])
            modelId = jdata['modelId']

            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(
                #     columns=["predictionResult".upper()])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                features = data[[x.upper() for x in jdata['dataColumns']]]
                features.columns = jdata['dataColumns']
            else:
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(
                #     columns=["predictionResult"])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                features = data[jdata['dataColumns']]

            model_file = self.model_SQL.read_model(modelId)
            model = pickle.loads(model_file)

            num_variables = []
            cat_variables = []
            for i in features.columns:
                if features[i].dtype == "bool":
                    features[i] = features[i].astype("str")
                    cat_variables.append(i)
                elif features[i].dtype == "object":
                    cat_variables.append(i)
                else:
                    num_variables.append(i)

            features_numeric = features[num_variables].astype(float)
            features_categories = features[cat_variables]
            features_data = pd.concat([features_numeric, features_categories], axis=1)

            categorical_features_indices = np.where(features_data.dtypes != np.float)[0]
            features_pool = Pool(features_data, cat_features=categorical_features_indices)
            predict = pd.DataFrame(model.predict(features_pool), columns=['predictionResult'])

            if "predictionResult" in data.columns:
                data["predictionResult"] = predict
            else:
                data["PREDICTIONRESULT"] = predict
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            return reMess

        except Exception as e:
            traceback.print_exc()
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class LightGBMRegressorTrain(SKTrain, AutoTrain):

    def __init__(self, name='LightGBMRegressorTrain'):
        self.name = name
        self.pmml = False

    def train_from_sql_pmml(self, **jdata):
        return self.train(**jdata)

    def train(self, **jdata):
        """
        训练 lightgbm 回归模型
        :param jdata: 训练参数json
        :return:
        """
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.model_SQL = SQL(**jdata["modelDBInfo"])

            data_cols = list(jdata['dataColumns'])
            data_cols.extend(list(jdata['labelColumns']))
            data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
            data, jdata['dataColumns'] = datasplit(data=data, dataColumns=jdata['dataColumns'])
            features = data[jdata['dataColumns']].astype(float)
            labels = data[jdata['labelColumns']].astype(float)

            self._model = LGBMRegressor()
            self._model.set_params(**jdata['modelParams'])
            self._model.fit(features, labels)

            fi = self._model.feature_importances_
            fi_normalize = [x / sum(fi) for x in fi]
            self.importantce = dict(zip(features.columns, fi_normalize))

            if "modelName" in jdata.keys():
                reMess = self.model_SQL.write_api_model(jdata, self.importantce, self._model, pmml=self.pmml)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importantce, self._model, pmml=self.pmml)
            return reMess

        except KeyError as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            traceback.print_exc()
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
            traceback.print_exc()
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def predict(self, **jdata):
        """
        加载lightgbm模型进行预测
        :param jdata:
        :return:
        """
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.model_SQL = SQL(**jdata["modelDBInfo"])

            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(
                #     columns=["predictionResult".upper()])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                features = data[[x.upper() for x in jdata['dataColumns']]]
                features.columns = jdata['dataColumns']
            else:
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(
                #     columns=["predictionResult"])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                features = data[jdata['dataColumns']]
            features = features.astype('float')

            modelId = jdata['modelId']
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            if "predictionResult" in data.columns:
                data["predictionResult"] = model_load.predict(features)
            else:
                data["PREDICTIONRESULT"] = model_load.predict(features)
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)

            return reMess

        except Exception as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}
