#!/usr/bin/env python
# -*- coding:utf-8 -*-
import copy
import os
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost.sklearn import XGBClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from lightgbm.sklearn import LGBMClassifier
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from Train.AutoTrain import AutoTrain
from Train.SKTrain import SKTrain
from sqlserver.sqlserver import SQL, datasplit

import json as js
import pickle
import traceback
import logger
log = logger.Logger("debug", use_console=True)

class DecisionTreeTrain(SKTrain, AutoTrain):
    def __init__(self, name="决策树"):
        self.name = name
        self.pmml = True
        self._model = DecisionTreeClassifier()
        super().__init__()

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        params = self._model.get_params(deep=True)

        if 'min_samples_split' in jdata.keys():
            jdata.update({'min_samples_leaf': jdata['min_samples_split']})
            jdata.pop('min_samples_split')
        super().set_params(**jdata)

    def get_importantce(self):
        # with open( 'tree.dot','w') as f:
        #     f=export_graphviz(self._model,out_file=f)
        # dot_data = StringIO()  
        # tree.export_graphviz(self._model, out_file=dot_data)   
        # graph = pydotplus.graph_from_dot_data(dot_data.getvalue())   
        # graph.write_png("out.png")  #当前文件夹生成out.png

        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class LogisticRegressionTrain(SKTrain, AutoTrain):
    def __init__(self, name="逻辑回归"):
        self.name = name
        self.pmml = True
        self._model = LogisticRegression()
        super().__init__()
        """
        可选参数：penalty：惩罚函数类型（字符型，'l1'或'l2'，默认为'l2'）
                max_iter：最大迭代次数（整数型，默认100）
                C：正则化参数（值越小正则力度越大，浮点型，默认1））
                tol：收敛容差（浮点型，默认1e-4）
        :return:
        """


class RandomForestTrain(SKTrain, AutoTrain):
    def __init__(self, name="随机森林"):
        self.name = name
        self.pmml = True
        self._model = RandomForestClassifier()
        super().__init__()
        """
        可选参数：n_estimators：决策树个数（整数型，默认10）
                max_depth：最大深度（整数型，默认None）
                criterion：信息度量方式（字符型，‘gini’或'entropy'，默认'gini'）
                max_features：特征选择方法（整数，浮点或字符型，‘auto’或'sqrt'或'log2'或None，默认'auto'）
                random_state：随机数生成器（整数型，默认0）
        :return:
        """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class GradientBoostingCTrain(SKTrain, AutoTrain):
    def __init__(self, name="梯度提升决策树"):
        self.name = name
        self.pmml = False
        self._model = GradientBoostingClassifier()
        super().__init__()
        """
        可选参数：n_estimators：决策树个数（整数型，默认100）
                max_depth：最大深度（整数型，默认3）
                learning_rate：学习速率（浮点型，默认 0.1）
                random_state：随机数生成器（整数型，默认None）
        :return:
        """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class MLPTrain(SKTrain, AutoTrain):
    def __init__(self, name="神经网络"):
        self.name = name
        self.pmml = False
        self._model = MLPClassifier()

        super().__init__()
        """
        可选参数：Activation：激活函数（字符型，'identity', 'logistic', 'tanh', 'relu'，默认'relu'）
                learning_rate_init：学习速率（浮点型，默认0.001）
                hidden_layer_sizes：隐层大小（tuple，默认(100,)）

        """

    def set_params(self, **jdata):
        learning_rate_init = jdata.pop("learning_rate")
        jdata.update({"learning_rate_init": learning_rate_init})
        jdata.update({'hidden_layer_sizes': tuple(jdata['hidden_layer_sizes'])})

        super().set_params(**jdata)


class LinearDATrain(SKTrain, AutoTrain):
    def __init__(self, name="线性判别"):
        self.name = name
        self.pmml = True
        self._model = LinearDiscriminantAnalysis()
        super().__init__()


class SVMTrain(SKTrain, AutoTrain):
    def __init__(self, name="SVM"):
        self.name = name
        self.pmml = True
        self._model = SVC()
        super().__init__()
        """
        可选参数：C：惩罚系数（浮点型，默认1.0）
                Kernel：核函数（字符型，'linear', 'poly', 'rbf', 'sigmoid', 'precomputed' or a callable，默认‘rbf’）
                probability:是否启用概率估计（整型，0或1）
                random_state：随机数生成器（整数型，默认0）
                gamma：核函数系数，只对‘rbf’,‘poly’,‘sigmod’有效（浮点型， 默认为auto）                     
        :return:
        """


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


            need_proba = model_load._final_estimator.probability

            if need_proba==1 or need_proba=="Ture":

                predict_proba = model_load.predict_proba(features)
                list_proba = predict_proba[:, 0]

                predict_proba0 = pd.DataFrame(list_proba, columns=['predictProba_0'])
                data['predictProba_0'] = predict_proba0

                proba_col = predict_proba.shape[1]
                proba_columns = []
                for i in range(proba_col):
                    proba_columns.append("predictProba" + "_" + str(i))
                predict_proba = pd.DataFrame(predict_proba, columns=proba_columns)
                # proba_label=",".join(str(i) for i in proba_columns)

                data['predictProba'] = predict_proba[proba_columns[0]].map(str)
                for column in proba_columns[1:]:
                    data['predictProba'] = data['predictProba'] + "," + predict_proba[column].map(str)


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
            traceback.print_exc()
            log.error("错误信息: {e}".format(e=e))
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class KNNTrain(SKTrain, AutoTrain):
    def __init__(self, name="KNN"):
        self.name = name
        self.pmml = True
        self._model = KNeighborsClassifier()
        super().__init__()
        """
        可选参数：n_neighbors：最近邻个数（整数型，默认5）
                p：距离度量方式（整数型，1 = 曼哈顿距离，2=欧几里得距离，默认2）
        :return:
        """

    def examination(self, jdata, max_k):
        if jdata['modelParams']['n_neighbors'] < 2 or jdata['modelParams']['n_neighbors'] > max_k - 1:
            raise ValueError("最近邻个数取值范围应在[2,样本总数目-1]范围内")


class XGradientBoostingTrain(SKTrain, AutoTrain):
    def __init__(self, name="Xgboost"):
        self.name = name
        self.pmml = True
        self._model = XGBClassifier()
        super().__init__()

        """
        可选参数：Max_depth：最大深度（整数型，默认3）
                Learning_rate：学习速率（浮点型，默认 0.1）
                n_estimators：最大迭代次数（整数型，默认100）
                random_state：随机数生成器（整数型，默认0）
                reg_alpha：L1正则化系数（浮点型，默认0）
                reg_lambda：L2正则化系数（浮点型，默认1）
        :return:
        """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)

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


            feature_importance=self.model_SQL.read_feature_info(modelId)

            model_load = pickle.loads(model)

            predict = model_load.predict(features)
            # reMess=self.data_SQL.write_predict_result(table=jdata['inputTable'],predict=predict)
            predict = pd.DataFrame(predict)
            predict.columns = ["predictionResult"]

            if "predictionResult" in data.columns:
                data["predictionResult"] = predict
            else:
                data["PREDICTIONRESULT"] = predict


            """
            概率部分 
            """

            predict_proba = model_load.predict_proba(features)
            list_proba = predict_proba[:, 0]

            predict_proba0=pd.DataFrame(list_proba,columns=['predictProba_0'])
            data['predictProba_0'] = predict_proba0


            proba_col=predict_proba.shape[1]
            proba_columns=[]
            for i in range(proba_col):
                proba_columns.append("predictProba"+"_"+str(i))
            predict_proba = pd.DataFrame(predict_proba, columns=proba_columns)
            # proba_label=",".join(str(i) for i in proba_columns)


            data['predictProba'] = predict_proba[proba_columns[0]].map(str)
            for column in proba_columns[1:]:
                data['predictProba']=data['predictProba']+","+predict_proba[column].map(str)



            """
            特征重要性部分 
            """
            feature_im_dict= js.loads(feature_importance)
            """feature_im_newname = [key+"_im" for key in feature_im_dict]
            if jdata["dataDBInfo"]['dbType'].lower() == "oracle":
                feature_im_newname = [key + "_IM" for key in feature_im_dict]"""
            feature_im_newname = [key + "_IM" for key in feature_im_dict]
            feature_value = []

            for value in feature_im_dict.values():
                feature_value.append(value)

            num_of_row=data.shape[0]
            num_of_col=len(feature_value)

            value_data=np.array(feature_value*num_of_row).reshape(num_of_row,num_of_col)
            feature_im_out=pd.DataFrame(value_data, columns=feature_im_newname)

            # data=data.join(predict_proba)

            data=data.join(feature_im_out)

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)

            return reMess
        except Exception as e:
            traceback.print_exc()
            log.error("错误信息: {e}".format(e=e))
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}



class AdaBoostTrain(SKTrain, AutoTrain):
    def __init__(self, name="Adaboost"):
        self.name = name
        self.pmml = False
        self._model = AdaBoostClassifier()
        super().__init__()
        """
        可选参数： n_estimators：分类器个数（整数型，默认50）
                 learning_rate：学习效率（浮点型，默认1）
        :return:
        """

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)


class AutoClassificationTrain(AutoTrain):
    def __init__(self, name="AutoClassification"):
        self.name = name
        self.pmml = True
        self._models = None
        super().__init__()
        """
        可选参数： n_estimators：分类器个数（整数型，默认50）
                 learning_rate：学习效率（浮点型，默认1）
        :return:
        """


class NavieByesClassificationTrain(SKTrain, AutoTrain):
    """
    Author: yangchch
    """

    def __init__(self, name='NavieByesClassification'):
        self.name = name
        self.pmml = False
        """
        三种模型：GaussianNB, MultinomialNB, BernoulliNB
        一个参数：alpha
        """

    def train_from_sql_pmml(self, **jdata):
        """
        训练 朴素贝叶斯模型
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
            labels = data[jdata['labelColumns']]

            if jdata['modelParams']['distribution'] == 'MultinomialNB':
                self._model = MultinomialNB(jdata['modelParams']['alpha'])
            elif jdata['modelParams']['distribution'] == 'BernoulliNB':
                self._model = BernoulliNB(jdata['modelParams']['alpha'])
            else:
                self._model = GaussianNB()

            self._model.fit(features, labels)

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

    def predict(self, **jdata):
        """
        预测 朴素贝叶斯结果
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

            features = features.astype(float)

            model_file = self.model_SQL.read_model(modelId)
            model = pickle.loads(model_file)
            predict = pd.DataFrame(model.predict(features), columns=['predictionResult'])

            if "predictionResult" in data.columns:
                data["predictionResult"] = predict
            else:
                data["PREDICTIONRESULT"] = predict

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)

            reMess['message'] = '预测结果已保存至表{}'.format(jdata['inputTable'])
            return reMess

        except Exception as e:
            traceback.print_exc()
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class LightGBMClassifierTrain(SKTrain, AutoTrain):

    def __init__(self, name='LightGBMClassifier'):
        self.name = name
        self.pmml = False

    def train_from_sql_pmml(self, **jdata):
        return self.train(**jdata)

    def train(self, **jdata):
        """
        训练 lightgbm分类模型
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
            labels = data[jdata['labelColumns']]

            self._model = LGBMClassifier()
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


class CatboostClassificationTrain(SKTrain, AutoTrain):

    def __init__(self, name="CatboostClassification"):
        self.name = name
        self.pmml = False

    def train_from_sql_pmml(self, **jdata):
        """
        训练 catboost分类训练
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
            labels_unique = list(np.unique(labels))
            if len(labels_unique) == 2:
                labels_2 = labels.replace({labels_unique[0]: 0, labels_unique[1]: 1})
            else:
                labels_2 = labels

            for k in jdata["modelParams"].keys():
                if jdata["modelParams"][k] == "True":
                    jdata["modelParams"][k] = True
                elif jdata["modelParams"][k] == "False":
                    jdata["modelParams"][k] = False

            jdata["modelParams"].update({"logging_level": "Silent"})

            self._model = CatBoostClassifier(**jdata["modelParams"])
            X_train, X_validation, y_train, y_validation = train_test_split(features, labels_2,
                                                                            train_size=jdata['train_size'],
                                                                            random_state=42)
            categorical_features_indices = np.where(features.dtypes != np.float)[0]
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
            result = {"model": self._model, "labels": labels_unique}
            if "modelName" in jdata.keys():
                reMess = self.model_SQL.write_api_model(jdata, self.importantce, result, pmml=self.pmml)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importantce, result, pmml=self.pmml)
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

            if e.split(":")[-1] == ' Target with classes must contain only 2 unique values for binary classification':
                return "此分类问题为多分类问题，损失函数请选择MultiClass or MultiClassOneVsAll"
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def get_importantce(self):
        return self._model.feature_importances_ / np.sum(self._model.feature_importances_)

    def predict(self, **jdata):
        """
        预测 catboost分类预测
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

                data_copy= copy.deepcopy(data)
                data_copy.columns=data_copy.columns.map(lambda x: x.upper())
                features = data_copy[[x.upper() for x in jdata['dataColumns']]]
                features.columns = jdata['dataColumns']
            else:
                # data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1").drop(
                #     columns=["predictionResult"])
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                features = data[jdata['dataColumns']]

            model_file = self.model_SQL.read_model(modelId)
            model_result = pickle.loads(model_file)
            model = model_result["model"]
            categorical_features_indices = np.where(features.dtypes != np.float)[0]
            features_pool = Pool(features, cat_features=categorical_features_indices)
            predict_value = model.predict(features_pool)
            predict_proba = model.predict_proba(features_pool)
            list_proba=[]
            for i, value in enumerate(predict_proba):
                list_proba.append(max(value))
            predict_value = pd.DataFrame(predict_value, columns=['predictionResult'])
            predict_proba = pd.DataFrame(list_proba, columns=['predictionProba'])
            data['predictionResult'] = predict_value
            data['predictionProba'] = predict_proba
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            return reMess

        except Exception as e:
            traceback.print_exc()
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}
