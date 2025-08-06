from sqlserver.sqlserver import SQL
from sqlserver.sqlserver import datasplit
from sklearn2pmml import PMMLPipeline, sklearn2pmml
from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
import os
import joblib
import warnings
import json
import pickle
from Train.SKTrain import SKTrain
from statsmodels.tsa.seasonal import seasonal_decompose
import traceback
import logger
import numpy as np
from scipy import interpolate
from factor_analyzer import FactorAnalyzer
import pandas_profiling as pp
import threading

log = logger.Logger("debug", use_console=True)
import matplotlib.pyplot as plt

plt.switch_backend('agg')
lock = threading.Lock()


class MulVarOutlierDetection():
    def __init__(self, name='多变量异常值检测'):
        self.name = name

    def train_from_sql_pmml(self, **jdata):  # 次方法即将废除
        return self.outlier_detection(**jdata)

    def outlier_detection(self, **jdata):
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            data = self.data_SQL.read_data(jdata['inputTable'])
            columns = jdata['dataColumns']
            detectionMode = jdata['modelParams']['detectionMode']
            operation = jdata['modelParams']['operation']
            if operation == 'diyReplace': self.diy_padding = jdata['modelParams']['diyPadding']
            if detectionMode == 'diyFormula':
                formula = jdata['modelParams']['formula']
                diy_value = jdata['modelParams']['diyValue']

            unuse_columns = []
            for col in columns:
                try:
                    if self.data_SQL.dbtype!="oracle":
                        data[col] = data[col].apply(pd.to_numeric)  # 仅使用数值字段进行特征值处理
                        columns = [x for x in columns if x not in unuse_columns]
                    else:
                        data[col.upper()] = data[col.upper()].apply(pd.to_numeric)  # 仅使用数值字段进行特征值处理
                        columns = [x.upper() for x in columns if x not in unuse_columns]
                except:
                    unuse_columns.append(col)
                    log.info(f'{col}是非数值字段, 无法检测异常值')

            if detectionMode == 'quartile':
                result = self.quartile_mode(data, columns, operation)
            elif detectionMode == 'diyFormula':
                result = self.diyformula_mode(data, columns, operation, formula, diy_value)

            reMess = self.data_SQL.writemany_predict_result(jdata['inputTable'], result)

            return reMess
        except Exception as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            traceback.print_exc()
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def quartile_mode(self, data, columns, operation):
        """
        基于四分位数处理异常值
        :param data: 需要处理的数据
        :param columns: 需要处理的字段
        :param operation: 处理的方法
        :return: data
        """

        def get_border(col: pd.DataFrame):
            iqr = col.quantile(0.75) - col.quantile(0.25)
            up = col.quantile(0.75) + 3 * iqr
            low = col.quantile(0.25) - 3 * iqr
            return up, low

        def beardReplace(data: pd.DataFrame, columns: list):
            for col in columns:
                up, low = get_border(data[col])
                for i in data[col].index:
                    if data[col][i] > up: data[col][i] = up
                    if data[col][i] < low: data[col][i] = low
            return data

        def meanReplace(data: pd.DataFrame, columns: list):
            for col in columns:
                up, low = get_border(data[col])
                mean = data[col].mean()
                for i in data[col].index:
                    if data[col][i] > up or data[col][i] < low: data[col][i] = mean
            return data

        def diyReplace(data: pd.DataFrame, columns: list):
            for col in columns:
                up, low = get_border(data[col])
                for i in data[col].index:
                    if data[col][i] > up or data[col][i] < low: data[col][i] = self.diy_padding
            return data

        def allOutput(data: pd.DataFrame, columns: list):
            # 新增字段outiles, 如果该行包含异常点,则标记为True,否则为False
            data['outiles'] = 'False'
            for col in columns:
                up, low = get_border(data[col])
                for i in data[col].index:
                    if data[col][i] > up or data[col][i] < low: data['outiles'][i] = 'True'
            return data

        def deleteOutilers(data: pd.DataFrame, columns: list):
            data = allOutput(data, columns)
            result = data[data['outiles'] == 'False'].drop(['outiles'], axis=1)
            return result.reset_index(drop=True)

        def outliersOutput(data: pd.DataFrame, columns: list):
            data = allOutput(data, columns)
            return data.loc[data['outliers'] == 'True'].drop(['outiles'], axis=1)

        dic_operation = {
            'beardReplace': beardReplace,
            'meanReplace': meanReplace,
            'diyReplace': diyReplace,
            'delete': deleteOutilers,
            'outliersOutput': outliersOutput,
            'allOutput': allOutput
        }
        return dic_operation[operation](data, columns)

    def diyformula_mode(self, data, columns, operation, formula, diy_value):

        def is_outlier(num, value, formula):
            # 判断是否为异常点的方法：实际值num formula(操作符) value时是异常点
            # 当是异常点时返回True 否则 返回 False
            if formula == 'lt':
                return num < value
            if formula == 'le':
                return num <= value
            if formula == 'gt':
                return num > value
            if formula == 'ge':
                return num >= value
            if formula == 'eq':
                return num == value

        def meanReplace(data: pd.DataFrame, columns: list):
            for col in columns:
                mean = data[col].means()
                for i in data[col].index:
                    if is_outlier(data[col][i], diy_value, formula): data[col][i] = mean
            return data

        def diyReplace(data: pd.DataFrame, columns: list):
            for col in columns:
                for i in data[col].index:
                    if is_outlier(data[col][i], diy_value, formula): data[col][i] = self.diy_padding
            return data

        def allOutput(data: pd.DataFrame, columns: list):
            # 新增字段outiles, 如果该行包含异常点,则标记为True,否则为False
            data['outiles'] = 'False'
            for col in columns:
                for i in data[col].index:
                    if is_outlier(data[col][i], diy_value, formula): data['outiles'][i] = 'True'
            return data

        def deleteOutilers(data: pd.DataFrame, columns: list):
            data = allOutput(data, columns)
            return data[data['outiles'] == 'False']

        def outliersOutput(data: pd.DataFrame, columns: list):
            data = allOutput(data, columns)
            return data.loc[data['outliers'] == 'True']

        dic_operation = {
            'meanReplace': meanReplace,
            'diyReplace': diyReplace,
            'delete': deleteOutilers,
            'outliersOutput': outliersOutput,
            'allOutput': allOutput
        }

        return dic_operation[operation](data, columns)


class PCAFS(SKTrain):
    def __init__(self, name="PCAFS"):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = True
        self._model = PCA()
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
            # data= self.data_SQL.read_data(table=jdata['inputTable'],reviewData="1")
            # data, jdata['dataColumns']=datasplit(data,jdata['dataColumns'])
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

            self.set_params(**jdata['modelParams'])
            self._pipeline = PMMLPipeline([("SKTrain", self._model)])

            # sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            # if jdata.get("featureImportances","0")=="1"or jdata.get("featureImportances","0")==True:
            #     feature_im=self.get_importantce()
            #     self.importantce=dict(zip(list(jdata['dataColumns']),feature_im))
            predict = self._pipeline.fit_transform(features)
            predict = tuple(map(tuple, predict))
            predict = pd.DataFrame(map(str, predict))
            predict.columns = ["processResult"]
            data["processResult"] = predict

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            if reMess.get("status", "failed") != 'success':
                return reMess.get("message", "Error:数据保存失败")
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)

            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                self.del_file(self.model_dir, self.model_path)
            else:

                # os.remove(self.model_path)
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
            traceback.print_exc()
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def predict(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签

            # data_cols = list(jdata['dataColumns'])
            # data_cols.extend(['rowFlag'])
            # data= self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,reviewData="1")
            """
            yang cheng cheng 
            """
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

            """
            end
            """
            modelId = jdata['modelId']
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            try:
                predict = model_load.transform(features)
            except Exception as e:
                return {"status": "failed", "message": "输入特征列与模型不匹配"}
            predict = tuple(map(tuple, predict))
            predict = pd.DataFrame(map(str, predict))

            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                data['PROCESSRESULT'] = predict
            else:
                data['processResult'] = predict
            # predict_columns=["PCAResult"+str(i) for i in range(predict.shape[1])]
            # predict=pd.DataFrame(predict)
            # predict.columns=predict_columns
            # for i in predict:
            #     if i in data:
            #         data=data.drop(columns=i)
            # predict_all=pd.concat([data,predict],axis=1)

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
            return {"status": "failed", "message": reMess}


class SVDFS(SKTrain):
    def __init__(self, name="SVDFS"):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = True
        self._model = TruncatedSVD()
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

            # data = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols, reviewData="1")
            # data, jdata['dataColumns']=datasplit(data, jdata['dataColumns'])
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

            # 划分为数据和标签

            self.set_params(**jdata['modelParams'])
            # 设置超参

            self._pipeline = PMMLPipeline([("SKTrain", self._model)])

            # sil_coeff = silhouette_score(features, self._model.labels_, metric='euclidean')
            # if jdata.get("featureImportances","0")=="1"or jdata.get("featureImportances","0")==True:
            #     feature_im=self.get_importantce()
            #     self.importantce=dict(zip(list(jdata['dataColumns']),feature_im))
            predict = self._pipeline.fit_transform(features)
            predict = tuple(map(tuple, predict))
            predict = pd.DataFrame(map(str, predict))
            data['processResult'] = predict
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)

            # predict_columns=[]
            # for i in range(predict.shape[1]):
            #     predict_columns.append("SVDResult"+str(i))
            # predict=pd.DataFrame(predict)
            # predict.columns=predict_columns
            # predict_all=pd.concat([data,predict],axis=1)
            # reMess=self.data_SQL.writemany_predict_result(table=jdata['inputTable'],predict=predict_all)
            if reMess.get("status", "failed") != 'success':
                return reMess.get("message", "Error:数据保存失败")
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)

            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                self.del_file(self.model_dir, self.model_path)
            else:

                # os.remove(self.model_path)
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

    def predict(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签

            # data_cols = list(jdata['dataColumns'])
            # data_cols.extend(['rowFlag'])
            # data= self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,reviewData="1")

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

            modelId = jdata['modelId']
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            try:
                predict = model_load.transform(features)
            except Exception as e:
                return {"status": "failed", "message": "输入特征列与模型不匹配"}
            predict = tuple(map(tuple, predict))
            predict = pd.DataFrame(map(str, predict))

            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                data['PROCESSRESULT'] = predict
            else:
                data['processResult'] = predict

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
            return {"status": "failed", "message": reMess}


class str2num(SKTrain):
    def __init__(self, name="str2num"):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = True
        self._model = LabelEncoder()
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

            data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
            data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
            h = jdata['modelParams']["h"]
            d = jdata['modelParams']["d"]
            predict = pd.DataFrame([])

            for k, x in enumerate(jdata['dataColumns']):
                for n, y in enumerate(data.columns):
                    datai = self._Normalized(x)
                    dataj = self._Normalized(data.columns[n])
                    if datai == dataj:
                        features = data[y]
                        trans = self._model.fit_transform(features)
                        predict[x + "_Encoder"] = trans * d + h
            # self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            predict_all = pd.concat([data, predict], axis=1)
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=predict_all)
            if reMess.get("status", "failed") != 'success':
                return reMess.get("message", "Error:数据保存失败")
            # self.model_dir="./models/" + jdata["modelId"]+"/"
            # self._mkdir(self.model_dir)

            # if self.pmml==True:
            #     self.model_path=self.model_dir+ jdata["modelId"]+ ".pmml"
            #     self.save_model_pmml()
            #     reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
            #     # os.remove(self.model_path)
            # else:

            #     # os.remove(self.model_path)
            #     reMess=self.model_SQL.write_model(jdata,self.importantce,self._pipeline,pmml=self.pmml)

            # predict = self._pipeline.predict(features)
            # predict_proba = self._pipeline.predict_proba(features)

            if self.WRITE_PKL == True:
                # 保存pkl模型
                # self._model.columns = features.values.tolist()
                self.save_model(self.model_dir + jdata["modelId"] + ".pkl")
            return reMess.get("status", "failed")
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

        # 归一化处理

    def _Normalized(self, str):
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


class SeasonalDecompose(SKTrain):
    """季节分解组件"""

    def __init__(self, name="SeasonalDecompose"):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = False

    def train_from_sql_pmml(self, **jdata):  # 此方法即将废弃
        return self.decompose(**jdata)

    def decompose(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                self.model_SQL = SQL(**jdata["modelDBInfo"])

            data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")

            decompose_column = self.get_features(data.columns, jdata['dataColumns'])[0]

            model = jdata['modelParams']['model']
            sequence_format = jdata['modelParams']["format"]
            start_date = jdata['modelParams']["start_date"]

            decompose = seasonal_decompose(data[decompose_column].apply(pd.to_numeric), model=model,
                                           freq=12 if sequence_format == 'monthly' else 4, extrapolate_trend=1)

            SEASONAL, TREND, RESID, TIME = '_SEASONAL', '_TREND', '_RESID', '_TIME'
            data[decompose_column + SEASONAL] = pd.Series(decompose.seasonal)
            data[decompose_column + TREND] = pd.Series(decompose.trend)
            data[decompose_column + RESID] = pd.Series(decompose.resid)

            if sequence_format == 'monthly':
                data[decompose_column + TIME] = ['{}-{}'.format(str(x).split('-')[0], str(x).split('-')[1])
                                                 for x in
                                                 pd.date_range(start=start_date, periods=len(data[decompose_column]),
                                                               freq='M')]
            elif sequence_format == 'yearly':
                data[decompose_column + TIME] = ['{}'.format(str(x)) for x in np.arange(int(start_date),
                                                                                        int(start_date) + len(
                                                                                            data[decompose_column]))]
            elif sequence_format == 'daily':
                data[decompose_column + TIME] = [
                    '{}-{}-{}'.format(str(x).split('-')[0], str(x).split('-')[1], str(x).split('-')[2].split(' ')[0])
                    for x in
                    pd.date_range(start=start_date, periods=len(data[decompose_column]))]
            elif sequence_format == 'halfyear':
                trans_map1 = {'01': '06', '02': '12'}
                trans_map2 = {'06': '01', '12': '02'}
                start_date = '{}-{}'.format(start_date.split('-')[0], trans_map1[start_date.split('-')[1]])
                data[decompose_column + TIME] = [
                    '{}-{}'.format(str(x).split('-')[0], trans_map2[str(x).split('-')[1]])
                    for x in pd.date_range(start=start_date, periods=len(data[decompose_column]), freq='6M')
                ]
            elif sequence_format == 'quarter':
                trans_map1 = {'01': '03', '02': '06', '03': '09', '04': '12'}
                trans_map2 = {'03': '01', '06': '02', '09': '03', '12': '04'}
                start_date = '{}-{}'.format(start_date.split('-')[0], trans_map1[start_date.split('-')[1]])
                data[decompose_column + TIME] = [
                    '{}-{}'.format(str(x).split('-')[0], trans_map2[str(x).split('-')[1]])
                    for x in pd.date_range(start=start_date, periods=len(data[decompose_column]), freq='Q-DEC')
                ]

            message = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)

            if message.get("status", "failed") != 'success':
                return message.get("message", "Error:数据保存失败")
            return message.get("status", "failed")
        except KeyError as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed, 内存不足'
        except ValueError as e:
            if 'bounds' in str(e):
                return 'failded, 最大时间为{}超出有效范围, 请规范数据'.format(str(e)[-20:])
            else:
                return 'failded, 该数据无法分解'
        except Exception as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)


class DataSmoothing(SKTrain):
    """ 数据平滑组件 """

    def __init__(self, name='DataSmoothing'):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = False

    def train_from_sql_pmml(self, **jdata):  # 此方法即将废弃, 跳转至该组件主方法
        return self.data_smoothing(**jdata)

    def data_smoothing(self, **jdata):
        """
        主入口 数据平滑
        :param jdata: 用于数据预处理的JSON串
        :return: 数据处理的结果
        """
        try:
            if "dataDBInfo" in jdata.keys():
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                self.model_SQL = SQL(**jdata["modelDBInfo"])

            data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData=1)
            smooth_column = self.get_features(data.columns, jdata['columnSmooth'])[0]
            smooth_method = jdata['modelParams']['smoothMethod']
            result = pd.DataFrame()

            if smooth_method == 'polynomial':
                fineness = jdata['modelParams']['fineness']
                kind = jdata['modelParams']['kind']
                y_new = self.polynomial_smoothing(list(data[smooth_column]), fineness, kind)
            else:
                iterations = jdata['modelParams']['iterations']
                y_new = self.mean5_3_smoothing(data[smooth_column], iterations)

            result[smooth_column] = pd.Series(y_new)
            message = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=result)

            if message.get("status", "failed") != 'success':
                return message.get("message", "Error:数据保存失败")
            return message.get("status", "failed")
        except KeyError as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed, 内存不足'
        except Exception as e:
            traceback.print_exc()
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def polynomial_smoothing(self, data, fineness=3, kind='cubic'):
        """
        多项式平滑
        :param data: 二维数据，包括x,y
        :param fineness: 粒度
        :return: 多项式插值完成后的数据
        """
        if len(data) < 4:
            raise ValueError("数据量不足,至少4条数据")

        x = [x for x in range(1, len(data) + 1)]
        f_linear = interpolate.interp1d(x, data, kind=kind)  # cubic 三次多项式
        x_new = np.linspace(min(x), max(x), len(x) * fineness)
        x_label = [int(x) for x in np.linspace(0, len(x_new) - 1, len(x))]
        dd = dict(zip(x_label, x))
        for x in dd.keys():
            x_new[x] = dd.get(x)

        data_new = f_linear(x_new)
        return data_new

    def mean5_3_smoothing(self, data, iterations):
        """
        五点三次 数据平滑方法
        :param data: 一维数据
        :param iterations: 迭代次数
        :return: 平滑后的数据
        """
        length = len(data)
        if length < 5:
            raise ValueError("数据量不足,至少5条数据")

        a = data
        b = data.copy()
        for i in range(iterations):
            b[0] = (69 * a[0] + 4 * (a[1] + a[3]) - 6 * a[2] - a[4]) / 70
            b[1] = (2 * (a[0] + a[4]) + 27 * a[1] + 12 * a[2] - 8 * a[3]) / 35
            for j in range(2, length - 2):
                b[j] = (-3 * (a[j - 2] + a[j + 2]) + 12 * (a[j - 1] + a[j + 1]) + 17 * a[j]) / 35
            b[length - 2] = (2 * (a[length - 1] + a[length - 5]) + 27 * a[length - 2] + 12 * a[length - 3] - 8 * a[
                length - 4]) / 35
            b[length - 1] = (69 * a[length - 1] + 4 * (a[length - 2] + a[length - 4]) - 6 * a[length - 3] - a[
                length - 5]) / 70
            a = b.copy()
        return a


class Box(SKTrain):
    def __init__(self, name='Box'):
        self.name = name
        self.pmml = False

    def train_from_sql_pmml(self, **jdata):  # 此方法连接serviceEnter, 计划废弃
        return self.box(**jdata)

    def box(self, **jdata):
        """
        分箱的主方法
        使用等宽和等频两种分箱方法进行分箱
        分箱结果回插入原表col_BIN字段中
        :param jdata: 接受的json串
        :return: 返回的json串
        """
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.model_SQL = SQL(**jdata["modelDBInfo"])
            self.table = jdata['inputTable']

            data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData=jdata.get("reviewData", "0"))

            for col in jdata['dataColumns']:
                box_type = jdata['modelParams'][col]['boxType']
                if box_type == 'EqualWidthBox':
                    qf = jdata['modelParams'][col]['qf']
                    if isinstance(qf, int):
                        labels = range(1, qf + 1)
                    elif isinstance(qf, list):
                        labels = range(1, len(qf))

                    if jdata['dataDBInfo']['dbType'] == 'ORACLE':
                        data[col + '_BIN'] = pd.cut(data[col.upper()], qf, labels=labels)
                    else:
                        data[col + '_BIN'] = pd.cut(data[col], qf, labels=labels)
                else:
                    qk = jdata['modelParams'][col]['qk']
                    if isinstance(qk, int):
                        labels = range(1, qk + 1)
                    elif isinstance(qk, list):
                        labels = range(1, len(qk))
                    if jdata['dataDBInfo']['dbType'] == 'ORACLE':
                        data[col + '_BIN'] = pd.qcut(data[col.upper()], qk, labels=labels)
                    else:
                        data[col + '_BIN'] = pd.qcut(data[col], qk, labels=labels)
            aaa = []
            for x in data[col + '_BIN']:
                if str(x) == 'nan': x = 0
                aaa.append(str(x))
                data[col + '_BIN'] = pd.DataFrame(aaa, columns=[col + '_BIN'])
            reMess = self.data_SQL.writemany_predict_result(self.table, data)
            return reMess
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
            traceback.print_exc()
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)


class OneHot(SKTrain):
    """
    one-hot方法 独热编码
    """

    def __init__(self, name='OneHot'):
        self.name = name
        self.pmml = False

    def train_from_sql_pmml(self, **jdata):  # 此方法连接serviceEnter, 计划废弃
        return self.one_hot(**jdata)

    def one_hot(self, **jdata):
        """
        one_hot方法
        1.加载数据
        2.pd.get_dummies() 对指定字段进行编码
        3.拼接processResult字段中
        4.回查数据库, 返回字符串
        """
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.model_SQL = SQL(**jdata["modelDBInfo"])
            self.table = jdata['inputTable']

            data = self.data_SQL.read_data(
                table=jdata['inputTable'],
                reviewData=jdata.get("reviewData", "0")
            )
            if jdata['dataDBInfo']['dbType'] == 'ORACLE':
                result = pd.get_dummies(data, columns=[x.upper() for x in jdata['dataColumns']])
            else:
                result = pd.get_dummies(data, columns=jdata['dataColumns'])

            one_hot = result[[x for x in result.columns if x not in data.columns]].values.tolist()
            for i in range(len(one_hot)):
                one_hot[i] = str(tuple(one_hot[i]))

            data = data[[x for x in data.columns if x != 'processResult' and x != 'processResult'.upper()]]
            data['processResult'] = one_hot
            reMess = self.data_SQL.writemany_predict_result(self.table, data)
            return reMess
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
            traceback.print_exc()
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)


class FactorAnalyzerTrain(SKTrain):
    # 因子分析训练

    def __init__(self, name="FactorAnalyzerTrain"):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = True
        self._model = FactorAnalyzer()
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
            # data= self.data_SQL.read_data(table=jdata['inputTable'],reviewData="1")
            # data, jdata['dataColumns']=datasplit(data,jdata['dataColumns'])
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

            self.set_params(**jdata['modelParams'])
            self._pipeline = PMMLPipeline([("SKTrain", self._model)])
            self._pipeline.fit(features)
            predict = self._pipeline.transform(features)

            if jdata["is_compute_score"] == "N":
                predict = tuple(map(tuple, predict))
                predict = pd.DataFrame(map(str, predict))
                data['processResult'] = predict
            elif jdata["is_compute_score"] == "Y":
                components_var_ratio = self._model.get_factor_variance()
                score = ((components_var_ratio[1] / components_var_ratio[1].sum()) * predict).sum(axis=1)
                # predict=np.concatenate([predict,score.reshape(len(predict),1)],axis=1)

                data['factor_score'] = score.reshape(len(predict), 1)
                data = data.sort_values(by='factor_score', ascending=False).reset_index(drop=True)
                data['factor_rank'] = data.index + 1
                predict = tuple(map(tuple, predict))
                predict = pd.DataFrame(map(str, predict))
                data['processResult'] = predict

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            if reMess.get("status", "failed") != 'success':
                return reMess.get("message", "Error:数据保存失败")
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)

            if self.pmml == True:
                self.model_path = self.model_dir + jdata["modelId"] + ".pmml"
                self.save_model_pmml()
                # reMess=self.model_SQL.write_model(jdata,self.importantce,self.model_path)
                reMess = self.model_SQL.write_all_model(jdata, self.importantce, self.model_path, self._pipeline)
                self.del_file(self.model_dir, self.model_path)
            else:

                # os.remove(self.model_path)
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
            traceback.print_exc()
            return 'failed,{t}: {e}'.format(t=t, e=e)

    def predict(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])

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

            modelId = jdata['modelId']
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            try:
                predict = model_load.transform(features)
            except Exception as e:
                return {"status": "failed", "message": "输入特征列与模型不匹配"}
            predict = tuple(map(tuple, predict))
            predict = pd.DataFrame(map(str, predict))

            if jdata["modelDBInfo"]['dbType'].lower() == "oracle":
                data['PROCESSRESULT'] = predict
            else:
                data['processResult'] = predict

            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            return reMess
        except Exception as e:
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class PandasReport():

    def __init__(self, name='数据分析报告'):
        self.name = name
        self.lock = threading.Lock()

    def train_from_sql_pmml(self, **jdata):
        return self.generate_report(**jdata)

    def generate_report(self, **jdata):
        """
        使用pandas_profiling模块生成数据报告
        :param jdata:
        :return: json
        """
        try:
            self.data_SQL = SQL(**jdata["dataDBInfo"])
            self.table = jdata['inputTable']

            data = self.data_SQL.read_data(
                table=jdata['inputTable'],
                reviewData=jdata.get("reviewData", "0")
            )
            if jdata['dataDBInfo']['dbType'] == 'ORACLE':
                data = data[[x.upper() for x in jdata['dataColumns']]]
            else:
                data = data[[x for x in jdata['dataColumns']]]
            lock.acquire()
            self.report = pp.ProfileReport(data, lazy=False)
            lock.release()

            self.model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'report')
            if os.path.exists(self.model_dir) is False:
                os.makedirs(self.model_dir)
            self.model_path = os.path.join(self.model_dir, jdata['modelId'] + '.html')
            self.report.to_file(self.model_path)
            return "success"
        except MemoryError as e:
            return 'failed,内存不足'
        except Exception as e:
            traceback.print_exc()
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)


class Normalization():
    def __init__(self, name='Normalization'):
        self.name = name
        self.pmml = False

    def train_from_sql_pmml(self, **jdata):  # 此方法即将废弃, 跳转至该组件主方法
        return self.Normalization(**jdata)

    def predict(self, **jdata):
        return self.Normalization(**jdata)

    def Normalization(self, **jdata):
        """
        归一化的主方法
        1.根据行业字段取数
        2.根据输入的数字建立线性方程
        3.按照建立的方程对数据进行转换
        :param jdata: 接受的json串
        :return: 返回的json串
        """
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])

            if jdata["dataDBInfo"]['dbType'].lower() == "oracle":
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                data_cols = jdata['dataColumns']
                year = jdata['year']
            else:
                data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData="1")
                data, jdata['dataColumns'] = datasplit(data, jdata['dataColumns'])
                data_cols = jdata['dataColumns']
                year = jdata['year']
            my_cols = ['ZiChanFuZhaiLv','SuDongBiLv','YingYuXianJinBaoZhangBeiShu','YingShouZhangKuanZhouZhuanLv','DaiXiFuZhaiBiLv',
                       'JingZiChanShouYiLv','YingYeLiRunLv','ZongZiChanBaoChouLv','CunHuoZhouZhuanLv','YingYeShouRuZengZhangLv',
                       'YingYeLiRunZengZhangLv','ZiChanZongEZengZhangLv','ZongZiChanZhouZhuanLv','ZiBenJiLeiLv','ChengBenFeiYongLiRenLv',
                       'ZiBenShouYiLv','BuLiangZiChanBiLv','LiuDongZiChanZhouZhuanLv','ZiChanXianJinHuiShouLv','YiHuoLiXiBeiShu',
                       'XianJinLiuFuZhaiBiLv','HuoYouFuZhaiBiLv','ZiBenBaoZhiZengZhiLv','JiShuTouRuBiLv','LiangJinZhanLiuDongZiJinBiZhong',
                       'ChengBenFeiYongZongEZhanYingYeZongShouRuBiZhong','JingJiZengJiaZhiLv','EBIDALv']
            if sum(data.duplicated(subset='QiYeDaiMa', keep='first')) != 0:
                raise Exception('企业代码中有重复值。请检查!')
            for cols in data_cols:
                if cols not in my_cols:
                    raise Exception('指标项和数据项不匹配,请检查输入数据!')
            link = os.sep
            if year is not None:
                year = str(year)
                df = pd.read_excel(r'reference_documents' + link + 'standard_' + year + '.xlsx')
            if 'excellent' in jdata['standardA']:
                standard1 = '优秀值'
            if 'good' in jdata['standardA']:
                standard1 = '良好值'
            if 'avg' in jdata['standardA']:
                standard1 = '平均值'
            if 'bad' in jdata['standardA']:
                standard1 = '较低值'
            if 'good' in jdata['standardB']:
                standard2 = '良好值'
            if 'avg' in jdata['standardB']:
                standard2 = '平均值'
            if 'bad' in jdata['standardB']:
                standard2 = '较低值'
            if 'worse' in jdata['standardB']:
                standard2 = '较差值'
            standard_point1 = jdata['standardApoint']
            standard_point2 = jdata['standardBpoint']

            j = 0

            for each_col in data_cols:
                data[each_col] = data[each_col].astype('float')
            for i in data['QiYeDaiMa']:
                companydata = data.loc[data['QiYeDaiMa'] == i]
                DuiBiaoHangYe = companydata['DuiBiaoHangYe']
                DuiBiaoHangYe = str(DuiBiaoHangYe)
                DuiBiaoHangYe = DuiBiaoHangYe[5:-35]
                DuiBiaoHangYe = DuiBiaoHangYe.strip()
                if DuiBiaoHangYe in df['行业五级'].values:
                    standard = df.loc[df['行业五级'] == DuiBiaoHangYe]
                if DuiBiaoHangYe in df['行业四级'].values:
                    standard = df.loc[df['行业四级'] == DuiBiaoHangYe]
                    standard = standard[standard[['行业五级']].isnull().T.any()]
                if DuiBiaoHangYe in df['行业三级'].values:
                    standard = df.loc[df['行业三级'] == DuiBiaoHangYe]
                    standard = standard[standard[['行业四级']].isnull().T.any()]
                if DuiBiaoHangYe in df['行业二级'].values:
                    standard = df.loc[df['行业二级'] == DuiBiaoHangYe]
                    standard = standard[standard[['行业三级']].isnull().T.any()]
                if DuiBiaoHangYe in df['行业一级'].values:
                    standard = df.loc[df['行业一级'] == DuiBiaoHangYe]
                    standard = standard[standard[['行业二级']].isnull().T.any()]
                if DuiBiaoHangYe not in df[['行业一级','行业二级','行业三级','行业四级','行业五级']].values:
                    raise Exception('找不到'+DuiBiaoHangYe+'对应的对标行业,请检查输入数据!')
                standard = standard.loc[df['范围'] == '全行业']
                standard_1 = standard.loc[:, ['项目', standard1]]
                standard_1.set_index(["项目"], inplace=True)
                standard_1 = standard_1.T
                standard_2 = standard.loc[:, ['项目', standard2]]
                standard_2.set_index(["项目"], inplace=True)
                standard_2 = standard_2.T
                # 1.资产负债率计算
                if 'ZiChanFuZhaiLv' in data_cols:
                    a1 = (standard_point1 - standard_point2) / (
                            float(standard_1['资产负债率（％）']) / 100 - float(standard_2['资产负债率（％）']) / 100) * (
                                 companydata['ZiChanFuZhaiLv'].astype('float') - float(standard_2['资产负债率（％）']) / 100) + standard_point2
                    if float(a1) > 100:
                        b1 = 100
                    if float(a1) < 0:
                        b1 = 0
                    if float(a1) >= 0 and float(a1) <= 100:
                        b1 = float(a1)
                    data.loc[j, ['ZiChanFuZhaiLv']] = b1

                # 2.速动比率计算
                if 'SuDongBiLv' in data_cols:
                    a2 = (standard_point1 - standard_point2) / (
                            float(standard_1['速动比率（％）']) / 100 - float(standard_2['速动比率（％）']) / 100) * (
                                 float(companydata['SuDongBiLv']) - float(standard_2['速动比率（％）']) / 100) + standard_point2
                    if float(a2) > 100:
                        b2 = 100
                    if float(a2) < 0:
                        b2 = 0
                    if float(a2) >= 0 and float(a2) <= 100:
                        b2 = float(a2)
                    data.loc[j, ['SuDongBiLv']] = b2
                # 3.盈余现金保障倍数计算
                if 'YingYuXianJinBaoZhangBeiShu' in data_cols:
                    a3 = (standard_point1 - standard_point2) / (
                            float(standard_1['盈余现金保障倍数']) - float(standard_2['盈余现金保障倍数'])) * (
                                 float(companydata['YingYuXianJinBaoZhangBeiShu']) - float(
                             standard_2['盈余现金保障倍数'])) + standard_point2
                    if float(a3) > 100:
                        b3 = 100
                    if float(a3) < 0:
                        b3 = 0
                    if float(a3) >= 0 and float(a3) <= 100:
                        b3 = float(a3)
                    data.loc[j, ['YingYuXianJinBaoZhangBeiShu']] = b3
                # 4.应收账款周转率计算
                if 'YingShouZhangKuanZhouZhuanLv' in data_cols:
                    a4 = (standard_point1 - standard_point2) / (
                            float(standard_1['应收账款周转率（次）'])  - float(standard_2['应收账款周转率（次）'])) * (
                                 float(companydata['YingShouZhangKuanZhouZhuanLv']) - float(
                             standard_2['应收账款周转率（次）'])) + standard_point2
                    if float(a4) > 100:
                        b4 = 100
                    if float(a4) < 0:
                        b4 = 0
                    if float(a4) >= 0 and float(a4) <= 100:
                        b4 = float(a4)
                    data.loc[j, ['YingShouZhangKuanZhouZhuanLv']] = b4
                # 5.带息负债比率计算
                if 'DaiXiFuZhaiBiLv' in data_cols:
                    a5 = (standard_point1 - standard_point2) / (
                            float(standard_1['带息负债比率（％）'])/100 - float(standard_2['带息负债比率（％）'])/100) * (
                                 float(companydata['DaiXiFuZhaiBiLv']) - float(
                             standard_2['带息负债比率（％）'])/100) + standard_point2
                    if float(a5) > 100:
                        b5 = 100
                    if float(a5) < 0:
                        b5 = 0
                    if float(a5) >= 0 and float(a5) <= 100:
                        b5 = float(a5)
                    data.loc[j, ['DaiXiFuZhaiBiLv']] = b5
                # 6.净资产收益率计算
                if 'JingZiChanShouYiLv' in data_cols:
                    a6 = (standard_point1 - standard_point2) / (
                            float(standard_1['净资产收益率（％）']) / 100 - float(standard_2['净资产收益率（％）']) / 100) * (
                                 float(companydata['JingZiChanShouYiLv']) - float(
                             standard_2['净资产收益率（％）']) / 100) + standard_point2
                    if float(a6) > 100:
                        b6 = 100
                    if float(a6) < 0:
                        b6 = 0
                    if float(a6) >= 0 and float(a6) <= 100:
                        b6 = float(a6)
                    data.loc[j, ['JingZiChanShouYiLv']] = b6
                # 7.营业利润率
                if 'YingYeLiRunLv' in data_cols:
                    a7 = (standard_point1 - standard_point2) / (
                            float(standard_1['销售（营业）利润率（％）']) / 100 - float(standard_2['销售（营业）利润率（％）']) / 100) * (
                                 float(companydata['YingYeLiRunLv']) - float(
                             standard_2['销售（营业）利润率（％）']) / 100) + standard_point2
                    if float(a7) > 100:
                        b7 = 100
                    if float(a7) < 0:
                        b7 = 0
                    if float(a7) >= 0 and float(a7) <= 100:
                        b7 = float(a7)
                    data.loc[j, ['YingYeLiRunLv']] = b7
                # 8.总资产报酬率
                if 'ZongZiChanBaoChouLv' in data_cols:
                    a8 = (standard_point1 - standard_point2) / (
                            float(standard_1['总资产报酬率（％）']) / 100 - float(standard_2['总资产报酬率（％）']) / 100) * (
                                 float(companydata['ZongZiChanBaoChouLv']) - float(
                             standard_2['总资产报酬率（％）']) / 100) + standard_point2
                    if float(a8) > 100:
                        b8 = 100
                    if float(a8) < 0:
                        b8 = 0
                    if float(a8) >= 0 and float(a8) <= 100:
                        b8 = float(a8)
                    data.loc[j, ['ZongZiChanBaoChouLv']] = b8
                # 9.存货周转率计算
                if 'CunHuoZhouZhuanLv' in data_cols:
                    a9 = (standard_point1 - standard_point2) / (
                            float(standard_1['存货周转率（次）']) - float(standard_2['存货周转率（次）'])) * (
                                 float(companydata['CunHuoZhouZhuanLv']) - float(
                             standard_2['存货周转率（次）'])) + standard_point2
                    if float(a9) > 100:
                        b9 = 100
                    if float(a9) < 0:
                        b9 = 0
                    if float(a9) >= 0 and float(a9) <= 100:
                        b9 = float(a9)
                    data.loc[j, ['CunHuoZhouZhuanLv']] = b9
                # 10.营业收入增长率
                if 'YingYeShouRuZengZhangLv' in data_cols:
                    a10 = (standard_point1 - standard_point2) / (
                            float(standard_1['销售（营业）增长率（％）']) / 100 - float(standard_2['销售（营业）增长率（％）']) / 100) * (
                                  float(companydata['YingYeShouRuZengZhangLv']) - float(
                              standard_2['销售（营业）增长率（％）']) / 100) + standard_point2
                    if float(a10) > 100:
                        b10 = 100
                    if float(a10) < 0:
                        b10 = 0
                    if float(a10) >= 0 and float(a10) <= 100:
                        b10 = float(a10)
                    data.loc[j, ['YingYeShouRuZengZhangLv']] = b10
                # 11.营业利润增长率
                if 'YingYeLiRunZengZhangLv' in data_cols:
                    a11 = (standard_point1 - standard_point2) / (
                            float(standard_1['销售（营业）利润增长率（％）']) / 100 - float(standard_2['销售（营业）利润增长率（％）']) / 100) * (
                                  float(companydata['YingYeLiRunZengZhangLv']) - float(
                              standard_2['销售（营业）利润增长率（％）']) / 100) + standard_point2
                    if float(a11) > 100:
                        b11 = 100
                    if float(a11) < 0:
                        b11 = 0
                    if float(a11) >= 0 and float(a11) <= 100:
                        b11 = float(a11)
                    data.loc[j, ['YingYeLiRunZengZhangLv']] = b11
                # 12资产总额增长率
                if 'ZiChanZongEZengZhangLv' in data_cols:
                    a12 = (standard_point1 - standard_point2) / (
                            float(standard_1['总资产增长率（％）']) / 100 - float(standard_2['总资产增长率（％）']) / 100) * (
                                  float(companydata['ZiChanZongEZengZhangLv']) - float(
                              standard_2['总资产增长率（％）']) / 100) + standard_point2
                    if float(a12) > 100:
                        b12 = 100
                    if float(a12) < 0:
                        b12 = 0
                    if float(a12) >= 0 and float(a12) <= 100:
                        b12 = float(a12)
                    data.loc[j, ['ZiChanZongEZengZhangLv']] = b12
                # 13.资本积累率
                if 'ZiBenJiLeiLv' in data_cols:
                    a13 = (standard_point1 - standard_point2) / (
                            float(standard_1['资本积累率（％）']) / 100 - float(standard_2['资本积累率（％）']) / 100) * (
                                  float(companydata['ZiBenJiLeiLv']) - float(
                              standard_2['资本积累率（％）']) / 100) + standard_point2
                    if float(a13) > 100:
                        b13 = 100
                    if float(a13) < 0:
                        b13 = 0
                    if float(a13) >= 0 and float(a13) <= 100:
                        b13 = float(a13)
                    data.loc[j, ['ZiBenJiLeiLv']] = b13
                # 14.总资产周转率
                if 'ZongZiChanZhouZhuanLv' in data_cols:
                    a14 = (standard_point1 - standard_point2) / (
                            float(standard_1['总资产周转率（次）']) - float(standard_2['总资产周转率（次）'])) * (
                                  float(companydata['ZongZiChanZhouZhuanLv']) - float(
                              standard_2['总资产周转率（次）'])) + standard_point2
                    if float(a14) > 100:
                        b14 = 100
                    if float(a14) < 0:
                        b14 = 0
                    if float(a14) >= 0 and float(a14) <= 100:
                        b14 = float(a14)
                    data.loc[j, ['ZongZiChanZhouZhuanLv']] = b14
                # 15.成本费用利润率
                if 'ChengBenFeiYongLiRenLv' in data_cols:
                    a15 = (standard_point1 - standard_point2) / (
                            float(standard_1['成本费用利润率（％）']) / 100 - float(standard_2['成本费用利润率（％）']) / 100) * (
                                  float(companydata['ChengBenFeiYongLiRenLv']) - float(
                              standard_2['成本费用利润率（％）']) / 100) + standard_point2
                    if float(a15) > 100:
                        b15 = 100
                    if float(a15) < 0:
                        b15 = 0
                    if float(a15) >= 0 and float(a15) <= 100:
                        b15 = float(a15)
                    data.loc[j, ['ChengBenFeiYongLiRenLv']] = b15
                # 16.资本收益率
                if 'ZiBenShouYiLv' in data_cols:
                    a16 = (standard_point1 - standard_point2) / (
                            float(standard_1['资本收益率（％）']) / 100 - float(standard_2['资本收益率（％）']) / 100) * (
                                  float(companydata['ZiBenShouYiLv']) - float(
                              standard_2['资本收益率（％）']) / 100) + standard_point2
                    if float(a16) > 100:
                        b16 = 100
                    if float(a16) < 0:
                        b16 = 0
                    if float(a16) >= 0 and float(a16) <= 100:
                        b16 = float(a16)
                    data.loc[j, ['ZiBenShouYiLv']] = b16
                # 17.不良资产比率
                if 'BuLiangZiChanBiLv' in data_cols:
                    a17 = (standard_point1 - standard_point2) / (
                            float(standard_1['不良资产比率（％）']) / 100 - float(standard_2['不良资产比率（％）']) / 100) * (
                                  float(companydata['BuLiangZiChanBiLv']) - float(
                              standard_2['不良资产比率（％）']) / 100) + standard_point2
                    if float(a17) > 100:
                        b17 = 100
                    if float(a17) < 0:
                        b17 = 0
                    if float(a17) >= 0 and float(a17) <= 100:
                        b17 = float(a17)
                    data.loc[j, ['BuLiangZiChanBiLv']] = b17
                # 18.流动资产周转率
                if 'LiuDongZiChanZhouZhuanLv' in data_cols:
                    a18 = (standard_point1 - standard_point2) / (
                            float(standard_1['流动资产周转率（次）']) - float(standard_2['流动资产周转率（次）'])) * (
                                  float(companydata['LiuDongZiChanZhouZhuanLv']) - float(
                              standard_2['流动资产周转率（次）'])) + standard_point2
                    if float(a18) > 100:
                        b18 = 100
                    if float(a18) < 0:
                        b18 = 0
                    if float(a18) >= 0 and float(a18) <= 100:
                        b18 = float(a18)
                    data.loc[j, ['LiuDongZiChanZhouZhuanLv']] = b18
                # 19.资产现金回收率
                if 'ZiChanXianJinHuiShouLv' in data_cols:
                    a19 = (standard_point1 - standard_point2) / (
                            float(standard_1['资产现金回收率（％）']) / 100 - float(standard_2['资产现金回收率（％）']) / 100) * (
                                  float(companydata['ZiChanXianJinHuiShouLv']) - float(
                              standard_2['资产现金回收率（％）']) / 100) + standard_point2
                    if float(a19) > 100:
                        b19 = 100
                    if float(a19) < 0:
                        b19 = 0
                    if float(a19) >= 0 and float(a19) <= 100:
                        b19 = float(a19)
                    data.loc[j, ['ZiChanXianJinHuiShouLv']] = b19
                # 20.已获利息倍数
                if 'YiHuoLiXiBeiShu' in data_cols:
                    a20 = (standard_point1 - standard_point2) / (
                            float(standard_1['已获利息倍数']) - float(standard_2['已获利息倍数'])) * (
                                  float(companydata['YiHuoLiXiBeiShu']) - float(
                              standard_2['已获利息倍数'])) + standard_point2
                    if float(a20) > 100:
                        b20 = 100
                    if float(a20) < 0:
                        b20 = 0
                    if float(a20) >= 0 and float(a20) <= 100:
                        b20 = float(a20)
                    data.loc[j, ['YiHuoLiXiBeiShu']] = b20
                # 21.现金流动负债比率
                if 'XianJinLiuFuZhaiBiLv' in data_cols:
                    a21 = (standard_point1 - standard_point2) / (
                            float(standard_1['现金流动负债比率（％）']) / 100 - float(standard_2['现金流动负债比率（％）']) / 100) * (
                                  float(companydata['XianJinLiuFuZhaiBiLv']) - float(
                              standard_2['现金流动负债比率（％）']) / 100) + standard_point2
                    if float(a21) > 100:
                        b21 = 100
                    if float(a21) < 0:
                        b21 = 0
                    if float(a21) >= 0 and float(a21) <= 100:
                        b21 = float(a21)
                    data.loc[j, ['XianJinLiuFuZhaiBiLv']] = b21
                # 22.或有负债比率
                if 'HuoYouFuZhaiBiLv' in data_cols:
                    a22 = (standard_point1 - standard_point2) / (
                            float(standard_1['或有负债比率（％）']) / 100 - float(standard_2['或有负债比率（％）']) / 100) * (
                                  float(companydata['HuoYouFuZhaiBiLv']) - float(
                              standard_2['或有负债比率（％）']) / 100) + standard_point2
                    if float(a22) > 100:
                        b22 = 100
                    if float(a22) < 0:
                        b22 = 0
                    if float(a22) >= 0 and float(a22) <= 100:
                        b22 = float(a22)
                    data.loc[j, ['HuoYouFuZhaiBiLv']] = b22
                # 23.资本保值增值率
                if 'ZiBenBaoZhiZengZhiLv' in data_cols:
                    a23 = (standard_point1 - standard_point2) / (
                            float(standard_1['资本保值增值率（％）']) / 100 - float(standard_2['资本保值增值率（％）']) / 100) * (
                                  float(companydata['ZiBenBaoZhiZengZhiLv']) - float(
                              standard_2['资本保值增值率（％）']) / 100) + standard_point2
                    if float(a23) > 100:
                        b23 = 100
                    if float(a23) < 0:
                        b23 = 0
                    if float(a23) >= 0 and float(a23) <= 100:
                        b23 = float(a23)
                    data.loc[j, ['ZiBenBaoZhiZengZhiLv']] = b23
                # 24.技术投入比率
                if 'JiShuTouRuBiLv' in data_cols:
                    a24 = (standard_point1 - standard_point2) / (
                            float(standard_1['技术投入比率（％）']) / 100 - float(standard_2['技术投入比率（％）']) / 100) * (
                                  float(companydata['JiShuTouRuBiLv']) - float(
                              standard_2['技术投入比率（％）']) / 100) + standard_point2
                    if float(a24) > 100:
                        b24 = 100
                    if float(a24) < 0:
                        b24 = 0
                    if float(a24) >= 0 and float(a24) <= 100:
                        b24 = float(a24)
                    data.loc[j, ['JiShuTouRuBiLv']] = b24
                # 25.两金占流动资金比重
                if 'LiangJinZhanLiuDongZiJinBiZhong' in data_cols:
                    a25 = (standard_point1 - standard_point2) / (
                            float(standard_1['两金占流动资产比重（％）']) / 100 - float(standard_2['两金占流动资产比重（％）']) / 100) * (
                                  float(companydata['LiangJinZhanLiuDongZiJinBiZhong']) - float(
                              standard_2['两金占流动资产比重（％）']) / 100) + standard_point2
                    if float(a25) > 100:
                        b25 = 100
                    if float(a25) < 0:
                        b25 = 0
                    if float(a25) >= 0 and float(a25) <= 100:
                        b25 = float(a25)
                    data.loc[j, ['LiangJinZhanLiuDongZiJinBiZhong']] = b25
                # 26.成本费用总额占营业总收入比重
                if 'ChengBenFeiYongZongEZhanYingYeZongShouRuBiZhong' in data_cols:
                    a26 = (standard_point1 - standard_point2) / (
                            float(standard_1['成本费用总额占营业总收入比重（％）']) / 100 - float(
                        standard_2['成本费用总额占营业总收入比重（％）']) / 100) * (
                                  float(companydata['ChengBenFeiYongZongEZhanYingYeZongShouRuBiZhong']) - float(
                              standard_2['成本费用总额占营业总收入比重（％）']) / 100) + standard_point2
                    if float(a26) > 100:
                        b26 = 100
                    if float(a26) < 0:
                        b26 = 0
                    if float(a26) >= 0 and float(a26) <= 100:
                        b26 = float(a26)
                    data.loc[j, ['ChengBenFeiYongZongEZhanYingYeZongShouRuBiZhong']] = b26
                # 27.经济增加值率
                if 'JingJiZengJiaZhiLv' in data_cols:
                    a27 = (standard_point1 - standard_point2) / (
                            float(standard_1['经济增加值率（％）']) / 100 - float(standard_2['经济增加值率（％）']) / 100) * (
                                  float(companydata['JingJiZengJiaZhiLv']) - float(
                              standard_2['经济增加值率（％）']) / 100) + standard_point2
                    if float(a27) > 100:
                        b27 = 100
                    if float(a27) < 0:
                        b27 = 0
                    if float(a27) >= 0 and float(a27) <= 100:
                        b27 = float(a27)
                    data.loc[j, ['JingJiZengJiaZhiLv']] = b27
                # 28.EBITDA率
                if 'EBIDALv' in data_cols:
                    a28 = (standard_point1 - standard_point2) / (
                            float(standard_1['EBITDA率（％）']) / 100 - float(standard_2['EBITDA率（％）']) / 100) * (
                                  float(companydata['EBIDALv']) - float(
                              standard_2['EBITDA率（％）']) / 100) + standard_point2
                    if float(a28) > 100:
                        b28 = 100
                    if float(a28) < 0:
                        b28 = 0
                    if float(a28) >= 0 and float(a28) <= 100:
                        b28 = float(a28)
                    data.loc[j, ['EBIDALv']] = b28
                j = j + 1
            reMess = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=data)
            return reMess
        except MemoryError as e:
            return 'failed,内存不足'
        except FileNotFoundError as e:
            return 'failed,找不到该路径下的文件'
        except KeyError as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except Exception as e:
            traceback.print_exc()
            t = str(type(e)).split("'")[-2]
            e = str(e).replace('"', "'")
            return {'status': t,'error':e}

class WeightedScore():
    '''

    加权得分组件
    待处理得分为x_1,x_2,x_3...
    对应权重为w_1,w_2,w_3...
    计算公式 result = (w_1*x_1+w_2*x_2+w_3*x_3...)/(w_1+w_2+w_3..)
    湖南国资委企业各个管理维度得分计算

    '''
    def __init__(self,name='加权得分'):
        self.name = name
        self.pmml = False
        self.WRITE_PKL = False

    def train_from_sql_pmml(self,**jdata):
        return self.data_weightedscore(**jdata)

    def data_weightedscore(self,**jdata):
        """
                主入口 加权得分
                :param jdata: 用于数据预处理的JSON串
                :return: 数据处理的结果
        """
        try:
            if "dataDBInfo" in jdata.keys():
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            data = self.data_SQL.read_data(table=jdata['inputTable'], reviewData=1)
            #data = data[0]
            result = data

            for each_col in data.columns:
                try:
                    data[each_col] = data[each_col].astype('float')
                except:
                    pass


            for col in jdata['dataColumns']: #检查是否列明齐全
                col_im = col + '_im'
                if jdata['dataDBInfo']['dbType'] == 'ORACLE':
                    if col_im.upper() not in data.columns.values:
                        raise Exception("缺少 %s 列的变量重要性或 %s 变量重要性列名不符合要求，请检查输入"%(col,col))
                else :
                    if col_im not in data.columns.values:
                        raise Exception("缺少 %s 列的变量重要性或 %s 变量重要性列名不符合要求，请检查输入"%(col,col))
            dimension_group = jdata['modelParams']
            for group in dimension_group.keys():
                col_name = jdata['modelParams'][group]
                sum = 0
                wsum = 0
                for col in col_name:
                    w = col+ '_im'
                    if jdata['dataDBInfo']['dbType'] == 'ORACLE':
                        sum += data[col.upper()] * data[w.upper()]
                        wsum += data[w.upper()]
                    else:
                        sum += data[col]*data[w]
                        wsum += data[w]
                sum = sum/wsum
                result[group+'_SCORE'] = pd.Series(sum)
            message = self.data_SQL.writemany_predict_result(table=jdata['inputTable'], predict=result)

            if message.get("status", "failed") != 'success':
                return message.get("message", "Error:数据保存失败")
            return message.get("status", "failed")
        except KeyError as e:
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except MemoryError as e:
            return 'failed, 内存不足'
        except Exception as e:
            traceback.print_exc()
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed,{t}: {e}'.format(t=t, e=e)