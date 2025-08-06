import json
import pickle
import traceback

import numpy as np
import pandas as pd
from keras.models import load_model
from keras.backend import clear_session
from skfuzzy.cluster import cmeans_predict
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from catboost import CatBoostClassifier, Pool
import logger

log = logger.Logger("debug", use_console=True)


class Evaluator:
    def __init__(self, model):
        """
        :param model:  model是直接从数据库中读取的二进制文件 或 str
        """
        self._ARIMA_TYPE = ["ARMAResultsWrapper"]
        self._AUTO_ARIMA_TYPE = ["ARIMA"]
        self._DICT_TYPE = ["dict"]
        self._MUL_ARIMA_TYPE = ["ARIMA", "ARMAResultsWrapper"]
        self._PIPLINE_TYPE = ["PMMLPipeline"]
        self._HoltWintersResultsWrapper_TYPE = ["HoltWintersResultsWrapper"]

        self._PREDICT_LENTH_TYPE = ["ARMAResultsWrapper", "ARIMA", "HoltWintersResultsWrapper"]
        try:
            self._model = pickle.loads(model)
        except Exception as e:
            log.error("模型加载失败", traceback.print_exc())

        if isinstance(self._model, str):
            self._model = json.loads(self._model)
        else:
            pass

    def predict(self, features=None, params=None, time_field=None):
        """
        预测
        :param features:  预测数据
        :param params:   预测参数
        :param time_field: 时间序列预测列名
        :return:  返回预测结果DataFrame
        """
        result = pd.DataFrame()
        if features is None and params is None:
            log.warning("预测失败,数据和参数均为空")
            return result

        if time_field is not None:
            model_type = self._get_model_type(flag_mul=time_field)
        else:
            model_type = self._get_model_type()

        if model_type in self._DICT_TYPE and features is not None:  # cmeans
            if 'params' in self._model.keys():
                result = self._cmeans_predict(features)
            else:
                model=self._model['model']
                categorical_features_indices = np.where(features.dtypes != np.float)[0]
                features_pool = Pool(features, cat_features=categorical_features_indices)
                predict_value = model.predict(features_pool)
                predict_proba = model.predict_proba(features_pool)

                list_proba = []
                for i, value in enumerate(predict_proba):
                    list_proba.append(max(value))
                predict_value = pd.DataFrame(predict_value, columns=['predictionResult'])
                predict_proba = pd.DataFrame(list_proba, columns=['predictionProba'])
                result['predictionResult'] = predict_value['predictionResult']
                result['predictionProba'] = predict_proba['predictionProba']

            return result
            # mul_arima
        elif model_type in self._MUL_ARIMA_TYPE and params is not None and time_field is not None:
            result = self._mul_arima_predict(params, type=model_type, time_field=time_field)
            return result
        elif model_type in self._DICT_TYPE and params is not None:  # keras
            result = self._lstm_predict(params)
            return result
        # arima
        elif model_type in self._ARIMA_TYPE and params is not None:
            result = self._arima_predict(params)
            return result
        elif model_type in self._HoltWintersResultsWrapper_TYPE and params is not None:
            result = self._arima_predict(params)
            return result
        # PMMLpipline生成的模型
        elif model_type in self._PIPLINE_TYPE and features is not None:
            result = self._pipline_predict(features)
            return result

        # auto_arima
        elif model_type in self._AUTO_ARIMA_TYPE and params is not None:
            result = self._auto_arima_predict(params)
            return result

        return result

    def data_split(self, dataset, look_back):
        # 这里的look_back与timestep相同

        dataX, dataY = [], []

        for i in range(len(dataset) - look_back):
            a = dataset[i:(i + look_back)]
            dataX.append(a)
            dataY.append(dataset[i + look_back])
        return np.array(dataX), np.array(dataY)

    def create_dataset2(self, scaler_method, dataset, look_back):
        if scaler_method == "std":
            self.scaler = StandardScaler()
        elif scaler_method == "minmax":
            self.scaler = MinMaxScaler()

        dataset = dataset.reshape(-1, 1)
        dataset = self.scaler.fit_transform(dataset)
        # if self.sava==True:
        #     joblib.dump(self.scaler, os.path.join(self.modeldir,self.scalername))
        dataset = dataset.reshape(-1)
        dataX, dataY = self.data_split(dataset, look_back)

        train_dataX = dataX
        trainY = dataY
        test_dataX = dataset[-look_back:].reshape(1, -1)
        testY = []
        return train_dataX, trainY, test_dataX, testY

    def _lstm_predict(self, params):
        predict = pd.DataFrame()
        try:
            k = int(params.get("k", 1))
            model_path = self._model["model_path"]
            data = np.array(self._model['whole_data'])
            sequence_length = self._model['sequence_length']
            scaler_method = self._model['scaler_method']
            train_dataX, trainY, test_dataX, testY = self.create_dataset2(scaler_method, data, sequence_length)
            # test_dataX = np.array(self._model["test_dataX"]).reshape(1, -1)
            clear_session()
            model = load_model(model_path)
            test_dataY = test_dataX
            for i in range(0, k):
                testX = np.reshape(test_dataX, (test_dataX.shape[0], test_dataX.shape[1], 1))
                Predict = model.predict(testX)
                test_dataY = np.column_stack((test_dataY, Predict))
                test_dataX = test_dataY[:, i + 1:]
            testPredict = test_dataY[:, -k:].reshape(-1)
            testPredict = self.scaler.inverse_transform(testPredict)
            predict = pd.DataFrame(testPredict, columns=["predictionResult"])
            return predict
        except Exception as e:
            log.error('LSTM预测错误', traceback.format_exc())
            return predict

    def _pipline_predict(self, features):
        model_features = self.get_fields().get("features")
        data_columns = features.columns

        data_columns = [x.upper() for x in data_columns]
        model_features = [x.upper for x in model_features]
        try:
            features = pd.DataFrame(features, dtype=np.float)
            features_columns = self._model.active_fields
            features = features[features_columns]
            predict = self._model.predict(features)
        except:
            features = features.values.reshape(features.shape[0])
            predict = self._model.predict(features)
        predict = pd.DataFrame(predict, columns=["predictionResult"])
        return predict

    def _arima_predict(self, params):
        """
        arima 预测,
        :param params:
        :return: 预测结果,单列,DataFrame
        """
        result = pd.DataFrame()
        try:
            k = params.get(self.get_params()[0])
            result = self._model.predict(start=len(self._model.fittedvalues), end=len(self._model.fittedvalues) + k - 1)
            result = pd.DataFrame(result, columns=["predictionResult"])
            result = result.reset_index(drop=True)
            return result
        except Exception as e:
            log.error("预测失败", traceback.format_exc())
            return result

    def _auto_arima_predict(self, params):
        predict = pd.DataFrame()
        try:
            k = params.get(self.get_params()[0])
            predict = self._model.predict(k)
            predict = pd.DataFrame(predict, columns=["predictionResult"])
            return predict
        except Exception as e:
            log.error("预测失败", traceback.format_exc())
            return predict

    def _mul_arima_predict(self, params, type, time_field):
        predict = pd.DataFrame()
        try:
            k = params["k"]
            if type == "ARIMA":
                predict = self._model[time_field].predict(k)
                predict = pd.DataFrame(predict, columns=[time_field])
            elif type == "ARMAResultsWrapper":
                predict = self._model[time_field].predict(start=len(self._model[time_field].fittedvalues),
                                                          end=len(self._model[time_field].fittedvalues) + k - 1)
                predict = pd.DataFrame(predict, columns=[time_field])
                predict = predict.reset_index(drop=True)
            return predict
        except Exception as e:
            log.error("预测失败", traceback.format_exc())
            return predict

    def _cmeans_predict(self, features):
        params = self._model["params"]
        model = self._model["center"]
        predict = pd.DataFrame()

        # 校验数据维度
        features_number_model = self.get_fields().get("features_number")
        features_number_data = features.shape[1]

        if features_number_model != features_number_data:
            log.error("cmeans预测失败,数据维度不匹配")
            raise predict

        features = features.values.T
        u, u0, d, jm, p, fpc = cmeans_predict(
            features,
            model,
            m=params["m"],
            error=params["error"],
            maxiter=params["maxiter"],
            metric=params["metric"],
            init=params["init"],
            seed=params["seed"]
        )
        predict = u.T
        predict_columns = []
        for i in range(predict.shape[1]):
            predict_columns.append("predictionResult" + str(i))
        predict = pd.DataFrame(predict)
        predict.columns = predict_columns
        return predict

    def get_params(self):
        """
        解析模型的参数
        :param model:
        :return: 返回参数列表,
        """
        model_type = self._get_model_type()
        if model_type in self._ARIMA_TYPE or model_type in self._AUTO_ARIMA_TYPE or model_type in self._HoltWintersResultsWrapper_TYPE:  # arima、autoarima 参数为 k 预测长度
            return ['k']
        elif model_type in self._DICT_TYPE:  # keras参数为k
            if "model_path" in self._model.keys():  # keras
                return ['k']
            elif 'center' in self._model.keys():
                return []  # cmeans参数为空
            else:
                mul_model_params = []
                for field in self._model.keys():
                    mul_model_params.append(field)
                return mul_model_params
        else:
            return []

    def _get_model_type(self, flag_mul=None):
        """
        返回模型类型
        :return:
        """
        try:
            if flag_mul is not None:
                model_child = self._model[flag_mul]
                model_type = str(model_child.__class__)[:-2].split("'")[-1].split(".")[-1]
            else:
                model_type = str(self._model.__class__)[:-2].split("'")[-1].split(".")[-1]
            return model_type
        except Exception as e:
            log.error("解析模型类型错误", traceback.format_exc())
            return None

    def get_fields(self):
        """
        解析模型的列
        :return:  返回字典{features:np.array([]),labels:np.array([]),features_number,np.array([])}
        """
        model_type = self._get_model_type()

        if model_type in self._ARIMA_TYPE or model_type in self._HoltWintersResultsWrapper_TYPE:  # arima返回空
            return {
                "features": np.array([]),
                "features_number": np.array([])
            }
        elif model_type in self._DICT_TYPE:  # cmeans 和 keras
            if "model_path" in self._model.keys():  # keras
                fields = {
                    "features": np.array([]),
                    "features_number": np.array([]),
                }
            elif hasattr(self._model, "center"):
                model = self._model["center"]  # cmeans
                features_number = model.shape[1]
                fields = {
                    "features": np.array([]),
                    "labels": np.array([]),
                    "features_number": np.array([features_number])
                }
            elif self._model['model']:
                model=self._model['model']
                fields = {
                    "features": np.array(model.feature_names_),
                    "labels": np.array(self._model['labels']),
                    "features_number": np.array(len(model.feature_names_))
                }
            else:
                fields = {
                    "features": np.array([]),
                    "features_number": np.array([]),
                }
            return fields
        else:  # 使用PMMLpipline训练的模型
            try:
                fields = {
                    "features": self._model.active_fields,
                    "features_number": np.array(len(self._model.active_fields))
                }
                return fields
            except Exception as e:
                log.error("获取字段出错", traceback.format_exc())
                return {
                    "features": np.array([]),
                    "features_number": np.array([])
                }


def dealJson(stateflag="succ", errorcode="", errorinfo=""):
    """
    返回格式化报错语句
    :param stateflag: 状态
    :param errorcode: 错误代码
    :param errorinfo: 错误信息
    :return: dict
    """
    stateInfo = {"state": stateflag}
    delInfo = {"dealInfo": {"code": errorcode, "info": errorinfo}}
    return dict(stateInfo, **delInfo)


if __name__ == '__main__':
    jdata={}
    from sqlserver.sqlserver import SQL

    model = SQL(**jdata["modelDBInfo"]).api_read_model(Id=jdata["Id"])
    evaluator = Evaluator(model)
    print(evaluator.get_params())
    # print(evaluator.get_fields())
    # print(evaluator.predict(params={'k': 10}))
