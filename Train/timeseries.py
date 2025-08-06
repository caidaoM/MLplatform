import json
import os
import pickle

import joblib
import numpy as np
import pandas as pd
from pyramid.arima import auto_arima
from statsmodels.tsa.arima_model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

from sqlserver.sqlserver import SQL
from sqlserver.sqlserver import datasplit
import traceback
from numpy import mean
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox


class statimeseries:
    def __init__(self):
        self.WRITE_PKL = True
        self.importantce = {}
        # 是否保存pkl模型，1：保存，0：不保存

    def data_read(self, **jdata):
        if "dataDBInfo" in jdata.keys():
            # 查询入参是否包含"dataDBInfo"
            self.data_SQL = SQL(**jdata["dataDBInfo"])

            # 划分为数据和标签
        data_cols = list(jdata['dataColumns'])
        # data_cols.extend(list(jdata['labelColumns']))
        features = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
        features, jdata['dataColumns'] = datasplit(features, jdata['dataColumns'])
        features = np.array(features)
        features = features.reshape(features.shape[0])
        if features.dtype == 'O':
            features = features.astype(np.float64)
        self.features = pd.Series(features)

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        params = self.params_dict
        for k, v in jdata.items():
            if k not in params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
            else:
                if v == "None":
                    v = None
                self.params_dict[k] = v

    def train_from_sql_pmml(self, **jdata):
        """
        主要方法
        训练模型并将模型保存
        :param jdata: 入参，json
        :return:是否成功
        """
        if "modelDBInfo" in jdata.keys():
            # 查询入参是否包含"dataDBInfo"
            self.model_SQL = SQL(**jdata["modelDBInfo"])
        if "modelName" in jdata.keys():
            reMess = self.model_SQL.write_api_model(jdata, self.importantce, self._model_fited, pmml=False)
        else:
            reMess = self.model_SQL.write_model(jdata, self.importantce, self._model_fited, pmml=False)

        if self.WRITE_PKL == True:
            # 保存pkl模型
            self.model_dir = "./models/" + jdata["modelId"] + "/"
            self._mkdir(self.model_dir)
            joblib.dump(self._model_fited, self.model_dir + jdata["modelId"] + ".pkl")
        return reMess

    def _mkdir(self, path):
        """
        创建文件夹(保存pkl模型时使用)
        :param path: 创建路径 str(需要是合法路径)
        :return:
        """
        if not os.path.exists(path):
            os.makedirs(path)


class ExponentialSmoothings(statimeseries):
    def __init__(self, name="指数平滑"):
        self.name = name
        self.pmml = False
        self.params_dict = {"seasonal_periods": 12, "exponent": "ExponentialSmoothing", "smoothing_level": None,
                            "smoothing_slope": None, "smoothing_seasonal": None}
        super().__init__()

    def train_from_sql_pmml(self, **jdata):
        try:
            super().data_read(**jdata)
            super().set_params(**jdata["modelParams"])
            exponent = self.params_dict["exponent"]
            seasonal_periods = self.params_dict["seasonal_periods"]
            smoothing_level = self.params_dict["smoothing_level"]
            smoothing_slope = self.params_dict["smoothing_slope"]
            smoothing_seasonal = self.params_dict["smoothing_seasonal"]
            if len(self.features) < self.params_dict["seasonal_periods"] * 2:
                raise ValueError("传入数据长度至少为周期长度的两倍")
            if exponent == "SimpleExpSmoothing":
                self._model = SimpleExpSmoothing(self.features)
                self._model_fited = self._model.fit(smoothing_level=smoothing_level)
            elif exponent == "Holt":
                self._model = Holt(self.features)
                self._model_fited = self._model.fit(smoothing_level=smoothing_level, smoothing_slope=smoothing_slope)
            elif exponent == "ExponentialSmoothing":
                self._model = ExponentialSmoothing(self.features, trend='add', seasonal='add',
                                                   seasonal_periods=seasonal_periods)
                self._model_fited = self._model.fit(smoothing_level=smoothing_level, smoothing_slope=smoothing_slope,
                                                    smoothing_seasonal=smoothing_seasonal)
            reMess = super().train_from_sql_pmml(**jdata)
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
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签
            modelId = jdata['modelId']
            k = jdata['predictParams'].get("k", 1)
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            predict = model_load.predict(start=len(model_load.fittedvalues), end=len(model_load.fittedvalues) + k - 1)
            # import matplotlib.pyplot as plt          
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'fitted': model_load.fittedvalues,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()
            predict = json.dumps(predict.values.tolist())
            return {"status": "success", "predict": predict}

            # import matplotlib.pyplot as plt
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()

        except Exception as e:
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class ARIMAs(statimeseries):
    def __init__(self, name="ARIMAs"):
        self.name = name
        self.pmml = False
        self.params_dict = {"p": 1, "d": 1, "q": 1}
        super().__init__()

    def difference(self, n, lags):
        if lags == 0 and n == 0:
            dataset_diff1 = self.features
        elif lags != 0 and n == 0:
            dataset_diff1 = self.features.diff(periods=lags)
        elif lags == 0 and n != 0:
            dataset_diff1 = self.features
            for i in range(1, n + 1):
                dataset_diff1 = dataset_diff1.diff(periods=1)
        elif lags != 0 and n != 0:
            dataset_diff1 = self.features.diff(periods=lags)
            for i in range(1, n + 1):
                dataset_diff1 = dataset_diff1.diff(periods=1)
        return dataset_diff1

    def train_from_sql_pmml(self, **jdata):
        try:
            super().data_read(**jdata)
            super().set_params(**jdata["modelParams"])
            p = self.params_dict["p"]
            d = self.params_dict["d"]
            q = self.params_dict["q"]
            if p == d == q == 0:
                raise ValueError("自回归阶数,移动平均阶数,差分阶数同时为0无意义")
            self._model = ARIMA(self.features, order=(p, d, q))
            self._model_fited = self._model.fit()
            reMess = super().train_from_sql_pmml(**jdata)
            return reMess



        except KeyError as e:
            # 返回错误信息
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except ValueError as e:
            if str(
                    e) == 'The computed initial AR coefficients are not stationary\nYou should induce stationarity, choose a different model order, or you can\npass your own start_params.':
                return 'failed,AR系数不稳定,应具有平稳性'
            elif str(
                    e) == 'The computed initial MA coefficients are not invertible\nYou should induce invertibility, choose a different model order, or you can\npass your own start_params.':
                return 'failed,MA系数不可逆,应该具有可逆性'
            elif str(e) == 'd > 2 is not supported':
                return 'failed,d取值范围为[0,2]'

            else:
                return 'failed, {e}'.format(e=str(e))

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
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签
            modelId = jdata['modelId']
            k = jdata['predictParams'].get("k", 1)
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            predict = model_load.predict(start=len(model_load.fittedvalues), end=len(model_load.fittedvalues) + k - 1)
            # import matplotlib.pyplot as plt          
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'fitted': model_load.fittedvalues,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()
            predict = json.dumps(predict.values.tolist())
            return {"status": "success", "predict": predict}

            # import matplotlib.pyplot as plt
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()

        except Exception as e:
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class AutoARIMAs(statimeseries):
    def __init__(self, name="AutoARIMAs"):
        self.name = name
        self.pmml = False
        self.params_dict = {"max_p": 5, "max_d": 3, "max_q": 5, "seasonal": True, "m": 12}
        super().__init__()

    def train_from_sql_pmml(self, **jdata):
        try:
            super().data_read(**jdata)
            super().set_params(**jdata["modelParams"])
            max_p = self.params_dict["max_p"]
            max_d = self.params_dict["max_d"]
            max_q = self.params_dict["max_q"]
            seasonal = self.params_dict["seasonal"]
            max_P = self.params_dict["max_p"]
            max_D = self.params_dict["max_d"]
            max_Q = self.params_dict["max_q"]
            m = int(self.params_dict["m"])

            start_p = 1
            start_q = 1
            start_P = 1
            start_Q = 1
            self._model_fited = auto_arima(self.features, start_p=start_p, start_q=start_q, max_p=max_p, max_d=max_d,
                                           max_q=max_q, seasonal=seasonal, start_P=start_P, start_Q=start_Q,
                                           max_P=max_P, max_D=max_D, max_Q=max_Q, m=m, error_action='ignore',
                                           suppress_warnings=True)
            # self._model_fited.fit()                                                                                                                                                                                                            
            reMess = super().train_from_sql_pmml(**jdata)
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
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            # 划分为数据和标签
            modelId = jdata['modelId']
            k = jdata['predictParams'].get("k", 1)
            # data_cols.extend(list(jdata['labelColumns']))
            model = self.model_SQL.read_model(modelId)
            model_load = pickle.loads(model)
            predict = model_load.predict(k)
            # import matplotlib.pyplot as plt          
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()
            predict = json.dumps(predict.tolist())
            return {"status": "success", "predict": predict}

            # import matplotlib.pyplot as plt
            # pd.DataFrame({
            #     # 'origin': self.features,
            #     'pred': predict
            # }).plot(legend=True)
            # plt.show()

        except Exception as e:
            # 返回错误信息(全部类型)
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = 'failed,{t}: {e}'.format(t=t, e=e)
            return {"status": "failed", "message": reMess}


class MulVarAutoARIMAs:
    """
        多变量auto_arima
    """

    def __init__(self, name="MultiAutoArima"):
        self.name = name
        self.pmml = False
        self.params_dict = {"max_p": 5, "max_d": 3, "max_q": 5, "seasonal": True, "m": 12}

    def train_from_sql_pmml(self, **jdata):
        return self.train(**jdata)

    def train(self, **jdata):
        try:
            self.set_params(**jdata["modelParams"])
            max_p = self.params_dict["max_p"]
            max_d = self.params_dict["max_d"]
            max_q = self.params_dict["max_q"]
            seasonal = self.params_dict["seasonal"]
            max_P = self.params_dict["max_p"]
            max_D = self.params_dict["max_d"]
            max_Q = self.params_dict["max_q"]
            m = int(self.params_dict["m"])

            start_p = 1
            start_q = 1
            start_P = 1
            start_Q = 1

            k = jdata['predictParams'].get("k", 1)
            features = self.data_read(**jdata)
            result_dict = {}
            models = {}
            for x in features.columns:
                try:
                    model = auto_arima(features[x], start_p=start_p, start_q=start_q, max_p=max_p, max_d=max_d,
                                       max_q=max_q,
                                       seasonal=seasonal, start_P=start_P, start_Q=start_Q, max_P=max_P, max_D=max_D,
                                       max_Q=max_Q, m=m, error_action='ignore', suppress_warnings=True)
                    models[x] = model
                    predict = model.predict(k)
                    result_dict[x] = predict.tolist()
                except:  # 当数据不足以支撑Arima建模时, 采用历史数据的均值为建模结果
                    model = None
                    model[x] = model
                    predict = np.array([mean(list(features[x]))] * k)
                    result_dict[x] = predict.tolist()

            if "modelDBInfo" in jdata.keys():
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            else:
                pass

            self.importance = {}
            if "modelName" in jdata.keys():
                reMess = self.model_SQL.write_api_model(jdata, self.importance, models, pmml=False)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importance, models, pmml=False)

            if reMess == 'success':
                return {"status": "success", "predict": result_dict}
            else:
                return {"Status": "failed", "predict": reMess}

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
            traceback.print_exc()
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
        params = self.params_dict
        for k, v in jdata.items():
            if k not in params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
            else:
                if v == "None":
                    v = None
                self.params_dict[k] = v

    def data_read(self, **jdata):
        if "dataDBInfo" in jdata.keys():
            self.data_SQL = SQL(**jdata["dataDBInfo"])
        else:
            raise Exception("数据库信息读取失败")
        data_cols = list(jdata['dataColumns'])
        features = self.data_SQL.read_data(table=jdata['inputTable'], data_cols=data_cols,
                                           reviewData=jdata.get("reviewData", "0"))
        features, jdata['dataColumns'] = datasplit(features, jdata['dataColumns'])
        return features


class MulVarARIMAs:
    """
        多变量arima
    """

    def __init__(self, name="MulVarARIMAs"):
        self.name = name
        self.pmml = False
        self.params_dict = {"p": 1, "d": 1, "q": 1}

    def train_from_sql_pmml(self, **jdata):
        return self.train(**jdata)

    def train(self, **jdata):
        """
        入口
        :param jdata:
        :return:
        """
        try:
            self.set_params(**jdata["modelParams"])
            p = self.params_dict["p"]
            d = self.params_dict["d"]
            q = self.params_dict["q"]
            if p == d == q == 0:
                raise ValueError("自回归阶数,移动平均阶数,差分阶数同时为0无意义")

            # 读取数据并做预测
            k = jdata['predictParams'].get("k", 1)
            result_dict = {}
            features = self.data_read(**jdata)
            models = {}
            for x in features.columns:
                try:
                    model = ARIMA(list(features[x]), order=(p, d, q)).fit()
                    models[x] = model
                    predict = model.forecast(k)[0]
                    result_dict[x] = predict.tolist()
                except:  # 当数据不足以支撑arima建模时, 采用历史数据的均值为建模结果
                    model = None
                    models[x] = model
                    predict = np.array([mean(list(features[x]))] * k)
                    result_dict[x] = predict.tolist()

            if "modelDBInfo" in jdata.keys():
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            else:
                pass

            self.importance = {}
            jdata['modelId'] = jdata['modelId']
            if "modelName" in jdata.keys():
                reMess = self.model_SQL.write_api_model(jdata, self.importance, models, pmml=False)
            else:
                reMess = self.model_SQL.write_model(jdata, self.importance, models, pmml=False)

            if reMess == 'success':
                return {"status": "success", "predict": result_dict}
            else:
                return {"Status": "failed", "predict": reMess}
        except KeyError as e:
            # 返回错误信息
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            return 'failed, {t}: wrong input: {e}'.format(t=t, e=e)
        except ValueError as e:
            if str(
                    e) == 'The computed initial AR coefficients are not stationary\nYou should induce stationarity, choose a different model order, or you can\npass your own start_params.':
                return 'failed,AR系数不稳定,应具有平稳性'
            elif str(
                    e) == 'The computed initial MA coefficients are not invertible\nYou should induce invertibility, choose a different model order, or you can\npass your own start_params.':
                return 'failed,MA系数不可逆,应该具有可逆性'
            elif str(e) == 'd > 2 is not supported':
                return 'failed,d取值范围为[0,2]'

            else:
                return 'failed, {e}'.format(e=str(e))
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
        params = self.params_dict
        for k, v in jdata.items():
            if k not in params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
            else:
                if v == "None":
                    v = None
                self.params_dict[k] = v

    def data_read(self, **jdata):
        if "dataDBInfo" in jdata.keys():
            self.data_SQL = SQL(**jdata["dataDBInfo"])
        else:
            raise Exception("数据库信息获取失败")

        data_cols = list(jdata['dataColumns'])
        features = self.data_SQL.read_data(
            table=jdata['inputTable'], data_cols=data_cols, reviewData=jdata.get("reviewData", "0")
        )
        features, jdata['dataColumns'] = datasplit(features, jdata['dataColumns'])
        return features

    def predict(self, **jdata):
        """
        从数据库中加载模型进行预测
        :param jdata:
        :return:
        """
        if "modelDBInfo" in jdata.keys():
            self.model_SQL = SQL(**jdata["modelDBInfo"])
        else:
            pass

        model_id = jdata['modelId']
        predict_length = jdata['predictParams'].get("k", 10)
        model = pickle.loads(self.model_SQL.read_model(model_id))

        result = {}
        for x in model.keys():
            result[x] = model[x].forecast(predict_length)[0]
        return {"status": "success", "predict": result}


class AdfTestTrain(statimeseries):
    def __init__(self, name="AdfTestTrain"):
        self.name = name
        self.params_dict = {"maxlag": 3, "regression": "c", "autolag": "AIC", "alpha": 0.05}
        super().__init__()

    def train_from_sql_pmml(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])

            super().data_read(**jdata)
            super().set_params(**jdata["modelParams"])
            max_lag = self.params_dict["maxlag"]
            regression_trend = self.params_dict["regression"]
            auto_lag = self.params_dict["autolag"]
            alpha = self.params_dict["alpha"]

            test_result = adfuller(self.features, maxlag=max_lag, regression=regression_trend, autolag=auto_lag,
                                   store=False, regresults=False)
            p_value = test_result[1]
            if p_value <= alpha:
                hypothesis_value = "拒绝原假设,序列平稳"
            else:
                hypothesis_value = "接受原假设,序列不平稳"

            self.importantce = {"p_value": p_value, "alpha": alpha}

            self._pipeline = {}
            reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=False)
            if reMess == "success":
                reMess = {"status": reMess, "p_value": p_value, "alpha": alpha, "message": None}

            else:
                reMess = {"status": "failed", "message": reMess}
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
            if e == 'maxlag must be less than (nobs/2 - 1 - ntrend) where n trend is the number of included deterministic regressors':
                return "最大滞后阶数填写错误，应小于(样本数据总行数/2 - 1 - 确定性回归项的个数)"
            return 'failed,{t}: {e}'.format(t=t, e=e)


class BoxTestTrain(statimeseries):
    def __init__(self, name="BoxTestTrain"):
        self.name = name
        self.params_dict = {"lags": 3, "boxpierce": "False", "alpha": 0.05}
        super().__init__()

    def set_params(self, **jdata):
        """
        设置模型参数
        :param jdata: 模型参数键值
        只将模型参数包含的超参赋值给模型
        :return:
        """
        params = self.params_dict
        for k, v in jdata.items():
            if k not in params.keys():
                raise ValueError("传入参数含有模型中不包含的参数")
            else:
                if v == "False":
                    v = False
                elif v == "True":
                    v = True
                self.params_dict[k] = v

    def train_from_sql_pmml(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])

            super().data_read(**jdata)
            self.set_params(**jdata["modelParams"])
            lag = self.params_dict["lags"]
            box_pierce = self.params_dict["boxpierce"]
            alpha = self.params_dict["alpha"]

            box_test = acorr_ljungbox(self.features, lags=lag, boxpierce=box_pierce)
            p_value = box_test[1][len(box_test[1]) - 1]
            if p_value <= alpha:
                hypothesis_value = "拒绝原假设,序列非随机"
            else:
                hypothesis_value = "接受原假设,序列纯随机"

            self.importantce = {"p_value": p_value, "alpha": alpha}

            self._pipeline = {}
            reMess = self.model_SQL.write_model(jdata, self.importantce, self._pipeline, pmml=False)
            if reMess == "success":
                reMess = {"status": reMess, "p_value": p_value, "alpha": alpha, "message": None}

            else:
                reMess = {"status": "failed", "message": reMess}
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


class DifferenceTrain(statimeseries):
    def __init__(self, name="DifferenceTrain"):
        self.name = name
        self.params_dict = {"n": 1, "lags": 0}
        super().__init__()

    def difference(self, n, lags):
        if lags == 0 and n == 0:
            dataset_diff1 = self.features
        elif lags != 0 and n == 0:
            dataset_diff1 = self.features.diff(periods=lags)
        elif lags == 0 and n != 0:
            dataset_diff1 = self.features
            for i in range(1, n + 1):
                dataset_diff1 = dataset_diff1.diff(periods=1)
        elif lags != 0 and n != 0:
            dataset_diff1 = self.features.diff(periods=lags)
            for i in range(1, n + 1):
                dataset_diff1 = dataset_diff1.diff(periods=1)
        return dataset_diff1

    def train_from_sql_pmml(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                # 查询入参是否包含"dataDBInfo"
                self.model_SQL = SQL(**jdata["modelDBInfo"])
            if jdata["reviewData"]=="0":
                jdata["reviewData"]="1"
            super().data_read(**jdata)
            super().set_params(**jdata["modelParams"])
            n = self.params_dict["n"]
            lags = self.params_dict["lags"]
            self.features_diff = self.difference(n, lags)
            data = pd.concat([self.features, self.features_diff], axis=1)
            data.columns = ['series', 'series_diff']
            data_2 = data.astype(object).where(pd.notnull(data), None)
            series_json = json.dumps({"series": self.features.tolist(), "series_diff": self.features_diff.tolist()})
            scorerID = jdata['modelId']
            reMess = self.model_SQL.write_scorer(scorerID, series_json)
            reMess2 = self.data_SQL.writemany_predict_result2(table=jdata['inputTable'], predict=data_2)
            if reMess == "success" and reMess2 == {"status": "success"}:
                return "success"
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


if __name__ == "__main__":
    a = MulVarARIMAs()
    jdata = {
        "modelId": "m_24b1787e683068141f9fd35f65396789",
        "id": "58761",
        "modelDBInfo": {
            "passWord": "42XWPLWIC8h6i3u?",
            "port": "3306",
            "host": "10.110.87.249",
            "dbType": "MYSQL",
            "dataBaseName": "alg",
            "userName": "root"
        },
        "predictParams": {
            "k": 1
        }
    }
    a.predict(**jdata)
