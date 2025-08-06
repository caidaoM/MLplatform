import base64

import requests
import json

jdata1={'labelColumns': ['class'],
        'dataColumns': ['sepal_lenth', 'sepal_width', 'petal_lenth', 'petal_width'],
        'reviewData': '1',
        'modelParams': {'depth': 6, 'use_best_model': 'True', 'early_stopping_rounds': 200, 'loss_function': 'Logloss', 'learning_rate': 0.03, 'iterations': 1000},
        'modelId': 'T_500ABB17AC2D170FD3',
        'inputTable': 'iris_data',
        'dataDBInfo': {'passWord': 'Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=', 'port': '3306', 'host': '10.110.87.249', 'dbType': 'MYSQL', 'dataBaseName': 'alg', 'userName': 'root'},
        'id': '44109',
        'modelDBInfo': {'passWord': 'Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=', 'port': '3306', 'host': '10.110.87.249', 'dbType': 'MYSQL', 'dataBaseName': 'alg', 'userName': 'root'},
        'algType': 'CatboostClassificationTrain',
        'featureImportances': '1',
        'train_size': 0.7}

jdata2={"labelColumns": ["class"],
        "dataColumns": ["sepal_lenth", "sepal_width", "petal_lenth", "petal_width"],
        "reviewData": "1",
        "modelParams": {"depth": 6, "use_best_model": True, "early_stopping_rounds": 200, "loss_function": "CrossEntropy", "learning_rate": 0.03, "iterations": 1000, "logging_level": "Silent"},
        "modelId": "T_2BFD67E7C26C52D1C6",
        "inputTable": "T_2BFD67E7C26C52D1C6",
        "dataDBInfo": {
                "passWord": "Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"},
        "id": "15349",
        "modelDBInfo": {
                "passWord": "Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"},
        "algType": "CatboostClassificationTrain",
        "featureImportances": "1",
        "train_size": 0.7}

jdata3={"dataColumns": ["sepal_lenth", "sepal_width", "petal_lenth", "petal_width"],
               "modelId": "T_2BFD67E7C26C52D1C6",
               "inputTable": "T_2BFD67E7C26C52D1C6",
               "dataDBInfo": {
                       "passWord": "Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=",
                       "port": "3306",
                       "host": "10.110.87.249",
                       "dbType": "MYSQL",
                       "dataBaseName": "alg",
                       "userName": "root"},

               "id": "15349",
               "modelDBInfo": {
                       "passWord": "Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=",
                       "port": "3306",
                       "host": "10.110.87.249",
                       "dbType": "MYSQL",
                       "dataBaseName": "alg",
                       "userName": "root"},
               "algType": "CatboostClassificationTrain"}

jdata4={
        "labelColumns": [
                "yujishichang"
        ],
        "dataColumns": ['KeHuYuSuan', 'YuQiShouRu', 'ZongJinE',
                        'YunSuanJiaQuanZongJinE', 'ShangJiZongJinE_S2', 'YuJiShiShiE',
                        'YuJiHuiKuanE', 'S1_JingZhi', 'S2_JingZhi', 'S3_JingZhi', 'S4_JingZhi',
                        'S5_JingZhi', 'S6_JingZhi', 'diff_s1tos2', 'diff_s1tos3', 'diff_s1tos4',
                        'PingBiaoHuanJieKeKongZhi', 'GuanXiHao', 'BiaoTaiZhiChi',
                        'QingXiangLangChao', 'ChengGongLv', 'LeiXing', 'QianDanKeHu',
                        'KeHuZhuangTai', 'ZuiZhongYongHu', 'YeWuXian_DaBao', 'GengGaiZhe',
                        'XiaoShouBanShiChu'],
        "reviewData": "1",
        "modelParams": {
                "iterations":1000,
                "depth":6,
                "learning_rate": 0.03,
                "loss_function":"RMSE",
                "early_stopping_rounds":200,
                "use_best_model":"True"
        },
        "modelId": "m_ce97b0cdc8565fe9f8661d1b62d153e10",
        "train_size":0.7,
        "featureImportances":"1",
        "inputTable": "catboost_regression_train_data",
        "dataDBInfo": {
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        },
        "id": "59295",
        "modelDBInfo": {
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        },
        "algType": "CatboostRegressionTrain"
}

jdata5={
        "id": "78829",
        "modelId": "m_ce97b0cdc8565fe9f8661d1b62d153e8",
        "algType": "LSTMTimeSeries",
        "inputTable": "dotcom_calls",
        "dataColumns": ["dtv800_calls"],
        "reviewData": "1",
        "modelParams": {
                "loss": "mean_squared_error",
                "sequence_length": 40,
                "optimizer": "adam",
                "learning_rate": 0.001,
                "epochs": 50,
                "b_size": 32,
                "scaler_method": "std",
                "layers": [
                        {
                                "neurons": 50,
                                "activation": "tanh"
                        },
                        {
                                "neurons": 50,
                                "activation": "linear"
                        },
                        {
                                "neurons": 50,
                                "activation": "tanh"
                        }
                ]
        },
        "dataDBInfo": {
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        },
        "modelDBInfo":{
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        }
}

jdata6={"predictParams":{"k":10},
        "modelId": "m_ce97b0cdc8565fe9f8661d1b62d153e8",
        "id": "78829",
        "modelDBInfo": {
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        },
        "algType": "LSTMTimeSeries"
        }

jdata7={
        "id": "78829",
        "modelId": "1234223432344234",
        "algType": "MulVarLSTMTimeSeries",
        "inputTable": "dotcom_calls",
        "dataColumns": ["dotcom_calls","dtv800_calls"],
        "reviewData": "1",
        "modelParams": {
                "loss": "mean_squared_error",
                "sequence_length": 40,
                "optimizer": "adam",
                "learning_rate": 0.001,
                "epochs": 50,
                "b_size": 32,
                "scaler_method": "minmax",
                "predictParams":100,
                "layers": [
                        {
                                "neurons": 50,
                                "activation": "tanh"
                        },
                        {
                                "neurons": 50,
                                "activation": "linear"
                        },
                        {
                                "neurons": 50,
                                "activation": "tanh"
                        }
                ]
        },
        "dataDBInfo": {
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        },
        "modelDBInfo":{
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        }
}

jdata8={"labelColumns":["class"],"dataColumns":["sepal_lenth","sepal_width","petal_lenth","petal_width"],"reviewData":"1","modelParams":{"depth":6,"use_best_model":"True","early_stopping_rounds":200,"loss_function":"Logloss","learning_rate":0.03,"iterations":1000},"modelId":"T_7C4D6CF8CDB21BC454","inputTable":"T_7C4D6CF8CDB21BC454","dataDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"3306","host":"10.110.87.249","dbType":"MYSQL","dataBaseName":"alg","userName":"root"},"id":"59970","modelDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"1433","host":"10.110.87.249","dbType":"MSSQLNATIVE","dataBaseName":"paas","userName":"sa"},"algType":"CatboostClassificationTrain","featureImportances":"1","train_size":0.7}
jdata9={"dataColumns":["sepal_lenth","sepal_width","petal_lenth","petal_width"],
        "modelId":"T_7C4D6CF8CDB21BC454",
        "inputTable":"T_7C4D6CF8CDB21BC454",
        "dataDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"3306","host":"10.110.87.249","dbType":"MYSQL","dataBaseName":"alg","userName":"root"},
        "id":"59970",
        "modelDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"1433","host":"10.110.87.249","dbType":"MSSQLNATIVE","dataBaseName":"paas","userName":"sa"},
        "algType":"CatboostClassificationTrain"}

#KMEANS
jdata10={"dataColumns": ["SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"], "reviewData": "1",
         "modelParams": {"n_clusters": 2, "tol": 0.0001, "init": "k-means++", "max_iter": 300, "precompute_distances": "auto", "algorithm": "auto"},
         "modelId": "T_1D28B42D5AE07B359C",
         "inputTable": "iris",
         "featureImportances": "1",
          "dataDBInfo": {"passWord": "Encrypted nj7jcnARs+OyOq/s0rm47g==", "port": "1521", "host": "10.110.87.249", "dbType": "ORACLE", "dataBaseName": "orcl", "userName": "alg"},
           "id": "98494",
           "modelDBInfo": {"passWord": "Encrypted nj7jcnARs+OyOq/s0rm47g==", "port": "1521", "host": "10.110.87.249", "dbType": "ORACLE", "dataBaseName": "orcl", "userName": "alg"}, "algType": "KMeansTrain"}

#Meanshift
jdata11={"dataColumns": ["SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"], "reviewData": "1",
 "modelParams": {"bandwidth": "auto", "n_samples": "None", "quantile": 0.3},
 "modelId": "T_EBFB978CC9FE08CDAC",
 "inputTable": "iris",
 "featureImportances": "1",
 "dataDBInfo": {"passWord": "Encrypted nj7jcnARs+OyOq/s0rm47g==", "port": "1521", "host": "10.110.87.249", "dbType": "ORACLE", "dataBaseName": "orcl", "userName": "alg"},
 "id": "67688",
 "modelDBInfo": {"passWord": "Encrypted nj7jcnARs+OyOq/s0rm47g==", "port": "1521", "host": "10.110.87.249", "dbType": "ORACLE", "dataBaseName": "orcl", "userName": "alg"}, "algType": "MeanShiftTrain"}

#cmeans
jdata12={"dataColumns":["SEPAL_LENGTH","SEPAL_WIDTH","PETAL_LENGTH","PETAL_WIDTH"],
 "reviewData":"1",
 "modelParams":{"c":2,"maxiter":300,"error":0.0001},
 "modelId":"T_65363A7AC9C8CB0FBC",
 "inputTable":"iris",
# "featureImportances": "1",
 "dataDBInfo":{"passWord":"Encrypted nj7jcnARs+OyOq/s0rm47g==","port":"1521","host":"10.110.87.249","dbType":"ORACLE","dataBaseName":"orcl","userName":"alg"},
 "id":"10205",
 "modelDBInfo":{"passWord":"Encrypted nj7jcnARs+OyOq/s0rm47g==","port":"1521","host":"10.110.87.249","dbType":"ORACLE","dataBaseName":"orcl","userName":"alg"},
 "algType":"CmeansTrain"}

jdata13={
        "labelColumns": [
                "result"
        ],
        "dataColumns": ["tz01","tz02","tz03","tz04","tz05","tz06"],
        "reviewData": "1",
        "modelParams": {
                "iterations":1000,
                "depth":6,
                "learning_rate": 0.03,
                "loss_function":"MultiClassOneVsAll",
                "early_stopping_rounds":200,
                "use_best_model":"False"
        },
        "modelId": "m_ce97b0cdc8565fe9f8661d1b62d153e9",
        "train_size":0.7,
        "featureImportances":"1",
        "inputTable": "example_data2",
        "dataDBInfo": {
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        },
        "id": "59294",
        "modelDBInfo": {
                "passWord": "42XWPLWIC8h6i3u?",
                "port": "3306",
                "host": "10.110.87.249",
                "dbType": "MYSQL",
                "dataBaseName": "alg",
                "userName": "root"
        },
        "algType": "CatboostClassificationTrain"}



jdata15={"labelColumns":["Rings"],"dataColumns":["Sex","Length","Diameter","Height","Wholeweight","Shuckedweight","Visceraweight","Shellweight"],"reviewData":"1","modelParams":{"colsample_bytree":0.8,"reg_lambda":1,"max_depth":5,"n_estimators":20,"reg_alpha":0,"subsample":1,"learning_rate":1.0},"modelId":"T_6892E42974A269686B","inputTable":"T_6892E42974A269686B","dataDBInfo":{"passWord":"Encrypted nj7jcnARs+OyOq/s0rm47g==","port":"1521","host":"10.110.87.249","dbType":"ORACLE","dataBaseName":"orcl","userName":"ui"},"id":"37493","modelDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"3306","host":"10.110.87.249","dbType":"MYSQL","dataBaseName":"alg","userName":"root"},"algType":"XGBRegressorTrain","featureImportances":"1"}
jdata16={"dataColumns":["Sex","Length","Diameter","Height","Wholeweight","Shuckedweight","Visceraweight","Shellweight"],"modelId":"T_6892E42974A269686B","inputTable":"T_4E5583598F1E65D3B7","dataDBInfo":{"passWord":"Encrypted nj7jcnARs+OyOq/s0rm47g==","port":"1521","host":"10.110.87.249","dbType":"ORACLE","dataBaseName":"orcl","userName":"ui"},"id":"33454","modelDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"3306","host":"10.110.87.249","dbType":"MYSQL","dataBaseName":"alg","userName":"root"},"algType":"XGBRegressorTrain"}
jdata17={"labelColumns":["Rings"],"dataColumns":["Length"],"reviewData":"1","modelParams":{"increasing":"true"},"modelId":"T_A2FBB85CDF2F8B097E","inputTable":"T_A2FBB85CDF2F8B097E","dataDBInfo":{"passWord":"Encrypted nj7jcnARs+OyOq/s0rm47g==","port":"1521","host":"10.110.87.249","dbType":"ORACLE","dataBaseName":"orcl","userName":"ui"},"id":"95915","modelDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"3306","host":"10.110.87.249","dbType":"MYSQL","dataBaseName":"alg","userName":"root"},"algType":"IsotonicRTrain"}
jdata18={"dataColumns":["Length"],"modelId":"T_A2FBB85CDF2F8B097E","inputTable":"T_1D7BEF905A60C15D98","dataDBInfo":{"passWord":"Encrypted nj7jcnARs+OyOq/s0rm47g==","port":"1521","host":"10.110.87.249","dbType":"ORACLE","dataBaseName":"orcl","userName":"ui"},"id":"17511","modelDBInfo":{"passWord":"Encrypted SxW5Z96/x+1QoSqnYE1h1P21L9L9eIy1/0xq44OoAEA=","port":"3306","host":"10.110.87.249","dbType":"MYSQL","dataBaseName":"alg","userName":"root"},"algType":"IsotonicRTrain"}
url = "http://127.0.0.1:5000/"
# post调用方式
response = requests.post(url, json=jdata18)
print(response.text)
