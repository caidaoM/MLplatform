from .classificationTrain import *
from .regressionTrain import *
from .filterTrain import *
from .timeseries import *
from .lstmtimeseries import *
from .clusterTrain import *
from .correlation import *
from predict.predict import PKLUniversalPredict
from .featureEngineer import *
from .Mulvarlstmtimeseries import *
from preprocessing.mulvarmissingfilling import MulVarMissingFilling
import os
import configparser
import base64
from Train.featureEngineer import MulVarOutlierDetection
from Crypto.Cipher import AES

log = logger.Logger("debug", use_console=True)

# {"algType": className}
alg = {"decisionTreeCtrain": DecisionTreeTrain, "LogisticRTrain": LogisticRegressionTrain,
       "RandomForestTrain": RandomForestTrain, "SVMTrain": SVMTrain, 'GradientBoostingCTrain': GradientBoostingCTrain,
       'BPNNCTrain': MLPTrain, 'LinearDACTrain': LinearDATrain, 'KNNTrain': KNNTrain,
       'XGradientBoostingTrain': XGradientBoostingTrain, 'AdaBoostTrain': AdaBoostTrain,
       "PolynomialRegressionTrain": PolynomialRegressionTrain, "SVRTrain": SVRTrain,
       "LinearRegressionTrain": LinearRegressionTrain, "DecisionTreeRTrain": DecisionTreeRTrain,
       "GradientBoostingRTrain": GradientBoostingRTrain, "RandomForestRTrain": RandomForestRTrain,
       "MLPRegressorTrain": MLPRegressorTrain, "IsotonicRTrain": IsotonicRTrain,
       "XGBRegressorTrain": XGBRegressorTrain,
       "KMeansTrain": KMeansTrain, "MeanShiftTrain": MeanShiftTrain, "Hierarchical": Hierarchical,
       "DBSCAN": DBSCAN, "CmeansTrain": cmeansTrain, "ClusterScorer": ClusterScorer,
       "ExponentialSmoothings": ExponentialSmoothings, "ARIMAs": ARIMAs, "AutoARIMAs": AutoARIMAs,
       "LSTMTimeSeries": LSTMTimeSeries,
       "IsolationForestFilter": IsolationForestFilter, "OneClassSVMFilter": OneClassSVMFilter,
       "PCAFS": PCAFS, "SVDFS": SVDFS, "str2num": str2num, "corrAnalysis": corrAnalysis,
       "AutoClassification": AutoClassificationTrain,
       "AutoCluster": AutoClusterTrain,
       "MulVarARIMAs": MulVarARIMAs, "MulVarAutoARIMAs": MulVarAutoARIMAs,
       "PKLUniversalPredict": PKLUniversalPredict,
       'SeasonalDecompose': SeasonalDecompose, "DataSmoothing": DataSmoothing, "WeightedScore":WeightedScore,
       'AdfTestTrain': AdfTestTrain,
       'NavieByesClassificationTrain': NavieByesClassificationTrain,
       'BoxTestTrain': BoxTestTrain,'Normalization': Normalization,
       'MulVarLSTMTimeSeries': MulVarLSTMTimeSeries,
       'Box': Box, 'LightGBMClassifierTrain': LightGBMClassifierTrain,
       'CatboostClassificationTrain': CatboostClassificationTrain,
       'CatboostRegressionTrain': CatboostRegressionTrain, 'LightGBMRegressorTrain': LightGBMRegressorTrain,
       'OneHot': OneHot, "FactorAnalyzerTrain": FactorAnalyzerTrain, "PandasReport": PandasReport,
       'MulVarMissingFilling' : MulVarMissingFilling,
       'DifferenceTrain': DifferenceTrain, 'MulVarOutlierDetection': MulVarOutlierDetection
       }


class MLearning():
    def __init__(self, jdata):
        self.jdata = jdata
        self.resInfo = {"id": self.jdata["id"], "status": "failed", "message": "运行超时,程序已停止"}
        self.wait = True

    def MLearn(self):
        id = self.jdata["id"]
        algType = self.jdata["algType"]
        if algType in alg.keys():
            model = alg[algType]()
            if "modelParams" in self.jdata.keys(): # 使用modelparams判断算没是训练
                reMess = model.train_from_sql_pmml(**self.jdata)
                if 'p_value' in reMess:
                    self.resInfo = {"id": id, "status": "success", "p_value": reMess.get("p_value"),
                                    "alpha": reMess.get("alpha"), "message": None}
                elif "success" in str(reMess):
                    if "predict" in reMess:
                        self.resInfo = {"id": id, "status": "success", "predict": reMess.get("predict"),
                                        "message": None}
                    else:
                        self.resInfo = {"id": id, "status": "success", "message": None}
                else:
                    self.resInfo = {"id": id, "status": "failed", "message": reMess}

                self.wait = False

            elif "scorerParams" in self.jdata.keys():  # 判断json请求是不是评估

                reMess = model.train_from_sql_pmml(**self.jdata)
                if reMess.get("status", "failed") == "success":
                    self.resInfo = {"id": id, "status": "success", "score": reMess.get("score", '{}'), "message": None}
                else:
                    self.resInfo = {"id": id, "status": "failed", "message": reMess.get("message", '')}

                self.wait = False


            elif "corrParams" in self.jdata.keys():  # 判断是不是相关系数
                reMess = model.train_from_sql_pmml(**self.jdata)
                if reMess.get("status", "failed") == "success":
                    self.resInfo = {"id": id, "status": "success", "correlation": reMess.get("corr", '{}'),
                                    "message": None}
                else:
                    self.resInfo = {"id": id, "status": "failed", "message": reMess.get("message", '')}
                self.wait = False

            else:   # 预测
                reMess = model.predict(**self.jdata)
                if self.jdata["algType"] == 'PKLUniversalPredict':
                    self.resInfo = reMess
                else:
                    if reMess.get("status", "failed") == "success":
                        self.resInfo = {"id": id, "status": "success", "predict": reMess.get("predict", '[]'),
                                        "message": None}
                    elif reMess.get("status", "failed") == "failed":
                        self.resInfo = {"id": id, "status": "failed", "message": reMess.get("message", '')}
                    else:
                        self.resInfo = reMess  # 新版本预测专用出口,具体的json形式写在预测主函数中

                self.wait = False
        else:
            self.resInfo = {"id": id, "status": "failed", "message": "算法类型错误"}

            self.wait = False


class AutoMLearning:
    """
    自动机器学习
    自动分类 自动回归 自动聚类走此方法
    """

    def __init__(self, jdata):
        self.jdata = jdata
        self.resInfo = {"id": self.jdata["id"], "status": "failed", "message": "运行超时,程序已停止"}
        self.wait = True

    def AutoMLearning(self):
        id = self.jdata["id"]
        algKinds = self.jdata["algsParameters"].keys()  # 多算法自动建模
        for algKind in algKinds:
            model = alg[algKind]()
            self.jdata["alg"] = algKind
            self.jdata["modelId"] = self.jdata["algsParameters"][algKind]["modelId"]
            resMess = model.auto_train_from_sql_pmml(**self.jdata)
            if resMess == "success":
                self.resInfo = {"id": id, "status": resMess, "message": None}
            else:
                self.resInfo = {"id": id, "status": "failed", "message": resMess}
            self.wait = False
        self.del_table()

    def del_table(self):
        # 是否删除原表中的数据
        self.data_SQL = SQL(**self.jdata["dataDBInfo"])
        self.data_SQL.drop_table(
            table_name=self.jdata['inputTable'], reviewData=self.jdata.get("reviewData", "0")
        )


def encryption(text, key):
    """
    使用aes pkcs5为text加盐
    :return:
    """

    def add_to_32(s):
        while len(s) % 32 != 0:
            s += (32 - len(s) % 32) * chr(32 - len(s) % 32)
        return str.encode(s)  # 返回bytes

    aes = AES.new(str.encode(key), AES.MODE_ECB)  # 初始化加密器，本例采用ECB加密模式
    encrypted_text = str(base64.encodebytes(aes.encrypt(add_to_32(text))), encoding='utf8').replace('\n', '')  # 加密
    return 'Encrypted ' + encrypted_text


def decryption(encrypted_text, key):
    if 'Encrypted' in encrypted_text:
        aes = AES.new(str.encode(key), AES.MODE_ECB)  # 初始化加密器，本例采用ECB加密模式
        decrypted_text = aes.decrypt(
            base64.decodebytes(bytes(encrypted_text.replace('Encrypted ', ''), encoding='utf8'))).decode("utf8")  # 解密
        decrypted_text = decrypted_text[:-ord(decrypted_text[-1])]  # 去除多余补位
    else:
        decrypted_text = encrypted_text
    return decrypted_text


def password_encryption():
    """
    conf.ini ApiModelDBInfo password 加密
    :return:
    """
    try:
        conf_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'conf.ini')
        conf = configparser.ConfigParser()
        conf.read(conf_path)
        pwd = conf['ApiModelDBInfo'].get('passWord')
        if pwd[:9] != 'Encrypted':
            pwd = encryption(pwd, '0933910847463829')
            conf.set('ApiModelDBInfo', 'passWord', pwd)
            conf.write(open(conf_path, "w"))
        log.info('conf.ini passworld已加密')
    except Exception as e:
        log.error('加密conf.ini passworld 失败', traceback.format_exc())
