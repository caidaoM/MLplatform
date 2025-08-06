from sqlserver.sqlserver import SQL
import numpy as np
import copy
from .common import Evaluator
import traceback
import logger
from .datadeal import dealJson,Api_info,Receive,Is_Id
from .datadeal import Normalized
log = logger.Logger("debug", use_console=True)
"""
@author:liutianqi
@time: 2020/06/29
"""

class ApiPredict:
    SQL_DICT = {
        "mysql": "mysql+pymysql",
        "mssql": "mssql+pymssql",
        "oracle": "oracle+cx_oracle",
        "mssqlnative": "mssql+pymssql"
    }
    """保存不同种类数据库的连接方法"""

    def __init__(self):
        """
        """
    def dbpredict(self, **data):

        try:
            json_data = Api_info()#解析ApiInfo文件
            if json_data:
                self.model_SQL = SQL(**json_data["modelDBInfo"])
            else:
                return dealJson(stateflag="failed", errorcode="00006", errorinfo="未获取到模型数据源")
            if "Id" in data.keys():
                model = self.model_SQL.api_read_model(Id=data["Id"])
            else:
                return dealJson(stateflag="failed", errorcode="00009", errorinfo="未获取到模型")
            if not Is_Id(model):
                return dealJson(stateflag="failed", errorcode="00009", errorinfo="未获取到模型")
            data=Receive(data)#解析接收参数
            if data:
                self.table_SQL = SQL(**data["dbInfo"])
            else:
                return dealJson(stateflag="failed", errorcode="000013", errorinfo="未获取到数据源")
            try:
                if "tableName" in data.keys():
                    if data["tableName"]:
                        self.inputdata = self.table_SQL.read_data(table=data["tableName"], reviewData="1")
                    else:
                        log.error("未获取到数据")
                        return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")
                else:
                    log.error("未获取到数据")
                    return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")
            except Exception as e:
                traceback.print_exc()
                log.error("未获取到数据: {e}".format(e=e))
                return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")

            if not self.inputdata.empty:
                # 建立输入数据副本
                self.predictdata = copy.deepcopy(self.inputdata)
                # 获取输入数据字段
                inputfields = self.inputdata.columns
            else:
                log.error("未获取到数据")
                return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")
            # 获取特征列与标签列
            fields = Evaluator(model).get_fields()
            features = fields["features"]
            if features.size==0:
                features=self.model_SQL.getcmeansfields(Id=data["Id"])
            # 检查输入数据字段是否与模型字段对应
            if features.size > 0:
                rs = self._checksize(input_fields=inputfields, features=features)
            else:
                log.error("数据与模型不匹配")
                return dealJson(stateflag="failed", errorcode="000010", errorinfo="数据与模型不匹配")
            if not rs:
                log.error("数据与模型不匹配")
                return dealJson(stateflag="failed", errorcode="000010", errorinfo="数据与模型不匹配")
            model_feathures = list()
            for i in inputfields:
                for j in features:
                    if i.lower() == j.lower():
                        model_feathures.append(i)
            columns_dic = dict(zip(model_feathures, features))
            self.predictdata.rename(columns=columns_dic, inplace=True)
            # 获取预测结果并写入表
            return self._getResult(model=model, data=data, inputdata=self.inputdata, predictdata=self.predictdata)

        except Exception as e:
            traceback.print_exc()
            log.error("请检查输入数据与模型: {e}".format(e=e))
            return dealJson(stateflag="failed", errorcode="000017", errorinfo="请检查输入数据与模型")

    # 过滤输入数据
    def _checksize(self, input_fields, features):
        """
        检查输入数据与模型字段是否一致
        :param input_fields：传入数据字段
        :param features：模型特征列字段
        :return:状态信息
        """
        sfeatures = np.array([])
        for sfields in features:
            sfeatures = np.append(sfeatures, Normalized(sfields))
        for input in input_fields:
            minput = Normalized(input)
            if minput not in sfeatures:
                self.predictdata.drop(columns=[input], inplace=True)
        if self.predictdata.columns.size == features.size:
            return True
        else:
            return False

    # 获得预测结果
    def _getResult(self, model, data, inputdata, predictdata):
        """
        将预测结果写入表
        :param model：传入模型
        :param data：传入api获取数据
        :param datasize：传入数据是否包含与模型字段
        :param inputdata：传入数据
        :param predictdata：输入数据中选出的含有模型字段的子表
        :return:状态信息
        """
        # 得到预测结果,填入数据或参数
        predict = Evaluator(model).predict(features=predictdata)
        # 改变预测列字段名
        # predict.columns = ["predictionResult"]
        # 合并数据
        if not predict.empty:
            if 'predictionProba' in list(predict):
                inputdata["predictionResult"] = predict["predictionResult"]
                try:
                    inputdata.drop(['PREDICTIONPROBA'], axis=1, inplace=True)
                except:
                    log.error("输入字段无predictionProba")
                inputdata["predictionProba"] = predict["predictionProba"]
            elif predict.columns.size > 1:
                num = predict.columns.size
                for i in range(num):
                    inputdata["predictionResult" + str(i)] = predict["predictionResult" + str(i)]
            else:
                inputdata["predictionResult"] = predict["predictionResult"]
        else:
            return dealJson(stateflag="failed", errorcode="000012", errorinfo="请检查输入数据")
        # 新表命名
        if "predictTable" in data.keys() and data["predictTable"]:
            tablename = data["predictTable"]
            iscreate = True
        else:
            tablename = self.table_SQL.getTableName(newtable=data["tableName"] + "_predict")
            # 在输入数据所在的库创建表
            iscreate = self.table_SQL.createTable(newtable=tablename, oldtable=data["tableName"])
        # 在新表中插入预测数据
        if iscreate:
            result = self.table_SQL.writemany_predict_result(tablename, inputdata)#将结果写入表
            if "success" in result["status"]:
                return dealJson(tablename=tablename)
            else:
                return dealJson(stateflag="failed", errorcode="000011", errorinfo="插入数据库失败")
        else:
            return dealJson(stateflag="failed", errorcode="00007", errorinfo="创建表失败")


