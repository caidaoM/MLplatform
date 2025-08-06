import numpy as np
import pandas as pd
import copy
from .common import Evaluator
import traceback
import logger
import os
from sqlserver.sqlserver import SQL
from .datadeal import dealJson,Api_info,Is_Id
from .datadeal import Normalized

"""
@author:liutianqi
@time: 2020/06/29
"""
log = logger.Logger("debug", use_console=True)


class FilePredictor:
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
    def file_predict(self, **data):
        try:
            json_data = Api_info()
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
            self.inputdata = self.read_data(data["fileName"]) # dataframe x dealJson
            self.predictdata = copy.deepcopy(self.inputdata)# 建立输入数据副本
            if not self.inputdata.empty:
                # 获取输入数据字段
                inputfields = self.inputdata.columns
            else:
                log.error("未获取到数据")
                return dealJson(stateflag="failed", errorcode="00008", errorinfo="未获取到数据")
            # 获取特征列与标签列
            fields = Evaluator(model).get_fields()
            features = fields["features"]
            if features.size == 0:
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

    #获得预测结果
    def _getResult(self, model, data, inputdata, predictdata):
        """
        预测 并 将数据写入表
        :param model：传入模型
        :param data：传入api获取数据
        :param inputdata：传入数据
        :param predictdata：输入数据中选出的含有模型字段的子表
        :return:状态信息
        """
        # 得到预测结果,填入数据或参数
        predict = Evaluator(model).predict(features=predictdata)
        # 改变预测列字段名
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
        file_name = data['fileName']
        if not self.write_data(data=inputdata, file_name=file_name):
            return dealJson(stateflag="failed", errorcode="000015", errorinfo="文件写入失败")
        prefilename=data['fileName'].split(".")[0]+"_predict."+data['fileName'].split(".")[1]
        return dealJson(filename=prefilename)

    def read_data(self, file_name):
        """
        从文件中读取数据
        :param file_name:
        :return: DataFrame
        """
        current_path = os.path.abspath(__file__)
        link=os.sep
        strpath=current_path.split(link)
        del strpath[strpath.__len__()-4:strpath.__len__()]
        file_path=link.join(strpath)+link+"data"+link+file_name
        log.info(file_path)
        if '.' not in file_name:
            log.warning("文件格式错误")
            return pd.DataFrame()
        else:
            self.suffix = file_name.split(".")[-1]

            # file_path = self.dir_path + file_name
            try:
                if os.path.exists(file_path) and self.suffix == "csv":
                    data = pd.read_csv(file_path,encoding='GBK')
                    return data
                elif os.path.exists(file_path) and self.suffix == "xlsx":
                    data = pd.read_excel(file_path)
                    return data
            except Exception as e:
                traceback.print_exc()
                log.error('读取文件失败: {e}'.format(e=e))
                return pd.DataFrame()


    def write_data(self, data, file_name):
        """
        将数据写入文件
        :param data:
        :param file_name:
        :return: 最终的返回结果
        """
        file_name = file_name.split(".")[0]
        # file_path = self.dir_path + file_name + '_predict' + '.' + self.suffix
        current_path = os.path.abspath(__file__)
        link = os.sep
        strpath = current_path.split(link)
        del strpath[strpath.__len__() - 4:strpath.__len__()]
        file_list=link.join(strpath) + link + "predata"
        file_path = file_list + link + file_name + '_predict' + '.' + self.suffix
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
                log.info("文件已存在,删除成功")
            except Exception as e:
                traceback.print_exc()
                log.error("数据写入失败: {e}".format(e=e))
                return False
        try:
            if not os.path.isdir(file_list):
                os.makedirs(file_list)
            if(self.suffix == 'csv'):
                data.to_csv(file_path, index=None)
                return True
            elif(self.suffix == 'xlsx'):
                data.to_excel(file_path, index=None)
                return True
            else:
                pass
                log.info("文件写入失败")
                return False
        except Exception as e:
            traceback.print_exc()
            log.error("文件写入失败: {e}".format(e=e))
            return False


if __name__ == '__main__':
    json_data = {"Id": '544', "fileName": "iris.csv"}
    result = FilePredictor().file_predict(**json_data)
    print(result)

    """
    {
        "Id": "41498",
        "fileName": "test.csv",
        "modelParams": {}
    }
    """