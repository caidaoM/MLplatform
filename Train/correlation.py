"""
    相关性分析
"""
from Train.SKTrain import SKTrain
import pandas as pd
import traceback
from sqlserver.sqlserver import SQL
import numpy as np

class corrAnalysis(SKTrain):
    """
    计算相关系数矩阵，
    pd.corr()可选参数：
        pearson
        kendall
        spearman
    """

    def __init__(self, name='相关系数矩阵'):
        self.name = name
        super().__init__()

    def train_from_sql_pmml(self, **jdata):
        return self.cal_correlation_matrix(**jdata)

    def cal_correlation_matrix(self, **jdata):
        try:
            if "dataDBInfo" in jdata.keys():
                self.data_SQL = SQL(**jdata["dataDBInfo"])
            if "modelDBInfo" in jdata.keys():
                self.model_SQL = SQL(**jdata["modelDBInfo"])

            data_cols = list(jdata['dataColumns'])
            data = self.data_SQL.read_data(
                table=jdata['inputTable'],
                data_cols=data_cols,
                reviewData=jdata.get("reviewData", "1")
            )

            for col in data.columns:
                data[col] = data[col].astype(np.float)
            corrMatrixJson = data.corr(method=jdata['corrParams']['method']).to_json()
            scorerID = jdata['modelId']
            reMess = self.model_SQL.write_scorer(scorerID, corrMatrixJson)
            if reMess == "success":
                reMess = {"status":reMess, "corr":corrMatrixJson, "message":None}
                return reMess
            else:
                reMess = {"status":"failed", "message":reMess}
                return reMess

        except KeyError as e:
            traceback.print_exc()
            # 返回错误信息
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = {"status": "failed", "message": 'failed, {t}: wrong input: {e}'.format(t=t, e=e)}
            return reMess
        except MemoryError as e:
            traceback.print_exc()
            reMess = {"status": "failed", "message": 'failed,内存不足'}
            return reMess
        except Exception as e:
            traceback.print_exc()
            t = str(type(e))
            t = t.split("'")[-2]
            e = str(e).replace('"', "'")
            reMess = {"status": "failed", "message": '{t}: wrong input: {e}'.format(t=t, e=e)}
            return reMess
