'''
@file :selectmodellist.py
@date :2020/6/8
@author  :lizejiang
'''
from api.predict.datadeal import dealJson, Api_info
from sqlserver.sqlserver import SQL
import json
import logger
import pandas as pd
log = logger.Logger("debug", use_console=True)

class SelectModelList():
    def selectModel(self):
        try:
            json_data = Api_info()
            if json_data:
                self.data_SQL = SQL(**json_data["modelDBInfo"])
            else:
                return dealJson(stateflag="failed", errorcode="00006", errorinfo="未获取到模型数据源")
            modeltable = "model_publish"
            data_cols = ["id","model_info"]

            data = self.data_SQL.read_data(table=modeltable, data_cols=data_cols)
            dataS={"modellist":pd.Series(data['model_info'].values,index=data['id'].values).to_dict()}
            return  dict(dataS, **dealJson())
        except Exception as e:
            log.info("querymodellist运行出错:{}".format(e.args))
            return dealJson(stateflag="failed", errorcode="00007", errorinfo="获取模型错误")


if __name__ == '__main__':
    print(SelectModelList().selectModel())

'''
00007  获取模型错误
00006  未获取到模型数据源
'''
