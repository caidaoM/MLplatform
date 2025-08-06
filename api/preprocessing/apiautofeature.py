"""
api-自动特征:用户把数据放入数据库的表中，把数据库连接信息和表名放在json请求中，本接口对标中数据处理后，根据计算结果返回符合条件的特征列名，若有多个列名，则以逗号分隔
处理逻辑：
设置三个布尔数组，数组长度为特征数，分别按照标准差、频数上限、频数下限计算某特征是否可以保留，并把布尔数组的相应标志位置为true
否则置为false，   最终遍历三个数组，取出三个布尔值取与，计算结果即为该特征是否保留
""" 
import sys
sys.path.append(".")
import json
import pandas as pd
from pandas.api.types import is_numeric_dtype
import traceback
from  sqlserver.sqlserver import SQL
import numpy as np
from flask import Flask, Blueprint
from sklearn import feature_selection
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import SelectKBest
from api.predict.datadeal import dealJson

import logger
log = logger.Logger("debug", use_console=True)

class apiautofeature:
    def apiautofeature(self):
        pass

    def processdata(self,**json : json ): 
        """
                            请求格式检查
        """
        request = set(json.keys())
        validjson = {'maxp','minp','mins','minStd','maxPercent','minPercent','dataDBInfo','inputTable','dataColumns'}
        check = validjson - request
        if len(check) > 0:
           str=""
           for it in check :
               str=str+it+","
           return dealJson(stateflag="failed",errorcode="000018",errorinfo="请求参数不合法！缺乏key值:"+str)
        if not (isinstance(json['mins'],bool)  or isinstance(json['minp'],bool) or isinstance(json['maxp'],bool)) :
           return dealJson(stateflag="failed",errorcode="000018",errorinfo="请求参数不合法！mins,minp,maxp应为布尔值")
        result=[]
        self.data_SQL = SQL(**json["dataDBInfo"])
#         self.model_SQL = SQL(**json["modelDBInfo"])
        try :
            data_cols = list(json['dataColumns'])
            data = self.data_SQL.read_data(
                table=json['inputTable'],
                data_cols=data_cols,
                reviewData=json.get("reviewData", "1")
            )
            """
                                    如果某一列的方差太小，说明该列数据集中在一个值上，进而该列没有使用价值，过滤掉
            """
            columnNames = list(data)
            result_v=np.array([True]*len(data.columns))
            if json['mins'] :
                for col in columnNames  :
                    if is_numeric_dtype(data[col]):
                        try :
                            res=VarianceThreshold(threshold=json['minStd']).fit(np.reshape(data[col].values, (-1, 1)))._get_support_mask()
                            result_v[columnNames.index(col)]=res
                        except ValueError as err :
                            """
                                                                                    出现此error时，表示没有特征的方差小于用户指定的方差条件，此时不应该抛出异常
                            """
                            if str(err).find("No feature in X meets the variance threshold") > -1 :
                               result_v[columnNames.index(col)]=False
                               continue
                            else :
                                raise err
                        except :
                            raise 
            """
                                        对于maxp，如果用户不指定，则表示不对值出现的频数上限做限制，因此等同于频率上限是100%
                                        同理，minp不设置则等同于频率下限值为0%
            """
#             maxps=np.array([100]*len(data.columns))
#             minps=np.zeros(len(data.columns))
            result_maxp=np.array([True]*len(data.columns))
            result_minp=np.array([True]*len(data.columns))
            maxP = 100.0 if not json['maxp'] else float(json['maxPercent'])
            minP = 0.0   if not json['minp'] else float(json['minPercent'])
         
            for idx in list(data):
                """
                                                按照列遍历，对于当前列，首先计算该列中各值的频数，再遍历每一行，计算该行的频率，即是该元素的占比
                                                如果一列中有一行频率不满足要求，比如占比过高或者占比过低，该列即被排除，布尔数组中该列对应元素即置false
                """
                s=list(data[idx].value_counts(normalize=True).array) 
                colindex=data.columns.get_loc(idx)
                result_maxp[colindex]=  s[0]  <= maxP
                result_minp[colindex]=  s[-1] >= minP
             
                
            for ix in range(len(data.columns)) :
                if (result_v[ix] and result_maxp[ix] and result_minp[ix]) :
                   result.append(columnNames[ix])
            self.dropTable(**json)
            return dealJson(predict_dict=result)
        except Exception  as e:
            traceback.print_exc()
            log.error("自动特征api处理出错: {e}".format(e=e))
            return dealJson(stateflag="failed",errorcode="000025",errorinfo="自动特征api处理出错")
    
    """
    如果用户需要删除输入的临时表 inputTable，则删除
    """   
    def dropTable(self,**json):
        if 'dropTable' in json.keys() and isinstance(json['dropTable'],bool)  and json['dropTable'] :
            self.data_SQL.drop_table(table_name=json['inputTable'])
        
"""
单元测试，直接运行即可，j中数据库参数使用了mlp本地开发环境参数，如若环境变化，需要修改
""" 
if __name__ == '__main__' :
    j={"dataColumns": ["sepal_lenth","sepal_width","petal_lenth","petal_width","class"],"reviewData": "1",
    "inputTable": "t_038a813ec221114c49",
    "dataDBInfo": {
        "passWord": "42XWPLWIC8h6i3u?",
        "port": "3306",
        "host": "10.110.87.249",
        "dbType": "MYSQL",
        "dataBaseName": "alg",
        "userName": "root"
    },
    "id": "59293"
}   
    v={"mins":False,"minp":True,"maxp":False,"minPercent": 89,"maxPercent": 10,"minStd": 20}
    j.update(v)
    expect={'state': 'succ', 'dealInfo': {'code': '00000', 'info': '成功！'}, 'predictionResult': []}
    assert(apiautofeature().processdata(**j)==expect)
#     
    v={"mins":True,"minp":True,"maxp":True,"minPercent": 0.10,"maxPercent": 0.89,"minStd": 0.002}
    j.update(v)
    expect={'state': 'succ', 'dealInfo': {'code': '00000', 'info': '成功！'}, 'predictionResult': ['class']}
    assert(apiautofeature().processdata(**j)==expect)
    
    v={"mins":True,"minp":True,"maxp":True,"minPercent": 0.0002,"maxPercent": 0.89,"minStd": 0.002}
    j.update(v)
    expect={'state': 'succ', 'dealInfo': {'code': '00000', 'info': '成功！'}, 'predictionResult': ["sepal_lenth","sepal_width","petal_lenth","petal_width","class"]}
    assert(apiautofeature().processdata(**j)==expect)
    
    
    
    
    