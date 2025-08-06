from .common import *
from .common import Evaluator
from .datadeal import Api_info,dealJson,Is_Id
from sqlserver.sqlserver import SQL
log = logger.Logger("debug", use_console=True)
"""
@author:liutianqi
@time: 2020/06/29
"""
class ModelParams :
    """
    模型参数查询
    """
    SQL_DICT = {
        "mysql": "mysql+pymysql",
        "mssql": "mssql+pymssql",
        "oracle": "oracle+cx_oracle",
        "mssqlnative": "mssql+pymssql"
    }
    """保存不同种类数据库的连接方法"""
    def __init__(self):
     self.params={}

    def getparams(self,**data):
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
            params=Evaluator(model).get_params()
            fields = Evaluator(model).get_fields()
            features = fields["features"]
            dataType={}
            if "k" in params and params.__len__()==1:
                self.params={"k":"int"}
            elif params.__len__()>=1:
                fields_param={"k":"int"}
                for field in params:
                    self.params[field]=fields_param
            elif features.size==0 and params.__len__()==0:
                features=self.model_SQL.getcmeansfields(Id=data["Id"])
            # 检查输入数据字段是否与模型字段对应
            if features.size > 0:
                for featurefields in features:
                    dataType.update({featurefields:"number"})
            if len(self.params.keys())>=1 or len(dataType)>=1:
                return self._dealJson(errorcode="00000",dataType=dataType, algParameters=self.params)
            else:
                return self._dealJson(stateflag="failed",errorcode="000019",errorinfo="解析模型失败")
        except Exception as e:
            traceback.print_exc()
            log.error("请检查输入数据与模型: {e}".format(e=e))
            return self._dealJson(stateflag="failed", errorcode="00006", errorinfo="未获取到模型数据源")

    # 反回状态信息
    def _dealJson(self, stateflag="succ", errorcode="00000", errorinfo="成功！", dataType=None, algParameters=None):
        """
        返回状态信息
        :param stateflag:状态成功与否
        :param errorcode:错误代号
        :param errorinfo:错误信息
        :param tablename:存放预测结果的表名
        :return: 信息
        """
        state = {"state": stateflag}
        dealInfo = {"dealInfo": {"code": errorcode, "info": errorinfo}}
        dataType = {"dataType": dataType}
        algParameters = {"algParameters": algParameters}
        return dict(list(state.items()) +list(dealInfo.items())+ list(dataType.items()) + list(algParameters.items()))

if __name__ == '__main__':
    data={"Id":"3265c058-4a4f-4119-a6a2-b9fc89c2b8ca"}
    params=ModelParams()
    params_analysis=params.getparams(**data)

