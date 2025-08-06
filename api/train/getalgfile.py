import os
import traceback
import logger
import json
from api.predict.datadeal import dealJson
log = logger.Logger("debug", use_console=True)
"""
@author:liutianqi
@time: 2021/07/27
"""

class getAlgFile:

    def __init__(self):
        """
        """
def readAlgFile(data):
    """
        """
    algList = {}
    params = {}
    try:
        ALGLIST_FILEPATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'AlgList.json')
        if not os.path.exists(ALGLIST_FILEPATH):
            raise FileNotFoundError("算法参数配置文件丢失")
        with open(ALGLIST_FILEPATH, 'r', encoding='utf8')as fp:
            try:
                json_data = json.load(fp)
            except:
                log.error("算法参数配置文件读取失败", traceback.format_exc())
                return {}
            if not data:
                return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
            if "type" in data.keys():
                if data["type"] =="AlgList":
                    return dealJson(algList=json_data["algList"])
                elif data["type"] in json_data["algList"].keys():
                    algList[data["type"]]=json_data["algList"][data["type"]]
                    return dealJson(algList=algList)
                else:
                    return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
            elif "algType" in data.keys():
                params["modelParams"]=json_data["algParam"][data["algType"]]
                return dealJson(algParam=params)

    except Exception as e:
        traceback.print_exc()
        log.error("算法参数配置文件丢失: {e}".format(e=e))
        return dealJson(stateflag="failed", errorcode="00020", errorinfo="算法参数配置文件丢失！")

