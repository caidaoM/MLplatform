from flask import Blueprint
from flask import request, jsonify
from Train.featureEngineer import *
from Train.Mulvarlstmtimeseries import *
import threading
import time
import configparser
from api.predict.datadeal import dealJson
from Train.train import MLearning

from .getalgfile import readAlgFile
from .dbtrain import getTrainParams

import logger
import traceback

log = logger.Logger("debug", use_console=True)

apitr = Blueprint('apitrain', __name__)

@apitr.route("/api/getAlgList", methods=["GET", "POST"])
def getAlgList():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        json_data=request.json
        if not json_data:
            result=readAlgFile({})
        else:
            result=readAlgFile(json_data)
        return result
    except Exception as e:
        traceback.print_exc()
        log.error("算法参数配置文件丢失: {e}".format(e=e))
        return dealJson(stateflag="failed", errorcode="00020", errorinfo="算法参数配置文件丢失！")

@apitr.route("/api/getAlgParams", methods=["GET", "POST"])
def getAlgParams():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        json_data = request.json
        if json_data:
            jdata = readAlgFile(json_data)
            return jdata
        else:
            return dealJson(stateflag="failed", errorcode="00020", errorinfo="算法参数配置文件丢失！")
    except Exception as e:
        traceback.print_exc()
        log.error("算法参数配置文件丢失: {e}".format(e=e))
        return dealJson(stateflag="failed", errorcode="00020", errorinfo="算法参数配置文件丢失！")

@apitr.route("/api/dbTrain", methods=["GET", "POST"])
def dbTrain():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        json_data = request.json
        if json_data:
            jdata = getTrainParams(json_data)
            if jdata:
                if 'init' in jdata.keys():
                    return dealJson(stateflag="failed", errorcode="000021", errorinfo="初始化模型数据源失败！")
                ML=MLearning(jdata)
                DBJ_THRE = threading.Thread(target=ML.MLearn)
                DBJ_THRE.setDaemon(True)
                DBJ_THRE.start()
                t = 0
                conf = configparser.ConfigParser()
                conf_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'conf.ini')
                try:
                    conf.read(conf_path)
                    max_time = float(conf["AlgTime"].get(jdata["algType"], 10)) * 60
                    # print("训练时间:",max_time)
                except ValueError as e:
                    traceback.print_exc()
                    log.info("时间设置错误:{}".format(e.args))
                    return dealJson(stateflag="failed", errorcode="000022", errorinfo="算法服务获取配置失败:获取配置文件失败！")
                except Exception as e:
                    traceback.print_exc()
                    log.info("读取配置文件出错:{}".format(e.args))
                    return dealJson(stateflag="failed", errorcode="000023", errorinfo="算法服务获取配置失败:获取最大计算时间失败！")
                while (t < max_time and ML.wait):
                    time.sleep(1)
                    t += 1
                log.info('returnMess=>{m}'.format(m=ML.resInfo) + '\r\n')
                if ML.resInfo["status"]=="failed":
                    return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
                return dealJson(id=jdata["id"])
            else:
                return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
        else:
            return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
    except Exception as e:
        traceback.print_exc()
        log.error("请求参数不合法: {e}".format(e=e))
        return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")