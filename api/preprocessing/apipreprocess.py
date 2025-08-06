"""
api-数据预处理
"""
from flask import request, jsonify
from api.predict.datadeal import dealJson
from api.preprocessing.apiautofeature import apiautofeature
from .processor import fillValue, standardzing, destandardzing
import numpy as np
from flask import Flask, Blueprint
import logger
import traceback

log = logger.Logger("debug", use_console=True)

apipp = Blueprint('apiDataPreprocessing', __name__)

@apipp.route("/api/fillValue", methods=["GET", "POST"])
def fill():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        json_data = request.json
        if json_data:
             return fillValue(json_data)
        else:
            return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
    except Exception as e:
        traceback.print_exc()
        log.error("请求参数不合法: {e}".format(e=e))
        return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")


@apipp.route("/api/standardzing", methods=["GET", "POST"])
def standard():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        json_data = request.json
        if json_data:
             return standardzing(json_data)
        else:
            return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
    except Exception as e:
        traceback.print_exc()
        log.error("请求参数不合法: {e}".format(e=e))
        return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")

@apipp.route("/api/destandardzing", methods=["GET", "POST"])
def destandard():
    try:
        log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
        json_data = request.json
        if json_data:
             return destandardzing(json_data)
        else:
            return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")
    except Exception as e:
        traceback.print_exc()
        log.error("请求参数不合法: {e}".format(e=e))
        return dealJson(stateflag="failed", errorcode="000018", errorinfo="请求参数不合法！")

@apipp.route("/api/autofeature", methods=["GET", "POST"])
def datapreprocessing():
    log.info('requestMess=>{m}'.format(m=request.json) + '\r\n')
    params=request.json
    if params :
        af=apiautofeature()
        return af.processdata(**params)
    return dealJson(stateflag="failed",errorcode="000018",errorinfo="请求参数不合法，请求体中缺失json")